
"""Causal confirmation window for unplugging a charger.

The state machine can receive controller events in a live loop. The ViFailback
adapter below supplies conservative visual observations when those events were
not recorded.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import ceil

import cv2
import numpy as np


@dataclass(frozen=True)
class SocketEvidence:
    relation: str
    support: str
    left: str
    strip: tuple | None
    adapter: tuple | None


class ConfirmationWindow:
    def __init__(self, fps, seconds=0.8, stable_seconds=0.24):
        if fps <= 0 or not 0 < stable_seconds < seconds:
            raise ValueError("Expected positive FPS and 0 < stability duration < window duration.")
        self.length = ceil(fps * seconds)
        self.stability = ceil(fps * stable_seconds)
        self.max_gap = ceil(fps * 0.25)
        self.samples = deque()
        self.recent = deque()
        self.events = []
        self.attempts = 0
        self.started = None
        self.ended = None
        self.deadline = None
        self.source = None
        self.status = "PENDING"
        self.decided_at = None
        self.decision_origin = None
        self.proof = ()
        self.last_frame = -1

    def start_attempt(self, frame, source="控制器记录开始尝试"):
        if frame < self.last_frame:
            raise ValueError("Attempt events must be chronological.")
        self.attempts += 1
        self.started = frame
        self.ended = self.deadline = self.source = None
        self.status = "PENDING"
        self.decided_at = None
        self.proof = ()
        self.decision_origin = None
        self.samples.clear()
        self.recent.clear()
        self.events.append((frame, source))

    def end_attempt(self, frame, source="控制器记录尝试结束"):
        if frame < self.last_frame:
            raise ValueError("Attempt events must be chronological.")
        if self.ended is not None and self.source != "首次看到分离":
            return
        if self.started is None:
            self.start_attempt(frame, "收到结束事件，开始时间未记录")
        self._open_window(frame, source)

    def _open_window(self, frame, source):
        self.ended, self.deadline = frame, frame + self.length
        self.source, self.status = source, "VERIFYING"
        self.decided_at = None
        self.proof = ()
        self.decision_origin = None
        self.samples.clear()
        self.events.append((frame, source + f"，确认到第 {self.deadline} 帧"))

    def observe(self, frame, relation):
        if frame <= self.last_frame:
            raise ValueError("Observation frames must be strictly increasing.")
        if relation not in {"SEATED", "SEPARATED", "UNKNOWN"}:
            raise ValueError(f"Invalid charger state: {relation}")
        self.last_frame = frame
        self.recent.append((frame, relation))
        while self.recent[0][0] < frame - self.length:
            self.recent.popleft()
        if self.started is not None and relation == "SEPARATED" and self.status in {"PENDING", "UNCERTAIN", "FAILURE"}:
            self._open_window(frame, "首次看到分离")
        if self.status != "VERIFYING":
            return self.status

        self.samples.append((frame, relation))
        while self.samples and self.samples[0][0] < frame - self.length:
            self.samples.popleft()
        if frame < self.deadline:
            return self.status

        relation, proof = self._stable_relation(self.samples)
        if relation == "SEPARATED":
            status, message = "SUCCESS", "确认充电头已分离"
        elif relation == "SEATED" and self.source != "首次看到分离":
            status, message = "FAILURE", "尝试结束后仍插着"
        else:
            status, message = "UNCERTAIN", "确认窗口内证据不足"
        return self._decide(status, "WINDOW", proof, message)

    def _stable_relation(self, samples):
        if not samples or samples[-1][1] == "UNKNOWN":
            return "UNKNOWN", ()
        last, relation = samples[-1]
        first = last
        for frame, state in list(samples)[-2::-1]:
            if state != relation or first - frame > self.max_gap:
                break
            first = frame
        if last - first < self.stability:
            return "UNKNOWN", ()
        return relation, (first, last)

    def _decide(self, status, origin, proof, message):
        self.status, self.decision_origin = status, origin
        self.decided_at = self.last_frame
        self.proof = proof
        self.events.append((self.last_frame, message))
        return status

    def finish_episode(self):
        """Record a declared episode end using only frames already observed."""
        relation, proof = self._stable_relation(self.recent)
        if relation in {"SEATED", "SEPARATED"}:
            status = "FAILURE" if relation == "SEATED" else "SUCCESS"
            if self.status == status:
                return status
            detail = "已有证据表明仍插着" if status == "FAILURE" else "已有证据表明已分离"
            return self._decide(status, "TERMINAL", proof, "任务已结束，" + detail)
        if self.status in {"SUCCESS", "FAILURE"}:
            expected = "SEPARATED" if self.status == "SUCCESS" else "SEATED"
            if not self.recent or self.recent[-1][1] in {expected, "UNKNOWN"}:
                return self.status
        return self._decide("UNCERTAIN", "TERMINAL", (), "任务已结束，终点画面未能确认插接状态")

    def finish_recording(self):
        if self.status in {"PENDING", "VERIFYING"}:
            return "CUTOFF"
        return self.status


class SocketVision:
    """Conservative geometry for the white strip and adapter in this camera setup."""
    def __init__(self):
        self.initial = None
        self.initial_candidate = None
        self.last_strip = None
        self.reference_dark = None

    @staticmethod
    def _components(hsv, value, saturation):
        mask = cv2.inRange(hsv, (0, 0, value), (179, saturation, 255))
        mask[:100] = 0
        mask[223:] = 0
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return sorted(((cv2.contourArea(contour), cv2.boundingRect(contour), contour)
                       for contour in contours if cv2.contourArea(contour) >= 110),
                      key=lambda item: item[0], reverse=True)

    @staticmethod
    def _strip(components):
        for area, box, contour in components:
            x, y, w, _ = box
            if 850 <= area <= 4450 and w >= 47 and 42 <= x and x + w <= 273 and y <= 205:
                return area, box, contour
        return None

    def _detached(self, hsv):
        for value, saturation in ((168, 58), (183, 48), (197, 45)):
            components = self._components(hsv, value, saturation)
            strip = self._strip(components)
            if not strip:
                continue
            area, box, contour = strip
            x, _, width, _ = box
            outside = np.ones(hsv.shape[:2], np.uint8)
            cv2.drawContours(outside, [contour], -1, 0, -1)
            distances = cv2.distanceTransform(outside, cv2.DIST_L2, 3)
            for candidate_area, candidate, candidate_contour in components:
                cx, cy, cw, ch = candidate
                if (not 135 <= candidate_area <= min(820, area * 0.33)
                        or min(cw, ch) < 11 or max(cw, ch) > 42
                        or cx < 22 or cy < 105 or cx + cw * 0.5 > x + width * 0.55):
                    continue
                points = candidate_contour[:, 0, :]
                rect_width, rect_height = cv2.minAreaRect(candidate_contour)[1]
                if candidate_area < 0.62 * rect_width * rect_height:
                    continue
                gap = float(distances[points[:, 1], points[:, 0]].min())
                if 1.8 <= gap <= 55:
                    return candidate
        return None

    @staticmethod
    def _protrusion(shape, strip):
        _, (x, _, w, _), contour = strip
        body = np.zeros(shape, np.uint8)
        cv2.drawContours(body, [contour], -1, 1, -1)
        columns = []
        for xi in range(x + round(w * 0.10), x + round(w * 0.72)):
            ys = np.flatnonzero(body[:, xi])
            if ys.size > 4:
                columns.append((xi, ys[0], ys[-1]))
        if not columns:
            return None
        points = np.array(columns)
        middle = points[(points[:, 0] > x + 0.46 * w) & (points[:, 0] < x + 0.68 * w)]
        left = points[points[:, 0] < x + 0.36 * w]
        if len(middle) < 5 or len(left) < 5:
            return None
        # Fit the lower edge locally. A gripper covering one side can
        # remove edge pixels and tilt a least-squares line through the gap.
        dx = middle[4:, 0] - middle[:-4, 0]
        dy = middle[4:, 2] - middle[:-4, 2]
        slopes = (np.polyfit(middle[:, 0], middle[:, 2], 1)[0], np.median(dy / dx))
        for slope in slopes:
            if abs(slope) > 0.65:
                continue
            middle_top = np.median(middle[:, 1] - slope * (middle[:, 0] - x))
            excess = float(middle_top - np.percentile(left[:, 1] - slope * (left[:, 0] - x), 20))
            if 5.3 <= excess <= 18:
                return excess
        return None

    def _arms(self, frame, box):
        x, y, w, h = box
        dark = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 0, 73)
        if self.reference_dark is None:
            self.reference_dark = dark.copy()
        _, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
        yrange = slice(max(0, y - 13), min(240, y + min(h, 41)))
        left_columns = slice(max(0, x - 13), min(320, x + round(w * 0.29)))
        left = labels[yrange, left_columns]
        previously_lit = self.reference_dark[yrange, left_columns] == 0
        right = labels[yrange, max(0, x + round(w * 0.74)):min(320, x + w + 14)]
        def touches(region, side):
            for label, count in zip(*np.unique(region, return_counts=True)):
                if not label or count < 18:
                    continue
                xx, yy, ww, hh, area = stats[label]
                if area < 220 or area > 22000:
                    continue
                if side == "left" and xx < 62 and xx + ww < 260:
                    if np.count_nonzero((region == label) & previously_lit) >= 26:
                        return True
                if side == "right" and xx + ww > 305 and xx > 82:
                    return True
            return False
        return touches(left, "left"), touches(right, "right")

    def observe(self, image, right_moved):
        frame = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        strip = self._strip(self._components(hsv, 168, 58))
        candidate = self._detached(hsv)
        if self.initial is None:
            self.initial = strip[1] if strip else ()
            self.initial_candidate = candidate

        if not strip:
            return SocketEvidence("UNKNOWN", "UNKNOWN", "UNKNOWN", None, None)

        box = strip[1]
        left, right = self._arms(frame, box)
        support = "CONTACT_CUE" if right else "NOT_SEEN"
        if right and self.last_strip is not None and np.linalg.norm(np.array(box[:2]) - self.last_strip[:2]) > 8:
            support = "UNKNOWN"
        self.last_strip = np.array(box)
        relation = "UNKNOWN"

        if candidate and candidate != self.initial_candidate and (right_moved or left):
            new_object = self.initial_candidate is None or np.linalg.norm(
                np.array(candidate[:2]) - self.initial_candidate[:2]) > 9
            if new_object:
                relation = "SEPARATED"
        protrusion = self._protrusion(frame.shape[:2], strip)
        if relation == "UNKNOWN" and protrusion is not None:
            # The block is visibly protruding over the socket end of the strip.
            relation = "SEATED"
        return SocketEvidence(relation, support, "NEAR" if left else "AWAY", box, candidate)

