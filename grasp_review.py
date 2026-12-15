
"""Causal missed-grasp check for the pink source cup in ViFailback."""

from collections import deque
from math import ceil, hypot

import cv2

from eval_streaming import make_shot

POUR_TASK = "pour_water_transparent_cup_ep1"
TRIGGER = "抓取复核"
RECOVERY = {
    "high": "暂停搬运和倒水，重新抓取粉色源杯。",
    "low": "退到杯柄旁的预抓取位置，张开右夹爪，对准杯柄后重新闭合，再小幅抬起。",
    "verify": "确认粉色杯随右夹爪一同离开桌面，再继续倒水。",
}


def red_regions(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.bitwise_or(cv2.inRange(hsv, (0, 81, 71), (14, 255, 255)),
                         cv2.inRange(hsv, (166, 81, 71), (179, 255, 255)))
    mask[:20] = 0
    mask[138:] = 0
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    return [(int(stat[4]), tuple(center)) for stat, center in zip(stats[1:], centers[1:]) if stat[4] >= 130]


class PourGraspReview:
    def __init__(self, fps):
        self.interval = max(1, round(fps * 0.08))
        self.close_interval = max(1, ceil(fps * 0.24))
        self.confirm_frames = max(1, ceil(fps * 0.16))
        self.attempt_limit = ceil(fps * 3)
        self.recent = deque()
        self.reviews = []
        self.source = None
        self.attempt = None
        self.confirming = None

    def observe(self, sample):
        frame, image, signals = sample
        if frame % self.interval:
            return
        regions = red_regions(image)
        if frame == 0 and regions:
            # The largest substantial red patch at the beginning identifies
            # the filled source cup in this task's overhead view.
            area, center = max(regions, key=lambda item: item[0])
            if 250 <= area <= 1100:
                self.source = area, center
        if self.source is None:
            return
        jaw = signals["right_opening"]
        height = signals["right_z_command"]
        while self.recent and frame - self.recent[0][0] > self.close_interval:
            self.recent.popleft()
        was_open = any(item[1]["right_opening"] >= 0.035 for item in self.recent)
        self.recent.append((frame, signals))
        if jaw >= 0.035:
            self.attempt = self.confirming = None
            return
        if self.attempt is None:
            if was_open and jaw <= 0.018 and height <= 0.17:
                self.attempt = sample
            return
        before, _, feedback = self.attempt
        if frame - before > self.attempt_limit:
            self.attempt = self.confirming = None
            return
        if height - feedback["right_z_command"] < 0.08:
            self.confirming = None
            return
        area, center = self.source
        source_visible = any(
            0.32 * area <= size <= 1.7 * area
            and hypot(location[0] - center[0], location[1] - center[1]) <= 7
            for size, location in regions
        )
        if not source_visible or jaw > 0.004:
            self.confirming = None
            return
        if self.confirming is None:
            self.confirming = sample
        if frame - self.confirming[0] < self.confirm_frames:
            return
        if self.reviews and self.reviews[-1]["fault"]["before"] == before:
            return
        shots = [make_shot(*entry) for entry in (self.attempt, self.confirming, sample)]
        self.reviews.append({
            "kind": "process", "trigger": TRIGGER, "frame": frame, "window_start": before,
            "prediction": "FAILURE", "process_status": "FAULT", "error": None, "seconds": 0.0,
            "fault": {"type": "MISSED_GRASP", "before": before, "after": frame},
            "evidence": [
                {"step": before, "evidence": "右夹爪在低位闭合"},
                {"step": self.confirming[0], "evidence": "右夹爪已抬高并接近空闭，粉杯仍在原处"},
                {"step": frame, "evidence": "再次看到粉杯留在原处，确认抓取落空"},
            ],
            "shots": shots, "suggestion": RECOVERY,
        })

