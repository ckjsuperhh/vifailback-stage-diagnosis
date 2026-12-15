"""Bounded, event-triggered local visual-language review for the replay monitor."""
from collections import deque
import re
import json
from math import hypot
from base64 import b64encode
from urllib.request import Request, urlopen
from time import perf_counter

TASK_INSTRUCTIONS = {
    "grasp_cube_place_shelf": "Pick up the test tube and put it upright on the rack",
    "grasp_bottle_place_bowl": "Pick up the bottle and put it in the bowl",
    "grasp_coke_can_put_tray": "Pick up the can and put it on the tray",
    "grasp_duck_put_cup": "Pick up the toy duck and put it on the cup",
    "drag_basket_place_cube_ep1": "Pull the basket to the center and put the cube in it",
}
STATUS_GRAMMAR = 'root ::= "STATUS: " ("HELD" | "MISSED_GRASP" | "DROPPED" | "UNCERTAIN")'
BASKET_TASK = "drag_basket_place_cube_ep1"
ORDER_GRAMMAR = 'root ::= "STATUS: " ("ORDER_OK" | "ORDER_VIOLATION" | "UNCERTAIN")'


def summarize_evidence(samples):
    """Summarize observable changes without using a failure label."""
    if len(samples) < 2:
        return "Only one observation is available."
    intervals = [(samples[0], samples[-1])]
    if len(samples) > 2:
        intervals.extend(zip(samples, samples[1:]))
    lines = []
    for first, last in intervals:
        first_step, _, before = first
        last_step, _, after = last
        changes = []
        for arm, signal in before["arms"].items():
            current = after["arms"][arm]
            delta = current["measured"] - signal["measured"]
            direction = "wider" if delta > 0.002 else "narrower" if delta < -0.002 else "nearly unchanged"
            changes.append(f"{'left' if arm == '左' else 'right'} measured jaw opening {direction} ({delta:+.4f})")
        if before.get("eef_z") is not None and after.get("eef_z") is not None:
            delta = after["eef_z"] - before["eef_z"]
            direction = "up" if delta > 0.005 else "down" if delta < -0.005 else "nearly unchanged"
            changes.append(f"commanded wrist height {direction} ({delta:+.4f})")
        start, end = before.get("target_center"), after.get("target_center")
        if start is None or end is None:
            changes.append("target displacement unavailable (at least one endpoint not located)")
        else:
            dx, dy = end[0] - start[0], end[1] - start[1]
            direction = "down" if dy > 2 else "up" if dy < -2 else "nearly unchanged vertically"
            changes.append(f"target moved {hypot(dx, dy):.1f} pixels total; {direction} in image (dy={dy:+.1f}px, dx={dx:+.1f}px)")
        lines.append(f"Frames {first_step} to {last_step}: " + "; ".join(changes))
    return "\n".join(lines)


class LocalReviewer:
    def __init__(self, endpoint):
        self.endpoint = endpoint.rstrip("/")
        with urlopen(self.endpoint + "/health", timeout=5) as response:
            if json.load(response).get("status") != "ok":
                raise RuntimeError("Local Qwen server is not ready")

    def infer(self, task, samples, source, step, held_step=None, right_close_step=None,
              grasp_reference=None, verification_window=()):
        content = [{"type": "text", "text": (
            TASK_INSTRUCTIONS[task] + ". Compare these chronological camera frames. "
            "Opening increases when jaws open. Height is commanded, not measured."
        )}]
        if held_step is not None:
            content.append({"type": "text", "text": (
                f"At frame {held_step} the monitor observed the bottle moving up with the gripper. "
                "That observation only describes the earlier frame. Pixel y increases downward. "
                "Check whether the bottle still moves with the gripper at the final frame. "
                "Prior holding followed by the bottle moving down while the gripper rises and opens is evidence of separation."
            )})
        for frame, jpeg, observation in samples:
            arms = ", ".join(
                f"{'left' if arm == '左' else 'right'} cmd={signal['command']:.3f} actual={signal['measured']:.3f}"
                for arm, signal in observation["arms"].items()
            )
            if grasp_reference is not None and frame == grasp_reference["step"]:
                caption = f"Frame {frame}: reference image of the target before pickup. Target pixel={grasp_reference['center']}."
            else:
                caption = f"Frame {frame}: {arms}, commanded z={observation.get('eef_z')}, detected target pixel={observation.get('target_center')}."
            content.append({"type": "text", "text": caption})
            content.append({"type": "image_url", "image_url": {
                "url": "data:image/jpeg;base64," + b64encode(jpeg).decode("ascii")
            }})
        if grasp_reference is not None:
            x, y = grasp_reference["center"]
            offsets = []
            for frame, _, observation in verification_window:
                target_x, target_y = observation["target_center"]
                offsets.append(f"frame {frame}: {hypot(target_x - x, target_y - y):.1f} px")
            arm = grasp_reference["arm"]
            obs = samples[-1][2]
            lift = obs["eef_z"] - grasp_reference["height"]
            opening = obs["arms"][arm]["command"] - grasp_reference["command"]
            evidence_summary = (
                f"Grasp attempt began at frame {grasp_reference['start']}. Jaw opening command change: {opening:+.4f}. "
                f"Commanded wrist height increased by {lift:.4f} from the grasp-phase low height "
                f"{grasp_reference['height']:.4f} to {obs['eef_z']:.4f}.\n"
                f"Original target position from frame {grasp_reference['step']}: ({x}, {y}) px. "
                "Distances from original position during the lift check: " + ", ".join(offsets) + ". "
                "Use the original frame for object position only. Use the grasp-phase low height for wrist lift."
            )
        else:
            evidence_summary = summarize_evidence(samples)
        content.append({"type": "text", "text": "Measured changes (positive image y means down):\n" + evidence_summary})
        if task == BASKET_TASK:
            right_event = (
                f"A sustained right gripper close was observed at frame {right_close_step}."
                if right_close_step is not None
                else "No sustained right gripper close was observed before the current frame."
            )
            instruction = (
                f"At frame {step} the left gripper has closed. {right_event} "
                "Check from the images and observed history if the right arm first dragged the basket "
                "toward the center before the left grasp. A right gripper close alone does not establish basket movement. "
                "Answer STATUS: ORDER_OK if the order is supported, STATUS: ORDER_VIOLATION if the left grasp "
                "clearly came before the required basket movement, or STATUS: UNCERTAIN if evidence is missing."
            )
            grammar = ORDER_GRAMMAR
        else:
            instruction = (
                f"Classify the target state at the final frame {step}; earlier frames are context. "
                "HELD means the target is still moving with the gripper. "
                "MISSED_GRASP means the target stayed near its original location after an attempted lift. "
                "DROPPED means earlier holding followed by target separation, for example the target moves "
                "down while commanded wrist height rises and the jaws open. "
                "UNCERTAIN means insufficient evidence for any of those states. "
                "Use the measured changes and images together. Answer with exactly one STATUS label."
            )
            grammar = STATUS_GRAMMAR
        content.append({"type": "text", "text": instruction})
        request = Request(
            self.endpoint + "/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": content}],
                             "grammar": grammar, "max_tokens": 16,
                             "temperature": 0, "stream": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        started = perf_counter()
        status, output, error = "ERROR", "", None
        try:
            with urlopen(request, timeout=45) as response:
                output = json.load(response)["choices"][0]["message"]["content"].strip()
            match = re.fullmatch(r"STATUS:\s*(HELD|MISSED_GRASP|DROPPED|UNCERTAIN|ORDER_OK|ORDER_VIOLATION)", output)
            status = match.group(1).upper() if match else "UNPARSED"
            if not output:
                error = "No generated text"
        except (OSError, ValueError, KeyError, IndexError, AttributeError, TypeError) as exc:
            error = str(exc)
        return {
            "step": step, "trigger": source, "frames": [item[0] for item in samples],
            "status": status, "text": output, "error": error,
            "evidence_summary": evidence_summary,
            "seconds": round(perf_counter() - started, 3),
        }


class EpisodeReview:
    def __init__(self, reviewer, task):
        self.reviewer = reviewer
        self.task = task
        self.recent = deque(maxlen=8)
        self.anchor = None
        self.held = None
        self.first_located = None
        self.reviewed_lift = False
        self.last = None
        self.basket = BasketOrderReview() if task == BASKET_TASK else None

    def update(self, step, jpeg, result):
        observation = result["observation"]
        current = (step, jpeg, observation)
        if self.basket is not None:
            if self.last is not None:
                return dict(self.last, called=False)
            samples = self.basket.update(current)
            if samples is None:
                return None
            right = self.basket.right_close
            self.last = self.reviewer.infer(
                self.task, samples, "双臂操作顺序检查", step,
                right_close_step=right[0] if right else None,
            )
            self.last["frame_strategy"] = "双臂阶段证据帧"
            print(f"VLM basket frame={step} status={self.last['status']} {self.last['seconds']}s", flush=True)
            return dict(self.last, called=True)
        stage = result["stage"]
        if "夹爪张开" in stage:
            self.anchor = self.held = None
            self.reviewed_lift = False
        if "夹爪收拢" in stage and self.anchor is None:
            self.anchor = self.recent[-1] if self.recent else current
        self.recent.append(current)
        if self.first_located is None and observation.get("target_center") is not None:
            self.first_located = current
        if "持物转运" in stage and self.held is None:
            self.held = current
        trigger = None
        if result["alert"]:
            trigger = "规则首次报警"
        elif self.anchor is not None and not self.reviewed_lift and (
            "抬升确认" in stage or "持物转运" in stage
            or (self.anchor and observation.get("eef_z") is not None
                and self.anchor[2].get("eef_z") is not None
                and observation["eef_z"] - self.anchor[2]["eef_z"] >= 0.08
                and step > self.anchor[0])
        ):
            trigger = "抬升检查"
        if trigger:
            self.reviewed_lift = True
            diagnostic = result.get("diagnostic")
            event = next((item for item in result["retrieved_events"] if "evidence_steps" in item), None)
            grasp_reference = None
            verification_window = []
            strategy = "常规关键帧"
            if result["alert"] and event:
                by_step = {item[0]: item for item in self.recent}
                samples = [by_step[index] for index in event["evidence_steps"] if index in by_step]
                held_step = event["step"]
                strategy = "滑落证据帧" if len(samples) == len(event["evidence_steps"]) else "滑落证据帧（部分已离开窗口）"
            else:
                by_step = {item[0]: item for item in (self.held or self.anchor, self.recent[0], current) if item}
                samples = [by_step[index] for index in sorted(by_step)]
                held_step = None
                grasp_event = next((item for item in result["retrieved_events"]
                                    if item.get("failure") == "missed_grasp"), None)
                if result["alert"] and grasp_event:
                    candidates = [self.first_located, self.anchor, *self.recent]
                    reference = next((item for item in candidates if item
                                      and item[0] == grasp_event["step"]
                                      and item[2].get("target_center") is not None), None)
                    verification = list(self.recent)[-4:]
                    if len(verification) == 4 and all(
                        item[2].get("target_center") is not None for item in verification
                    ):
                        grasp_reference = grasp_event
                        verification_window = verification
                        samples = [reference, verification[0], current] if reference else [verification[0], verification[1], current]
                        strategy = "抓取前原位与抬升证据帧"
            self.last = self.reviewer.infer(
                self.task, samples, trigger, step, held_step=held_step,
                grasp_reference=grasp_reference, verification_window=verification_window,
            )
            self.last.update(frame_strategy=strategy, held_step=held_step)
            if diagnostic:
                expected = {"bottle_drop": "DROPPED", "missed_grasp": "MISSED_GRASP"}.get(diagnostic["failure"])
                self.last["agreement"] = (
                    "一致" if expected and self.last["status"] == expected
                    else "分歧" if expected and self.last["status"] in ("HELD", "DROPPED", "MISSED_GRASP")
                    else "待确认"
                )
            print(f"VLM frame={step} status={self.last['status']} {self.last['seconds']}s", flush=True)
            return dict(self.last, called=True)
        return dict(self.last, called=False) if self.last else None


class BasketOrderReview:
    """Keep the scene reference and first sustained close of each arm."""
    def __init__(self):
        self.initial = None
        self.right_close = None
        self.recent = deque(maxlen=8)

    def update(self, current):
        if self.initial is None:
            self.initial = current
        self.recent.append(current)
        if len(self.recent) < self.recent.maxlen:
            return None
        closed = {}
        for arm in ("右", "左"):
            signals = [sample[2]["arms"][arm]["command"] for sample in self.recent]
            closed[arm] = max(signals[:5]) - signals[-1] >= 0.012 and max(signals[-3:]) - min(signals[-3:]) <= 0.003
        if closed["右"] and self.right_close is None:
            self.right_close = current
        if closed["左"]:
            frames = [self.initial, self.right_close or self.recent[0], current]
            by_step = {sample[0]: sample for sample in frames}
            return [by_step[step] for step in sorted(by_step)]
        return None

