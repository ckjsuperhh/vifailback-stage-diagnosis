"""Run generated checkpoints against only the observations available at each event."""

from collections import Counter, deque
from math import dist

import cv2

from eval_balanced import request_review
from eval_streaming import make_shot, observations
from goal_checks import combine_checks, goal_frames
from socket_window import SocketVision


ANSWER_GRAMMAR = 'root ::= "YES" | "NO" | "UNKNOWN"'
ANSWER_PATTERN = r"(YES|NO|UNKNOWN)"
GOAL_STATUS = {"YES": "SUCCESS", "NO": "FAILURE", "UNKNOWN": "UNCERTAIN", "ERROR": "ERROR"}
VISUAL_PROMPT = (
    "Answer the single question from visible camera evidence only. Frames are chronological. "
    "Robot command labels are cues, not proof. Answer YES only when the stated physical condition is clearly visible, "
    "NO only when the visible evidence contradicts it, and UNKNOWN if decisive evidence is hidden or ambiguous."
)


class ArmEvents:
    """Track command boundaries and retain the few frames needed by a pending attempt."""

    def __init__(self, arm, fps):
        self.arm = arm
        self.window = deque(maxlen=max(3, round(fps * 0.24) + 1))
        self.settle_frames = max(2, round(fps * 0.24))
        self.jaw_direction = 0
        self.last_motion = None
        self.has_commands = False
        self.motion_start = None
        self.close = self.before_close = self.release = self.before_release = self.after_release = self.peak = None
        self.lifted = False

    def value(self, sample, name):
        return sample[2][f"{self.arm}_{name}_command"]

    def position(self, sample):
        return tuple(self.value(sample, axis) for axis in "xyz")

    def observe(self, sample):
        self.window.append(sample)
        # ViFailback uses all-zero position and opening commands for an unrecorded arm.
        self.has_commands = self.has_commands or any(self.position(sample)) or bool(self.value(sample, "opening"))
        first = self.window[0]
        events = {}
        change = self.value(sample, "opening") - self.value(first, "opening")
        direction = -1 if change <= -0.012 else 1 if change >= 0.012 else 0
        if direction != self.jaw_direction:
            if direction == -1:
                self.before_close, self.close, self.peak = first, sample, sample
                self.lifted = False
                self.release = self.before_release = self.after_release = None
            elif direction == 1:
                self.before_release, self.release, self.after_release = first, sample, None
                events["GRIPPER_OPEN"] = first
            self.jaw_direction = direction
        if self.close and not self.release and self.value(sample, "z") > self.value(self.peak, "z"):
            self.peak = sample
            if not self.lifted and self.value(sample, "z") - self.value(self.close, "z") >= 0.045:
                self.lifted = True
                events["LIFT_AFTER_CLOSE"] = self.before_close
        if self.release and not self.after_release and sample[0] - self.release[0] >= self.settle_frames:
            self.after_release = sample
        if dist(self.position(first), self.position(sample)) >= 0.025:
            if self.motion_start is None:
                self.motion_start = first
                events["MOTION_STARTED"] = first
            self.last_motion = sample[0]
        elif self.last_motion is not None and sample[0] - self.last_motion >= self.settle_frames:
            events["MOTION_SETTLED"] = self.motion_start
            self.motion_start = self.last_motion = None
        return events

    def permitted(self, prerequisite):
        return prerequisite == "NONE" or (self.close is not None if prerequisite == "CLOSE" else self.lifted)

    def anchors(self, evidence, before, event):
        if evidence == "ATTEMPT":
            return (self.before_close, self.peak)
        if evidence == "CARRY":
            return (self.before_close, self.peak, event)
        if evidence == "MOVEMENT":
            return (before, event)
        if evidence == "RELEASE":
            return (self.before_release, self.release, self.after_release)
        return ()


class SupportGraspEvents:
    """Verify each stabilized right-arm closing attempt once, even without a pull."""

    def __init__(self):
        self.checked_close = None

    def observe(self, arm, events, sample):
        if arm.close is None or arm.release is not None:
            return None
        close_frame = arm.close[0]
        if self.checked_close == close_frame or sample[0] - close_frame < arm.settle_frames:
            return None
        opening = [arm.value(item, "opening") for item in arm.window]
        settled = max(opening) - min(opening) <= 0.004 and dist(
            arm.position(arm.window[0]), arm.position(sample)
        ) <= 0.012
        if not settled and "LIFT_AFTER_CLOSE" not in events:
            return None
        self.checked_close = close_frame
        return (arm.before_close, arm.close)


class SceneEvents:
    """Time a candidate action boundary when commanded movement cannot be used."""

    def __init__(self, fps):
        self.window = deque(maxlen=max(3, round(fps * 0.20) + 1))
        self.settle_frames = max(2, round(fps * 0.24))
        self.started = self.most_recent_motion = None

    def observe(self, sample):
        small = cv2.resize(sample[1], (96, 72), interpolation=cv2.INTER_AREA)
        grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        self.window.append((sample, grey))
        before, reference = self.window[0]
        changed = cv2.compare(cv2.absdiff(grey, reference), 23, cv2.CMP_GT)
        moving = cv2.countNonZero(changed) >= grey.size * 0.023
        if moving:
            if self.started is None:
                self.started = before
            self.most_recent_motion = sample[0]
        elif self.started is not None and sample[0] - self.most_recent_motion >= self.settle_frames:
            start = self.started
            self.started = self.most_recent_motion = None
            return start
        return None


class PullEvents:
    """Causal plug-area cues from the existing calibrated top-view geometry."""

    def __init__(self, fps):
        self.vision = SocketVision()
        self.interval = max(1, round(fps * 0.2))
        self.recent = deque(maxlen=3)
        self.near = self.away = self.attempt = 0
        self.active = self.right_moved = False
        self.approach = self.last_near = self.initial_right = None
        self.before_approach = ()

    def observe(self, sample):
        frame, image, signals = sample
        if frame % self.interval:
            return {}
        pose = signals["right_z_command"], signals["right_opening"]
        if self.initial_right is None:
            self.initial_right = pose
        self.right_moved |= abs(pose[0] - self.initial_right[0]) > 0.06 or abs(pose[1] - self.initial_right[1]) > 0.035
        view = self.vision.observe(image, self.right_moved)
        events = {}
        if view.left == "NEAR":
            self.near += 1
            self.away = 0
            self.last_near = sample
            if not self.active and self.near == 1:
                self.approach = sample
                self.before_approach = tuple(self.recent)
            if not self.active and self.near >= 2:
                self.attempt += 1
                self.active = True
                events["PULL_START"] = (*self.before_approach, self.approach)
        else:
            self.near = 0
            self.away = self.away + 1 if view.left == "AWAY" else 0
            if self.active and self.away == 2:
                self.active = False
                events["PULL_END"] = (self.approach, self.last_near, sample)
        self.recent.append(sample)
        return events


def frame_map(anchors, current):
    return {sample[0]: sample for sample in [*anchors, current] if sample is not None}


def visual_review(endpoint, instruction, shots, question, *, process=False):
    prompt = VISUAL_PROMPT
    if process:
        prompt += " A process check needs a visibly attempted action and an observable result. "
        prompt += "Use UNKNOWN if the attempt is still in progress, is not shown, or the result is obscured."
    return request_review(endpoint, instruction, shots, prompt, question, ANSWER_GRAMMAR, ANSWER_PATTERN, 12)


def check_process(endpoint, instruction, rule, event_frame, trigger, shots, remaining):
    if rule["fault"] == "MISSED_GRASP":
        instruction += (" To confirm a grasp, look for the target coming up with the jaws. Only a visible "
                        "empty withdrawal with the target left at its original location contradicts grasp success.")
    elif rule["fault"] == "DROP":
        instruction += (" A drop requires earlier visible possession and later separation outside the "
                        "intended destination. If earlier possession is unclear, use UNKNOWN.")
    entry_check = trigger in ("PULL_START", "MOTION_STARTED")
    if entry_check:
        instruction += (" Judge the prerequisite at the entry boundary from the preceding images. "
                        "The next action can still be in progress. A nearby gripper alone does not prove support.")
    if trigger == "SUPPORT_GRASP_DONE":
        instruction += (" Check only the right-jaw attempt. Holding the socket on the table counts. "
                        "If the right jaw tips are visibly beside or over the wrong part instead of bracing "
                        "the socket body, answer NO. If actual jaw contact is occluded, answer UNKNOWN.")
    if trigger == "PULL_END":
        instruction += (" The judged outcome is physical connector separation. A hand opening or moving away "
                        "does not establish that the connector left its socket. If the connector is obscured, use UNKNOWN.")
    response = visual_review(endpoint, instruction, shots, rule["question"], process=not entry_check)
    answer = response["prediction"]
    prediction = "ERROR" if answer == "ERROR" else "UNCERTAIN"
    review = {
        **response, "kind": "process", "prediction": prediction,
        "process_status": {"ERROR": "ERROR", "YES": "CLEAR"}.get(answer, "UNKNOWN"),
        "frame": shots[-1]["frame"], "trigger": trigger, "event_frame": event_frame,
        "rule_id": rule["id"], "stage": rule["stage"], "boundary": "entry" if entry_check else "exit",
        "question": rule["question"], "answer": answer,
        "window_start": shots[0]["frame"], "shots": shots, "evidence": [],
    }
    if answer != "NO":
        return review
    if remaining < 3:
        review["alarm_withheld"] = "疑似异常，已用完本轨迹的复核预算"
        return review
    applicable = visual_review(endpoint, instruction, shots, rule["applicability"])
    review.update(applicability={**applicable, "question": rule["applicability"]},
                  seconds=round(response["seconds"] + applicable["seconds"], 3))
    if applicable["prediction"] != "YES":
        review["alarm_withheld"] = "未确认进入下一阶段" if entry_check else "未看到明确的动作尝试及结果"
        if applicable["prediction"] == "ERROR":
            review.update(prediction="ERROR", process_status="ERROR", error=applicable["error"])
        return review
    verification = visual_review(endpoint, instruction, shots, rule["verification"], process=not entry_check)
    review.update(verification={**verification, "question": rule["verification"]},
                  seconds=round(review["seconds"] + verification["seconds"], 3))
    if verification["prediction"] == "NO":
        review.update(prediction="FAILURE", process_status="FAULT", suggestion=rule["recovery"],
                      fault={"type": rule["fault"], "before": shots[0]["frame"], "after": shots[-1]["frame"]})
    elif verification["prediction"] == "ERROR":
        review.update(prediction="ERROR", process_status="ERROR", error=verification["error"])
    else:
        review["alarm_withheld"] = "第二次视觉检查未确认异常"
    return review


def check_terminal(endpoint, dataset, episode, current, arms, timeline, rules, stage_rule=None, stage_review=None):
    checks, all_shots = [], {}
    for rule in rules:
        arm = arms[rule["arm"]]
        anchors = timeline if rule["evidence"] == "TIMELINE" else arm.anchors(rule["evidence"], None, None)
        # Reuse decoded frames at the original camera resolution for terminal checks.
        indices = sorted(frame_map(anchors, current))
        missing = [index for index in indices if index not in all_shots]
        if missing:
            all_shots.update(goal_frames(dataset / episode["video"], missing))
        shots = [all_shots[index] for index in indices]
        if rule["evidence"] in ("ATTEMPT", "CARRY", "RELEASE") and len(shots) < 2:
            response = dict(prediction="UNKNOWN", raw="缺少对应历史帧", error=None, seconds=0, attempts=0)
            calls = 0
        else:
            response = visual_review(endpoint, episode["instruction"], shots, rule["question"])
            calls = 1
        checks.append({
            **response, "rule_id": rule["id"], "label": rule["stage"], "criterion": rule["question"],
            "answer": response["prediction"], "prediction": GOAL_STATUS[response["prediction"]],
            "frames": indices, "model_calls": calls, "sampled_images": len(shots) if calls else 0,
        })
    if stage_rule:
        status = stage_review["process_status"] if stage_review else "UNKNOWN"
        answer = {"FAULT": "NO", "CLEAR": "YES", "ERROR": "ERROR"}.get(status, "UNKNOWN")
        stage_shots = stage_review["shots"] if stage_review else []
        checks.insert(0, {
            "rule_id": stage_rule["id"], "label": stage_rule["stage"] + "（阶段验收）",
            "criterion": stage_rule["question"], "answer": answer, "prediction": GOAL_STATUS[answer],
            "frames": [shot["frame"] for shot in stage_shots], "model_calls": 0, "sampled_images": 0,
            "raw": answer if stage_review else "未取得可用的阶段验收证据",
            "seconds": 0, "attempts": 0, "error": stage_review.get("error") if stage_review else None,
        })
        for shot in stage_shots:
            all_shots.setdefault(shot["frame"], shot)
        rules = [stage_rule, *rules]
    result = combine_checks(checks)
    failed = next((rule for rule, check in zip(rules, checks) if check["prediction"] == "FAILURE"), None)
    review = {
        "kind": "goal", "frame": current[0], "trigger": "终点验收", "prediction": result,
        "goal_answer": result, "criterion": " / ".join(check["criterion"] for check in checks),
        "checks": checks, "shots": [all_shots[index] for index in sorted(all_shots)],
        "raw": " | ".join(f'{check["rule_id"]}: {check["raw"]}' for check in checks),
        "error": next((check["error"] for check in checks if check["error"]), None) if result == "ERROR" else None,
        "seconds": round(sum(check["seconds"] for check in checks), 3),
        "attempts": sum(check["attempts"] for check in checks),
        "evidence": [], "window_start": min(all_shots),
    }
    if failed and any(failed["recovery"].values()):
        review["suggestion"] = failed["recovery"]
    return review


def run_checkpoints(endpoint, dataset, episode, fps, plan, process_budget):
    arms = {arm: ArmEvents(arm, fps) for arm in ("left", "right")}
    process = [rule for rule in plan["rules"] if rule["trigger"] != "END"]
    goals = [rule for rule in plan["rules"] if rule["trigger"] == "END"]
    scene = SceneEvents(fps) if any(rule["trigger"] == "SCENE_MOTION_SETTLED"
                                    or rule["fault"] == "FAILED_ACTION" for rule in process) else None
    pull = PullEvents(fps) if any(rule["trigger"] in ("PULL_START", "PULL_END") for rule in process) else None
    support = SupportGraspEvents() if any(rule["trigger"] == "SUPPORT_GRASP_DONE" for rule in process) else None
    order = {rule["id"]: index for index, rule in enumerate(process)}
    stage_rule = next((rule for rule in process if rule["id"] == plan.get("stage_goal")), None)
    stage_review = None
    action_anchors = deque(maxlen=3)
    trace = Counter()
    reviews, pending = [], []
    initial = current = None
    used = 0
    for current in observations(dataset, episode, horizontal=True):
        frame = current[0]
        if initial is None:
            initial = current
        triggered = {side: arm.observe(current) for side, arm in arms.items()}
        if support is not None:
            right = triggered["right"]
            anchors = support.observe(arms["right"], right, current)
            if anchors is not None:
                right["SUPPORT_GRASP_DONE"] = anchors
        pull_events = pull.observe(current) if pull is not None else {}
        if support is not None and "LIFT_AFTER_CLOSE" in triggered["right"] and (pull is None or not pull.attempt):
            triggered["right"]["SUPPORT_LIFT"] = triggered["right"]["LIFT_AFTER_CLOSE"]
        for event in pull_events:
            trace[f"event:left:{event}"] += 1
        if "PULL_START" in pull_events:
            superseded = [check for check in pending if check[4] in ("PULL_END", "SUPPORT_LIFT")]
            for _, _, rule, _, _, _ in superseded:
                trace[f"retried_before_confirmation:{rule['id']}"] += 1
            pending = [check for check in pending if check[4] not in ("PULL_END", "SUPPORT_LIFT")]
        scene_before = scene.observe(current) if scene is not None else None
        if scene_before is not None:
            trace["event:scene:SCENE_MOTION_SETTLED"] += 1
        if any(triggered.values()) or scene_before is not None or pull_events:
            action_anchors.append(current)
        for side, events in triggered.items():
            for event in events:
                trace[f"event:{side}:{event}"] += 1
        for rule in process:
            side, trigger, ident = rule["arm"], rule["trigger"], rule["id"]
            arm = arms[side]
            is_pull = trigger in ("PULL_START", "PULL_END")
            fallback = (not arm.has_commands and rule["fault"] == "FAILED_ACTION"
                        and trigger not in ("SCENE_MOTION_SETTLED", "MOTION_STARTED", "SUPPORT_GRASP_DONE") and not is_pull)
            actual_trigger = "SCENE_MOTION_SETTLED" if fallback else trigger
            if is_pull:
                before = pull_events.get(trigger)
            elif actual_trigger == "SCENE_MOTION_SETTLED":
                before = scene_before
            else:
                before = triggered[side].get(trigger)
            if before is None:
                continue
            prerequisite = "LIFT" if rule is stage_rule else rule["requires"]
            if not fallback and not arm.permitted(prerequisite):
                trace[f"prerequisite_missing:{ident}"] += 1
                continue
            if is_pull or trigger == "SUPPORT_GRASP_DONE":
                anchors = before
            elif trigger == "MOTION_STARTED":
                anchors = (before, *tuple(arm.window)[-3:-1])
            elif fallback:
                anchors = (before, current)
                trace[f"scene_fallback:{ident}"] += 1
            elif rule["evidence"] == "TIMELINE":
                anchors = (initial, *action_anchors)
            else:
                anchors = arm.anchors(rule["evidence"], before, current)
            if rule is stage_rule:
                # A later candidate placement supersedes evidence from the preceding attempt.
                stage_review = None
                pending = [check for check in pending if check[2] is not stage_rule]
                anchors = (arm.before_close, arm.before_release)
            due = frame + round(rule["delay_ms"] * fps / 1000)
            pending.append((due, frame, rule, anchors, actual_trigger, pull.attempt if is_pull else None))
            trace[f"scheduled:{ident}"] += 1
        ready = sorted((check for check in pending if check[0] <= frame),
                       key=lambda check: (check[0], order[check[2]["id"]]))
        pending = [check for check in pending if check[0] > frame]
        for _, event_frame, rule, anchors, actual_trigger, attempt in ready:
            ident = rule["id"]
            if used >= process_budget:
                trace[f"budget_skipped:{ident}"] += 1
                continue
            samples = frame_map(anchors, current)
            if len(samples) < 2:
                trace[f"evidence_missing:{ident}"] += 1
                continue
            shots = [make_shot(*samples[index]) for index in sorted(samples)]
            result = check_process(endpoint, episode["instruction"], rule, event_frame, actual_trigger, shots, process_budget - used)
            if attempt is not None:
                result["attempt"] = attempt
            if rule is stage_rule:
                stage_review = result
            reviews.append(result)
            used += 1 + ("applicability" in result) + ("verification" in result)
            trace[f"reviewed:{ident}"] += 1
    if current is None:
        raise ValueError(f"Empty episode {episode['episode_index']}")
    for _, _, rule, _, _, _ in pending:
        trace[f"window_incomplete:{rule['id']}"] += 1
    reviews.append(check_terminal(endpoint, dataset, episode, current, arms, (initial, *action_anchors),
                                  goals, stage_rule, stage_review))
    return reviews, dict(trace)

