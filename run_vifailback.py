"""Export causal monitoring and camera frames for ViFailback episodes."""
import argparse
from base64 import b64encode
from collections import deque
import json
from pathlib import Path
from statistics import median

import cv2
import h5py
import numpy as np

FPS = 25
WINDOW = 8
MODES = ("current", "window", "hybrid")
FAILURES = {
    "missed_grasp": "疑似未夹到", "opened_during_lift": "抬升中夹爪张开",
    "bottle_drop": "瓶子滑落",
}
LEFT = ("左", 6)
RIGHT = ("右", 13)
TASKS = {
    "grasp_cube_place_shelf": ("试管放上架", "用右臂抓取试管并竖直放到架上", "试管", (RIGHT,)),
    "grasp_bottle_place_bowl": ("瓶子放入碗", "用左臂抓取瓶子并放入粉色碗", "瓶子", (LEFT,)),
    "grasp_coke_can_put_tray": ("可乐罐放上托盘", "用右臂抓取可乐罐并放到绿色托盘上", "可乐罐", (RIGHT,)),
    "grasp_duck_put_cup": ("小鸭放在杯上", "用右臂抓取黄色小鸭并放在杯上", "小鸭", (RIGHT,)),
    "drag_basket_place_cube_ep1": (
        "拖篮后放积木", "右臂将篮子拖到桌子中央，左臂抓起蓝色积木放进篮里", "积木", (RIGHT, LEFT),
    ),
}
TUBE_TASK = "grasp_cube_place_shelf"
CAN_TASK = "grasp_coke_can_put_tray"
BOTTLE_TASK = "grasp_bottle_place_bowl"
DUCK_TASK = "grasp_duck_put_cup"


def locate_can(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (105, 100, 35), (145, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        left, top, width, height = cv2.boundingRect(contour)
        if area >= 350 and height >= 32 and height > 1.15 * width:
            candidates.append((area, (left + width / 2, top + height / 2)))
    return max(candidates)[1] if candidates else None


def locate_duck(image):
    region = image[105:192, 140:262]
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (105, 120, 60), (140, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        left, top, width, height = cv2.boundingRect(contour)
        if area >= 55 and 0.4 <= width / height <= 1.8 and width <= 38 and height <= 38:
            candidates.append((area, (140 + left + width / 2, 105 + top + height / 2)))
    return max(candidates)[1] if candidates else None


def locate_bottle_cap(image, previous):
    region = image[50:189, 50:177]
    mask = cv2.inRange(region, (180, 165, 188), (255, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        left, top, width, height = cv2.boundingRect(contour)
        if 75 <= area <= 240 and 12 <= width <= 23 and 9 <= height <= 27:
            center = (50 + left + width / 2, 50 + top + height / 2)
            if previous is None:
                if center[0] < 118:
                    candidates.append((-area, center))
            else:
                distance = float(np.linalg.norm(np.subtract(center, previous)))
                if distance <= 25:
                    candidates.append((distance, center))
    return min(candidates)[1] if candidates else None


class BottleDropCheck:
    def __init__(self):
        self.attempt = None
        self.held = None
        self.drop = None
        self.lift_frames = 0
        self.fall_frames = 0

    def update(self, obs, previous, delta):
        step, center, height = obs["step"], obs["target_center"], obs["eef_z"]
        if self.drop:
            return self.drop
        if self.attempt is None:
            if delta < -0.001 and height <= 0.16 and center is not None:
                self.attempt = {"step": step, "y": center[1], "height": height,
                                "command": previous["command"], "min_measured": obs["measured"]}
            return None, None, None
        attempt = self.attempt
        if self.held is None:
            if step - attempt["step"] > 2 * FPS or delta > 0.001:
                self.attempt = None
                self.lift_frames = 0
                return None, None, None
            attempt["min_measured"] = min(attempt["min_measured"], obs["measured"])
            lifted = (
                center is not None and attempt["y"] - center[1] >= 14
                and height - attempt["height"] >= 0.025
                and attempt["command"] - obs["command"] >= 0.012
            )
            self.lift_frames = self.lift_frames + 1 if lifted else 0
            if self.lift_frames >= 3:
                self.held = {"kind": "瓶子随左夹爪抬起", "step": step, "arm": "左",
                             "start": attempt["step"], "failure": "bottle_drop"}
                attempt.update(highest_y=center[1], highest_step=step, height_at_highest_y=height, max_height=height)
            else:
                return None, None, None
        attempt["max_height"] = max(attempt["max_height"], height)
        reopened = obs["measured"] - attempt["min_measured"] >= 0.006
        if reopened and height < attempt["max_height"] - 0.04:
            self.attempt = self.held = None
            self.lift_frames = self.fall_frames = 0
            return "放置确认", "左臂已下降后张爪，观察瓶子是否进入目标碗。", None
        if center is not None and center[1] < attempt["highest_y"]:
            attempt.update(highest_y=center[1], highest_step=step, height_at_highest_y=height)
        descent = center[1] - attempt["highest_y"] if center is not None else 0
        falling = reopened and descent >= 13 and height - attempt["height_at_highest_y"] >= 0.012
        self.fall_frames = self.fall_frames + 1 if falling else 0
        if self.fall_frames >= 2:
            evidence = f"第 {step} 帧确认滑落。瓶子此前随左夹爪抬起，随后抬升指令继续上移、夹爪开度回升，瓶盖却连续 {self.fall_frames} 帧向桌面偏移，累计下移 {descent:.1f} 像素。"
            event = dict(self.held, evidence_steps=[attempt["highest_step"], step - 1, step])
            self.drop = ("转运中断", evidence, event)
            return self.drop
        return "持物转运", "已观察到瓶子随左夹爪抬起，持续核对夹持。", None


class TubeLocator:
    def __init__(self, first_frame):
        region = first_frame[119:145, 187:253].astype(np.float32)
        score = (region[:, :, 2] - region[:, :, 1]) * 0.7 + region.mean(axis=2) * 0.25
        row, column = np.unravel_index(int(score.argmax()), score.shape)
        left, top = int(column) + 187 - 5, int(row) + 119 - 5
        self.template = first_frame[top:top + 11, left:left + 11].copy()
        self.left, self.top = left - 6, top - 6

    def locate(self, image):
        region = image[self.top:self.top + 23, self.left:self.left + 23]
        scores = cv2.matchTemplate(region, self.template, cv2.TM_SQDIFF_NORMED)
        score, _, (offset_x, offset_y), _ = cv2.minMaxLoc(scores)
        return (self.left + offset_x + 5, self.top + offset_y + 5) if score <= 0.012 else None


class GraspCheck:
    def __init__(self, target, tube):
        self.target = target
        self.tube = tube
        self.first_visible = None
        self.last_visible = None
        self.attempt = None
        self.stationary_frames = 0

    def update(self, obs, previous, delta):
        step, center, height = obs["step"], obs["target_center"], obs["eef_z"]
        attempt = self.attempt
        if self.tube and attempt and step - attempt["start"] <= 4 * FPS:
            lift = height - attempt["height"]
            held_closed = attempt["command"] - attempt["min_command"] >= 0.018
            reopened = obs["measured"] - attempt["min_measured"] >= 0.009
            if held_closed and 0.035 <= lift <= 0.10 and reopened and obs["command"] - attempt["min_command"] >= 0.009:
                self.attempt = None
                self.stationary_frames = 0
                evidence = f"收爪后的首段抬升中，夹爪反馈开度回升 {obs['measured'] - attempt['min_measured']:.3f}，试管可能失去夹持。"
                return "抬升确认", evidence, dict(attempt, failure="opened_during_lift")
        if delta > 0.001 and not (
            self.tube and attempt and 0.025 <= height - attempt["height"] <= 0.10
            and attempt["command"] - attempt["min_command"] >= 0.018
        ):
            self.attempt = None
            self.stationary_frames = 0
        elif delta < -0.001 and self.attempt is None:
            reference = self.first_visible if self.tube else self.last_visible
            allowed = height <= 0.135 if self.tube else reference and step - reference[0] <= WINDOW
            if reference and allowed:
                seen_at, anchor = reference
                self.attempt = {
                    "kind": f"收爪前{self.target}位置", "step": seen_at, "center": anchor,
                    "start": step, "command": previous["command"], "height": height,
                    "arm": "右", "min_command": obs["command"], "min_measured": obs["measured"],
                }
        if center is not None:
            self.last_visible = (step, center)
            if self.first_visible is None:
                self.first_visible = self.last_visible
        attempt = self.attempt
        if attempt is None:
            return None, None, None
        if step - attempt["start"] > 4 * FPS:
            self.attempt = None
            self.stationary_frames = 0
            return None, None, None
        attempt["height"] = min(height, attempt["height"])
        attempt["min_command"] = min(obs["command"], attempt["min_command"])
        attempt["min_measured"] = min(obs["measured"], attempt["min_measured"])
        closed = attempt["command"] - obs["command"] >= 0.012 and abs(delta) <= 0.001
        lift = height - attempt["height"]
        if not closed or lift < (0.06 if self.tube else 0.08):
            self.stationary_frames = 0
            return None, None, None
        if center is None:
            self.stationary_frames = 0
            return "抬升确认", f"{self.target}暂未可靠定位，继续观察抓持结果。", None
        shift = float(np.linalg.norm(np.subtract(center, attempt["center"])))
        self.stationary_frames = self.stationary_frames + 1 if shift <= 12 else 0
        if self.stationary_frames < 4:
            return "抬升确认", f"已收爪并发出抬升指令，正在核对{self.target}是否随动。", None
        evidence = f"收爪后末端抬升指令为 +{lift:.3f}，连续 {self.stationary_frames} 帧观察到{self.target}仍在抓取位置附近（当前偏移 {shift:.1f} 像素）。"
        return "抬升确认", evidence, dict(attempt, failure="missed_grasp")


class GripperMonitor:
    def __init__(self, mode, arm, target, task):
        self.arm = arm
        self.target = target
        self.use_partial_close = task == TUBE_TASK
        self.grasp_check = GraspCheck(target, task == TUBE_TASK) if task in (CAN_TASK, TUBE_TASK, DUCK_TASK) and mode == "hybrid" else None
        if task == BOTTLE_TASK and mode == "hybrid":
            self.grasp_check = BottleDropCheck()
        self.window = deque(maxlen=WINDOW if mode != "current" else 0)
        self.events = deque(maxlen=3 if mode == "hybrid" else 0)
        self.alarmed_attempt = None

    def update(self, obs):
        step, command, measured = obs["step"], obs["command"], obs["measured"]
        previous = self.window[-1] if self.window else None
        self.window.append(obs)
        used = []
        stage, state = "接近／观察", "观察中"
        details = []
        delta = 0.0
        if previous:
            delta = command - previous["command"]
            if delta < -0.001:
                stage = "夹爪收拢"
                if not self.events or self.events[-1]["kind"] != "开始收拢":
                    self.events.append({"kind": "开始收拢", "step": step, "arm": self.arm})
            elif delta > 0.001:
                stage = "夹爪张开"
                if not self.events or self.events[-1]["kind"] != "开始张开":
                    self.events.append({"kind": "开始张开", "step": step, "arm": self.arm})
            else:
                stage = "夹爪状态保持"
        start = self.events[-1] if self.events else None
        if stage == "夹爪状态保持" and start and start["kind"] == "开始收拢":
            stage = "收拢后确认"
            used.append(start)

        kind = None
        error = abs(command - measured)
        if error > 0.012:
            details.append(f"{self.arm}夹爪指令与反馈相差 {error:.4f}，作为反馈读数展示。")
        if self.use_partial_close and len(self.window) == WINDOW:
            targets = [item["command"] for item in self.window]
            readings = [item["measured"] for item in self.window]
            settled_midrange = (
                0.030 <= median(readings) <= 0.046
                and max(readings) - min(readings) <= 0.003
                and max(targets) - min(targets) <= 0.003
            )
            recent_close = previous["command"] < self.window[0]["command"] - 0.001
            remembered_close = bool(used) and step - start["step"] <= FPS * 2
            if settled_midrange and (recent_close or remembered_close):
                state = "待视觉确认"
                details.append("近 8 帧夹爪开合反馈稳定在试管任务的中间区间，抓持结果待视觉确认。")
        anchor = None
        if self.grasp_check:
            visual_stage, evidence, anchor = self.grasp_check.update(obs, previous, delta)
            if visual_stage:
                stage = visual_stage
                details.append(evidence)
            if anchor:
                kind = anchor["failure"]
                used.append(anchor)
        if not details:
            details.append("等待可确认抓持结果的观测。")
        diagnostic = None
        if kind:
            state = "失败" if kind == "bottle_drop" else "疑似异常"
            diagnostic = {
                "failure": kind,
                "high": f"暂缓搬运，重新定位{self.target}并回到抓取阶段。",
                "low": f"先确认{self.target}的位置和{self.arm}夹爪是否为空，再重新对准并收爪，小幅抬升复核。",
                "verify": f"在相机中确认{self.target}随夹爪一起抬离桌面，再继续搬运。",
            }
        alert = anchor is not None and anchor["start"] != self.alarmed_attempt
        if alert:
            self.alarmed_attempt = anchor["start"]
        return {
            "step": step, "time": step / FPS, "stage": stage, "status": state,
            "evidence": " ".join(details), "observation": obs, "alert": alert,
            "diagnostic": diagnostic, "window_steps": [row["step"] for row in self.window],
            "events": list(self.events), "retrieved_events": used,
        }


def replay(path, task, run_id, log, reviewer=None):
    _, _, target, arms = TASKS[task]
    monitors = {
        mode: {
            arm: GripperMonitor(
                mode, arm,
                "篮子" if task == "drag_basket_place_cube_ep1" and arm == "右" else target,
                task,
            ) for arm, _ in arms
        } for mode in MODES
    }
    frames = []
    previous_image = None
    tube_locator = None
    last_bottle_cap = None
    if reviewer is not None:
        from local_vlm import EpisodeReview
        review = EpisodeReview(reviewer, task)
    else:
        review = None
    with h5py.File(path) as episode:
        images = episode["observations/images/cam_high"]
        commands = episode["action"]
        positions = episode["observations/qpos"]
        eef_commands = episode["action_eef"] if task in (CAN_TASK, TUBE_TASK, BOTTLE_TASK, DUCK_TASK) else None
        if not len(images) == len(commands) == len(positions):
            raise ValueError(f"{path.name}: image, command and feedback counts differ")
        for step, jpeg in enumerate(images):
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"{path.name}: could not decode frame {step}")
            gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (96, 72))
            motion = None if previous_image is None else float(
                np.mean(cv2.absdiff(gray, previous_image) > 15)
            )
            previous_image = gray
            thumbnail = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)
            center = None
            if task == CAN_TASK:
                center = locate_can(thumbnail)
            elif task == DUCK_TASK:
                center = locate_duck(thumbnail)
            elif task == TUBE_TASK:
                if tube_locator is None:
                    tube_locator = TubeLocator(thumbnail)
                center = tube_locator.locate(thumbnail)
            elif task == BOTTLE_TASK:
                center = locate_bottle_cap(thumbnail, last_bottle_cap)
                if center is not None:
                    last_bottle_cap = center
            height_column = 2 if task == BOTTLE_TASK else 10
            height = float(eef_commands[step, height_column]) if eef_commands is not None else None
            readings = {
                arm: {"command": float(commands[step, column]), "measured": float(positions[step, column])}
                for arm, column in arms
            }
            results = {}
            for mode, mode_monitors in monitors.items():
                by_arm = [
                    (arm, monitor.update({
                        "step": step, **readings[arm], "target_center": center, "eef_z": height,
                    }))
                    for arm, monitor in mode_monitors.items()
                ]
                selected = max(by_arm, key=lambda item: (item[1]["alert"], bool(item[1]["diagnostic"])))[1]
                results[mode] = {
                    **selected,
                    "stage": " / ".join(f"{arm} · {result['stage']}" for arm, result in by_arm),
                    "observation": {"arms": readings, "motion": motion, "target_center": center, "eef_z": height},
                    "events": [event for _, result in by_arm for event in result["events"]],
                    "retrieved_events": [event for _, result in by_arm for event in result["retrieved_events"]],
                    "arm_results": dict(by_arm),
                }
            ok, encoded = cv2.imencode(".jpg", thumbnail, [cv2.IMWRITE_JPEG_QUALITY, 72])
            if not ok:
                raise ValueError(f"{path.name}: could not export frame {step}")
            if review is not None:
                results["hybrid"]["vlm"] = review.update(step, encoded.tobytes(), results["hybrid"])
            row = {"step": step, "time": step / FPS, "results": results}
            log.write(json.dumps({"task": task, "episode": path.stem, "run_id": run_id, **row}, ensure_ascii=False) + "\n")
            row["image"] = "data:image/jpeg;base64," + b64encode(encoded).decode("ascii")
            frames.append(row)
    return frames


def summarize(run):
    frames = run["frames"]
    reviews = [
        response for row in frames
        if (response := row["results"]["hybrid"].get("vlm")) and response["called"]
    ]
    return {
        "frames": len(frames),
        "task": run["task"],
        "official_failure": run["official_failure"],
        "official_failure_type": run["official_failure_type"],
        "vlm_reviews": reviews,
        "alarms": {
            mode: [row["step"] for row in frames if row["results"][mode]["alert"]]
            for mode in MODES
        },
        "diagnostic_frames": {
            mode: sum(
                row["results"][mode]["diagnostic"] is not None
                for row in frames
            )
            for mode in MODES
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--template", type=Path, default=Path(__file__).with_name("replay_template.html"))
    parser.add_argument("--vlm", action="store_true", help="Enable event-triggered local Qwen review")
    parser.add_argument("--vlm-url", default="http://127.0.0.1:18088")
    parser.add_argument("--task", choices=TASKS, help="Limit replay to one task")
    args = parser.parse_args()
    reviewer = None
    if args.vlm:
        from local_vlm import LocalReviewer
        reviewer = LocalReviewer(args.vlm_url)
    folders = {task: args.data / task for task in TASKS}
    if (args.data / "annotations.json").is_file():
        folders[TUBE_TASK] = args.data
    args.output.mkdir(parents=True, exist_ok=True)
    runs = {}
    with (args.output / "steps.jsonl").open("w", encoding="utf-8") as log:
        for task, folder in folders.items():
            if args.task and args.task != task:
                continue
            paths = sorted(folder.glob("episode_*.hdf5"), key=lambda path: int(path.stem.split("_")[-1]))
            if not paths:
                continue
            annotations = {
                Path(record["video"]).stem.removesuffix("_cam_high"): record
                for record in reversed(json.loads((folder / "annotations.json").read_text(encoding="utf-8")))
            }
            for path in paths:
                run_id = path.stem if task == TUBE_TASK else f"{task}/{path.stem}"
                frames = replay(path, task, run_id, log, reviewer)
                record = annotations[path.stem]
                runs[run_id] = {
                    "task": task, "label": path.stem, "frames": frames,
                    "official_failure": record["failure_detection"],
                    "official_failure_type": record.get("failure_type"),
                }
    if not runs:
        parser.error("no episode_*.hdf5 files found")
    scores = {episode: summarize(run) for episode, run in runs.items()}
    (args.output / "summary.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    template = args.template.read_text(encoding="utf-8-sig")
    data = {
        "real": True, "fps": FPS, "modes": MODES, "failures": FAILURES, "vlm": args.vlm,
        "tasks": {
            task: {"name": TASKS[task][0], "instruction": TASKS[task][1]}
            for task in folders if any(run["task"] == task for run in runs.values())
        },
        "runs": runs, "metrics": scores,
    }
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    (args.output / "replay.html").write_text(template.replace("/*__DEMO_DATA__*/", payload), encoding="utf-8")
    print(json.dumps(scores))


if __name__ == "__main__":
    main()

