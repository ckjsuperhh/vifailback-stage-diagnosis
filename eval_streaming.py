"""Run causal, event-triggered monitoring on the balanced ViFailback set."""
import argparse
from base64 import b64encode
from collections import deque
from itertools import chain
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.request import urlopen

import cv2
import pyarrow.parquet as pq

from eval_balanced import STATE_COLUMNS, export
from eval_balanced import predict as classify


PROTOCOL = "balanced-stream-v1"
MAX_INTERIM = 3
JAW_DELTA = 0.017
HEIGHT_DELTA = 0.065
MOTION_DELTA = 0.13
SYSTEM_PROMPT = (
    "Monitor a real tabletop robot task from chronological camera frames and robot feedback. "
    "FAILURE means observed evidence of a drop, wrong action, order violation, failed manipulation, "
    "or a visibly unmet goal when the episode has ended. An attempted grasp or an incomplete live "
    "step alone does not establish a failure. SUCCESS requires visible evidence of the achieved goal. "
    "Use UNCERTAIN when the observations cannot establish either outcome. Return exactly one STATUS label."
)
SUGGESTION = {
    "high": "暂停后续子任务，核对失败发生在哪一步，并从最后一次已确认的步骤恢复。",
    "low": "保持当前安全位置，回看报警前后的画面与夹爪反馈，确认目标是否仍被夹持、已放到正确位置或需要重新对准。",
    "verify": "确认物体状态和当前子任务的前置条件后，再继续执行。",
}


def make_shot(step, image, signals):
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise OSError(f"Could not encode frame {step}")
    return {
        "frame": step, "image": "data:image/jpeg;base64," + b64encode(encoded).decode("ascii"),
        **signals,
    }


def observations(dataset, episode, *, horizontal=False):
    table = pq.read_table(dataset / episode["state"], columns=STATE_COLUMNS)
    positions = table["observation.state"].to_pylist()
    actions = table["action"].to_pylist()
    end_effectors = table["complementary_info.action_eef"].to_pylist()
    camera = cv2.VideoCapture(str(dataset / episode["video"]))
    if not camera.isOpened():
        camera.release()
        raise OSError(f"Could not open episode {episode['episode_index']}")
    try:
        for index, step in enumerate(table["frame_index"].to_pylist()):
            ok, image = camera.read()
            if not ok or index != step:
                raise OSError(f"Video/state mismatch at episode {episode['episode_index']}, frame {step}")
            image = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)
            position, action, eef = positions[index], actions[index], end_effectors[index]
            signals = {
                "left_opening": round(position[6], 4), "right_opening": round(position[13], 4),
                "left_opening_command": round(action[6], 4), "right_opening_command": round(action[13], 4),
                "left_z_command": round(eef[2], 4), "right_z_command": round(eef[10], 4),
            }
            if horizontal:
                signals.update(left_x_command=round(eef[0], 4), left_y_command=round(eef[1], 4),
                               right_x_command=round(eef[8], 4), right_y_command=round(eef[9], 4))
            yield step, image, signals
        if len(table) != episode["frames"] or camera.grab():
            raise ValueError(f"Frame count mismatch for episode {episode['episode_index']}")
    finally:
        camera.release()


class Memory:
    def __init__(self, fps):
        self.fps = fps
        self.recent = deque(maxlen=8)
        self.events = deque(maxlen=3)
        self.initial = None
        self.last_event = -fps
        self.last_check = 0

    def observe(self, sample):
        step, image, signals = sample
        grey = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (96, 72))
        previous = self.recent[0][2] if self.recent else signals
        changed = cv2.absdiff(self.recent[0][3], grey) if self.recent else grey * 0
        motion = cv2.countNonZero(cv2.compare(changed, 22, cv2.CMP_GT)) / changed.size
        entry = (step, image, signals, grey)
        if self.initial is None:
            self.initial = entry
        self.recent.append(entry)
        if len(self.recent) < self.recent.maxlen or step - self.last_event < self.fps:
            return None
        changes = {key: signals[key] - previous[key] for key in signals}
        jaw = {key: value for key, value in changes.items() if key.endswith("opening") and abs(value) >= JAW_DELTA}
        height = {key: value for key, value in changes.items() if key.endswith("z_command") and abs(value) >= HEIGHT_DELTA}
        if not (jaw or height or motion >= MOTION_DELTA):
            return None
        facts = [f"{key} delta {value:+.3f}" for key, value in {**jaw, **height}.items()]
        if motion >= MOTION_DELTA:
            facts.append(f"camera pixels changed {motion:.0%}")
        self.events.append((entry, ", ".join(facts)))
        self.last_event = step
        return self.events[-1][1]

    def samples(self):
        entries = chain([self.initial, self.recent[0]], (entry for entry, _ in self.events), [self.recent[-1]])
        by_frame = {entry[0]: entry for entry in entries}
        indices = sorted(by_frame)
        if len(indices) > 5:
            indices = indices[:1] + indices[-4:]
        return [make_shot(*by_frame[step][:3]) for step in indices]

    def context(self, end):
        return (
            "This is a live prefix up to the last supplied frame. " +
            ("The recording has ended. Check for a failure anywhere in the supplied history and whether the goal is achieved."
             if end else
             "The episode may still be in progress. A goal that has not been reached yet is not evidence of failure. "
             "Report FAILURE only for an observed action error or violation. "
             "Use UNCERTAIN when progress is compatible with normal execution but the outcome is unknown.") +
            "\nRecent tracked events from joint feedback and scene changes: " +
            ("; ".join(f"frame {entry[0]}: {facts}" for entry, facts in self.events) or "none")
        )


def review(endpoint, instruction, memory, trigger, end):
    shots = memory.samples()
    step = shots[-1]["frame"]
    result = classify(
        endpoint, instruction + "\n" + memory.context(end), shots, system_prompt=SYSTEM_PROMPT,
        question="Based on the observations available now, report STATUS: SUCCESS, FAILURE, or UNCERTAIN.",
    )
    facts = [{"step": entry[0], "evidence": evidence} for entry, evidence in memory.events]
    review = {
        **result, "frame": step, "trigger": trigger, "shots": shots,
        "evidence": facts, "window_start": memory.recent[0][0],
    }
    if result["prediction"] == "FAILURE":
        review["suggestion"] = SUGGESTION
    memory.last_check = step
    return review


def collect_reviews(endpoint, dataset, episode, fps, reviewer=review, monitor=None):
    memory = Memory(fps)
    reviews = []
    for sample in observations(dataset, episode):
        step = sample[0]
        if monitor is not None:
            monitor.observe(sample)
        event = memory.observe(sample)
        since_check = step - memory.last_check
        if len(reviews) < MAX_INTERIM and since_check >= int(2.2 * fps):
            if event or since_check >= 3 * fps:
                reviews.append(reviewer(endpoint, episode["instruction"], memory,
                                        "动作事件" if event else "定时复核", False))
    if memory.initial is None:
        raise ValueError(f"Empty episode {episode['episode_index']}")
    return memory, reviews


def evaluate_episode(endpoint, dataset, episode, fps):
    memory, reviews = collect_reviews(endpoint, dataset, episode, fps)
    reviews.append(review(endpoint, episode["instruction"], memory, "轨迹结束", True))
    first_alarm = next((item for item in reviews if item["prediction"] == "FAILURE"), None)
    final = reviews[-1]
    prediction = first_alarm["prediction"] if first_alarm else final["prediction"]
    errors = [item["error"] for item in reviews if item["error"]]
    if first_alarm is None and errors:
        prediction = "ERROR"
    featured = first_alarm or final
    return {
        **episode, "protocol": PROTOCOL, "prediction": prediction,
        "error": errors[0] if prediction == "ERROR" else None,
        "seconds": round(sum(item["seconds"] for item in reviews), 3),
        "input_frames": ",".join(str(shot["frame"]) for shot in featured["shots"]),
        "first_alarm_frame": first_alarm["frame"] if first_alarm else None,
        "shots": featured["shots"], "reviews": reviews,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:18088")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    fps = manifest["fps"]
    episodes = manifest["episodes"][:args.limit]
    if not episodes:
        raise ValueError("No episodes selected")
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "results.jsonl"
    saved = {}
    if checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["protocol"] == PROTOCOL:
                saved[row["episode_index"]] = row
    if not args.export_only:
        with urlopen(args.endpoint.rstrip("/") + "/health", timeout=10) as response:
            if json.load(response).get("status") != "ok":
                raise RuntimeError("Local Qwen service is not ready")
        run_start = perf_counter()
        with checkpoint.open("a", encoding="utf-8") as log:
            for count, episode in enumerate(episodes, 1):
                key = episode["episode_index"]
                if saved.get(key, {}).get("prediction") not in (None, "ERROR"):
                    continue
                result = evaluate_episode(args.endpoint.rstrip("/"), args.data, episode, fps)
                saved[key] = result
                log.write(json.dumps(result, ensure_ascii=False) + "\n")
                log.flush()
                if count <= 2 or count % 10 == 0 or result["error"]:
                    print(f"{count}/{len(episodes)} {result['prediction']} "
                          f"calls={len(result['reviews'])} elapsed={perf_counter()-run_start:.1f}s", flush=True)
    rows = [saved[episode["episode_index"]] for episode in episodes]
    assert len({row["episode_index"] for row in rows}) == len(episodes)
    for row in rows:
        for item in row["reviews"]:
            assert max(shot["frame"] for shot in item["shots"]) == item["frame"]
        assert row["reviews"][-1]["frame"] == row["frames"] - 1
    calls = [item for row in rows for item in row["reviews"]]
    failures = [item for item in calls if item["prediction"] == "ERROR"]
    early_alarms = [
        row for row in rows
        if row["first_alarm_frame"] is not None and row["first_alarm_frame"] < row["frames"] - 1
    ]
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    extra = {
        "protocol": PROTOCOL, "stream": True, "model_calls": len(calls),
        "sampled_images": sum(len(item["shots"]) for item in calls),
        "review_errors": len(failures),
        "early_true_alarms": sum(row["label"] == "failure" for row in early_alarms),
        "early_false_alarms": sum(row["label"] == "success" for row in early_alarms),
        "median_review_seconds": median(item["seconds"] for item in calls),
        "baseline": baseline["overall"] if len(rows) == baseline["overall"]["total"] else None,
    }
    summary = export(args.output, Path(__file__).with_name("balanced_eval_template.html"), manifest, rows, extra)
    print(json.dumps(summary["overall"], ensure_ascii=False))


if __name__ == "__main__":
    main()

