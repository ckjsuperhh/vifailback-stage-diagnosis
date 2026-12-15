
"""Replay ViFailback's unplug task with a causal attempt-confirmation window."""
import argparse
from collections import Counter, deque
from contextlib import closing
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from eval_balanced import export, metrics
from eval_streaming import make_shot, observations
from socket_window import ConfirmationWindow, SocketVision

TASK = "grab_socket_unplug_charger_ep1"
PROTOCOL = "socket-window-v3"
RELATION = {"SEATED": "可见插接线索", "SEPARATED": "可见分离线索", "UNKNOWN": "插接关系不清楚"}
SUPPORT = {"CONTACT_CUE": "右臂接近插排固定端", "NOT_SEEN": "本帧未见右臂在固定端接触", "UNKNOWN": "右臂状态不清楚"}
STATUS = {"SUCCESS": "确认完成", "FAILURE": "尝试结束后仍未拔出", "UNCERTAIN": "确认窗口内证据不足",
          "CUTOFF": "录像截止，尚未确认"}

RECOVERY = {
    "high": "复查插接点，再重新尝试拔出。",
    "low": "先让右臂固定插排，左臂重新对准充电头后拔取。",
    "verify": "连续观察到充电头与插排分离。",
}



def connection_view_clear(image, box, reference_dark):
    """Reject arm occlusion above the socket strip's charging end."""
    if box is None or reference_dark is None:
        return False
    x, y, width, _ = box
    region = np.s_[max(0, y - 26):min(240, y + 8), max(0, x - 15):min(320, x + round(width * 0.40))]
    dark = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)[region] <= 73
    return dark.size > 0 and np.mean(dark & (reference_dark[region] == 0)) < 0.20


def replay(dataset, episode, fps, seconds, stop_at=None):
    window = ConfirmationWindow(fps, seconds=seconds)
    vision = SocketVision()
    interval = max(1, round(fps * 0.2))
    last = episode["frames"] - 1 if stop_at is None else stop_at
    reviews, trace, samples = [], [], {}
    support_history = deque(maxlen=3)
    engagement = withdrawal = 0
    active = right_moved = False
    right_at_start = None
    right_at_attempt = "UNKNOWN"
    initial_right = None
    last_seated = None
    seen_right_cue = False
    first_left = None
    event_cursor = 0
    alarm_withheld = False
    previous = None
    with closing(observations(dataset, episode)) as source:
        for frame, image, signals in source:
            if frame > last:
                break
            if frame % interval and frame != last:
                continue
            right_pose = (signals["right_z_command"], signals["right_opening"])
            if initial_right is None:
                initial_right = right_pose
            if (abs(right_pose[0] - initial_right[0]) > 0.06
                    or abs(right_pose[1] - initial_right[1]) > 0.035):
                right_moved = True
            evidence = vision.observe(image, right_moved)
            samples[frame] = (image, signals)
            trace.append({
                "frame": frame, "relation": evidence.relation,
                "right": evidence.support, "left": evidence.left,
                "right_motion_seen": right_moved,
            })
            seen_right_cue |= evidence.support == "CONTACT_CUE"

            # Video zones are only cues. A retreat requires two observations
            # of the left arm near the plug followed by two clear withdrawals.
            if evidence.left == "NEAR":
                engagement += 1
                withdrawal = 0
                if engagement == 1:
                    right_at_start = ("CONTACT_CUE" if "CONTACT_CUE" in support_history
                                      else "NOT_SEEN" if support_history and all(v == "NOT_SEEN" for v in support_history)
                                      else "UNKNOWN")
                    first_left = frame if first_left is None else first_left
                if not active and engagement >= 2 and window.status != "SUCCESS":
                    right_at_attempt = right_at_start
                    window.start_attempt(frame, "看到左臂进入拔取区域；" + SUPPORT[right_at_attempt])
                    active = True
            else:
                engagement = 0
                withdrawal = withdrawal + 1 if evidence.left == "AWAY" else 0
                if active and withdrawal == 2:
                    window.end_attempt(frame, "看到左臂退出拔取区域")
                    active = False
            support_history.append(evidence.support)

            relation = evidence.relation
            if relation == "SEPARATED" and window.started is None:
                # A bright region beside the strip before any approach is not
                # a completed unplugging action.
                relation = "UNKNOWN"
            if relation == "SEATED":
                last_seated = frame
            trace[-1]["relation"] = relation
            state = window.observe(frame, relation)
            trace[-1]["window"] = state
            if frame == 0 or event_cursor < len(window.events) or previous != relation:
                events = window.events[event_cursor:]
                event_cursor = len(window.events)
                record = {
                    "kind": "process", "frame": frame, "trigger": "窗口观测",
                    "prediction": "UNCERTAIN", "process_status": "UNKNOWN",
                    "window_start": frame, "shots": [make_shot(frame, image, signals)],
                    "evidence": [
                        {"step": frame, "evidence": RELATION[relation] + "；" + SUPPORT[evidence.support]},
                        *({"step": index, "evidence": message} for index, message in events),
                    ],
                    "seconds": 0.0, "error": None,
                }
                if state != "FAILURE":
                    alarm_withheld = False
                if (state == "FAILURE" and window.decision_origin == "WINDOW" and window.decided_at == frame
                        and connection_view_clear(image, evidence.strip, vision.reference_dark)):
                    before, after = window.proof
                    proof_frames = sorted({window.ended, before, after})
                    record.update(
                        trigger="拔取失败确认", prediction="FAILURE", process_status="FAULT",
                        fault={"type": "FAILED_ACTION", "label": "本次未拔出", "before": before, "after": after},
                        shots=[make_shot(index, *samples[index]) for index in proof_frames],
                        window_start=window.ended, suggestion=RECOVERY,
                    )
                elif state == "FAILURE" and window.decided_at == frame:
                    alarm_withheld = True
                if alarm_withheld:
                    record["alarm_withheld"] = "插接区可能仍被机械臂遮挡，继续观察"
                reviews.append(record)
            previous = relation

    full_episode = stop_at is None
    outcome = window.finish_episode() if full_episode else window.finish_recording()
    prediction = outcome if outcome in {"SUCCESS", "FAILURE"} else "UNCERTAIN"
    last_observed = trace[-1]["relation"]
    shown = sorted({*window.proof, *([window.ended] if window.ended in samples else []), last})
    goal_shots = [make_shot(index, *samples[index]) for index in shown]
    criterion = "尝试结束后持续观察；确认充电头与插排分离，或确认仍插着"
    goal = {
        "kind": "goal", "frame": last, "trigger": ("完整轨迹终点" if window.decision_origin == "TERMINAL"
                                               else "录像截止" if outcome == "CUTOFF" else "确认窗口结果"),
        "prediction": prediction, "criterion": criterion, "goal_answer": STATUS[outcome],
        "shots": goal_shots, "window_start": shown[0], "seconds": 0.0, "error": None,
        "evidence": [
            {"step": frame, "evidence": message}
            for frame, message in window.events[event_cursor:]
        ], "checks": [
            {"label": "充电头与插排", "criterion": criterion, "prediction": prediction, "frames": shown},
        ],
    }
    if prediction == "FAILURE":
        goal["suggestion"] = RECOVERY

    alarm = next((review for review in reviews if review.get("fault")), None)
    featured = alarm or goal

    audit = {
        "status": outcome, "last_relation": last_observed, "last_seated_frame": last_seated, "source": window.source,
        "full_episode": full_episode, "decision_origin": window.decision_origin,
        "start": window.started, "end": window.ended, "deadline": window.deadline,
        "decided_at": window.decided_at, "attempts": window.attempts, "first_left": first_left,
        "right_at_attempt": right_at_attempt, "right_contact_cue_seen": seen_right_cue,
        "right_motion_seen": right_moved, "trace": trace,
    }
    return {
        **episode, "protocol": PROTOCOL, "prediction": prediction, "goal_prediction": prediction,
        "goal_criterion": criterion, "error": None, "seconds": 0.0,
        "first_alarm_frame": alarm["frame"] if alarm else None,
        "first_fault": alarm["fault"] if alarm else None, "socket_window": audit,
        "input_frames": ",".join(str(shot["frame"]) for shot in featured["shots"]), "shots": featured["shots"],
        "reviews": [*reviews, goal],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path, help="Previous split evaluation results.jsonl")
    parser.add_argument("--seconds", type=float, default=0.8)
    args = parser.parse_args()

    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    episodes = [ep for ep in manifest["episodes"] if ep["task"] == TASK]
    if not episodes:
        parser.error("No charger-unplug episodes are available.")
    baseline = {}
    if args.reference:
        with args.reference.open(encoding="utf-8") as handle:
            baseline = {row["episode_index"]: row for row in map(json.loads, handle) if row["task"] == TASK}
        if baseline.keys() != {ep["episode_index"] for ep in episodes}:
            parser.error("Reference and replay have different unplugging episodes.")

    args.output.mkdir(parents=True, exist_ok=True)
    rows, prefixes, reaction_prefixes = [], [], []
    for episode in episodes:
        row = replay(args.data, episode, manifest["fps"], args.seconds)
        audit = row["socket_window"]
        rows.append({**row, "previous_prediction": baseline.get(row["episode_index"], {}).get("prediction")})
        print(row["episode_index"], row["label"], row["prediction"], audit["status"],
              "plug="+audit["last_relation"], "window="+str(audit["end"]), "left="+str(audit["first_left"]),
              "right="+audit["right_at_attempt"], flush=True)
        if row["label"] == "success":
            first_gap = next((sample["frame"] for sample in audit["trace"] if sample["relation"] == "SEPARATED"), None)
            before_separation = [sample["frame"] for sample in audit["trace"]
                                 if sample["left"] == "NEAR" and sample["window"] == "PENDING"
                                 and (first_gap is None or sample["frame"] < first_gap)]
            cut = before_separation[-1] if before_separation else None
            if not cut or (first_gap is not None and cut >= first_gap):
                cut = max(0, first_gap - 1) if first_gap is not None else round((row["frames"] - 1) * 0.55)
            prefix = replay(args.data, episode, manifest["fps"], args.seconds, stop_at=cut)
            prefixes.append({
                "episode_index": row["episode_index"], "scenario": "normal_mid_attempt", "cut_frame": cut,
                "state": prefix["socket_window"]["status"], "prediction": prefix["prediction"],
            })
        elif row["prediction"] == "FAILURE" and audit["decision_origin"] == "WINDOW":
            cut = audit["deadline"] - max(1, round(manifest["fps"] * 0.2))
            prefix = replay(args.data, episode, manifest["fps"], args.seconds, stop_at=cut)
            reaction_prefixes.append({
                "episode_index": row["episode_index"], "scenario": "before_failure_deadline", "cut_frame": cut,
                "state": prefix["socket_window"]["status"], "prediction": prefix["prediction"],
            })
    checkpoint = args.output / "results.jsonl"
    checkpoint.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    fields = ["episode_index", "label", "previous_prediction", "prediction", "status", "last_relation", "first_alarm_frame",
              "right_at_attempt", "right_motion_seen", "attempts", "start", "end", "deadline", "decided_at", "source", "decision_origin"]
    with (args.output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({**row, **row["socket_window"]} for row in rows)
    with (args.output / "prefix-checks.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(prefixes[0]) if prefixes else
                                ["episode_index", "scenario", "cut_frame", "state", "prediction"])
        writer.writeheader()
        writer.writerows(prefixes + reaction_prefixes)
    alarmed = [row for row in rows if row["first_alarm_frame"] is not None]
    early = [row for row in alarmed if row["first_alarm_frame"] < row["frames"] - 1]
    summary = export(args.output, Path(__file__).with_name("balanced_eval_template.html"), manifest, rows, {
        "protocol": PROTOCOL, "stream": True, "split_review": True, "socket_window": True,
        "model": "插接视觉观察 · 尝试确认窗口", "model_calls": 0,
        "goal_counts": dict(Counter(row["goal_prediction"] for row in rows)),
        "process_alarm_counts": dict(Counter(row["label"] for row in alarmed)), "median_review_seconds": None,
        "early_true_alarms": sum(row["label"] == "failure" for row in early),
        "early_false_alarms": sum(row["label"] == "success" for row in early),
        "window_seconds": args.seconds, "prefix_counts": dict(Counter(row["state"] for row in prefixes)),
        "window_counts": dict(Counter(row["socket_window"]["status"] for row in rows)),
        "reaction_prefix_counts": dict(Counter(row["state"] for row in reaction_prefixes)),
        "baseline_label": "原 4B 单帧终点验收",
        "baseline": metrics([baseline[row["episode_index"]] for row in rows]) if baseline else None,
    })
    print(json.dumps({key: summary[key] for key in ("overall", "goal_counts", "window_counts", "prefix_counts", "reaction_prefix_counts")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()

