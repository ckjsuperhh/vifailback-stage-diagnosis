"""Score balanced ViFailback episodes and export an offline report."""
import argparse
from base64 import b64encode
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re
from statistics import mean, median
from time import perf_counter, sleep
from urllib.request import Request, urlopen

import cv2
import pyarrow.parquet as pq


PROTOCOL = "balanced-episode-5frames-v1"
GRAMMAR = 'root ::= "STATUS: " ("SUCCESS" | "FAILURE" | "UNCERTAIN")'
SYSTEM_PROMPT = (
    "Review a real tabletop robot manipulation episode. The user supplies the task, five chronological "
    "camera frames, and robot feedback. Joint feedback and height commands are context, not proof of task completion. "
    "SUCCESS requires visible evidence that the requested goal was achieved, with the right objects and sequence. "
    "FAILURE requires visible evidence of an unmet goal, wrong action or order, dropped object, or failed manipulation. "
    "If sparse or occluded observations cannot distinguish these outcomes, choose UNCERTAIN. "
    "Use only the supplied observations. Return exactly one STATUS label."
)
STATE_COLUMNS = ["frame_index", "observation.state", "action", "complementary_info.action_eef"]


def collect_observations(dataset, episode):
    frames = sorted({round((episode["frames"] - 1) * fraction / 4) for fraction in range(5)})
    state = pq.read_table(dataset / episode["state"], columns=STATE_COLUMNS)
    if state["frame_index"].to_pylist() != list(range(episode["frames"])):
        raise ValueError("Invalid state frame indexing")
    capture = cv2.VideoCapture(str(dataset / episode["video"]))
    if not capture.isOpened():
        raise OSError("Unable to open camera video")
    shots = []
    try:
        for frame in frames:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = capture.read()
            if not ok:
                raise OSError(f"Unable to decode camera frame {frame}")
            image = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)
            ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if not ok:
                raise OSError(f"Unable to encode camera frame {frame}")
            position = state["observation.state"][frame].as_py()
            action = state["action"][frame].as_py()
            end_effector = state["complementary_info.action_eef"][frame].as_py()
            shots.append({
                "frame": frame, "image": "data:image/jpeg;base64," + b64encode(jpeg).decode("ascii"),
                "left_opening": round(position[6], 4), "right_opening": round(position[13], 4),
                "left_opening_command": round(action[6], 4), "right_opening_command": round(action[13], 4),
                "left_z_command": round(end_effector[2], 4), "right_z_command": round(end_effector[10], 4),
            })
    finally:
        capture.release()
    return shots


def predict(endpoint, instruction, shots, system_prompt=SYSTEM_PROMPT,
            question="Classify the outcome of the episode by the last available frame."):
    return request_review(endpoint, instruction, shots, system_prompt, question, GRAMMAR,
                          r"STATUS:\s*(SUCCESS|FAILURE|UNCERTAIN)", 16)


def request_review(endpoint, instruction, shots, system_prompt, question, grammar, response_pattern, max_tokens):
    content = [{"type": "text", "text": f"Task instruction: {instruction.strip()}"}]
    for shot in shots:
        telemetry = ", ".join(f"{key}={value}" for key, value in shot.items() if key not in ("frame", "image"))
        content.extend([
            {"type": "text", "text": f"Frame {shot['frame']}: {telemetry}"},
            {"type": "image_url", "image_url": {"url": shot["image"]}},
        ])
    content.append({"type": "text", "text": question})
    request = Request(
        endpoint + "/v1/chat/completions",
        data=json.dumps({
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": content}],
            "grammar": grammar, "max_tokens": max_tokens, "temperature": 0, "seed": 42, "stream": False,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = perf_counter()
    for attempt in range(3):
        try:
            with urlopen(request, timeout=90) as response:
                reply = json.load(response)
            raw = reply["choices"][0]["message"]["content"].strip()
            status = re.fullmatch(response_pattern, raw)
            if status:
                return dict(prediction=status[1], raw=raw, error=None,
                            seconds=round(perf_counter() - started, 3), attempts=attempt + 1)
            error = "Unexpected model output"
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raw, error = "", str(exc)
        if attempt < 2:
            sleep(1)
    return dict(prediction="ERROR", raw=raw, error=error, seconds=round(perf_counter() - started, 3), attempts=3)


def metrics(rows):
    counts = Counter((row["label"], row["prediction"]) for row in rows)
    true_positive = counts["failure", "FAILURE"]
    true_negative = counts["success", "SUCCESS"]
    false_positive = counts["success", "FAILURE"]
    false_negative = counts["failure", "SUCCESS"]
    uncertain = sum(row["prediction"] == "UNCERTAIN" for row in rows)
    errors = sum(row["prediction"] == "ERROR" for row in rows)
    decided = true_positive + true_negative + false_positive + false_negative
    positives = sum(row["label"] == "failure" for row in rows)
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else None
    recall = true_positive / positives if positives else None
    f1_denominator = true_positive + false_positive + positives
    times = [row["seconds"] for row in rows if row["prediction"] != "ERROR"]
    return {
        "total": len(rows), "correct": true_positive + true_negative, "decided": decided,
        "tp": true_positive, "tn": true_negative, "fp": false_positive, "fn_decided": false_negative,
        "missed_failures": positives - true_positive,
        "uncertain": uncertain, "errors": errors, "accuracy": (true_positive + true_negative) / len(rows),
        "coverage": decided / len(rows), "answered_accuracy": (true_positive + true_negative) / decided if decided else None,
        "precision": precision, "recall": recall, "f1": 2 * true_positive / f1_denominator if f1_denominator else None,
        "mean_seconds": mean(times) if times else None, "median_seconds": median(times) if times else None,
        "p95_seconds": sorted(times)[math.ceil(0.95 * len(times)) - 1] if times else None,
        "confusion": {label: {pred: counts[label, pred] for pred in ("SUCCESS", "FAILURE", "UNCERTAIN", "ERROR")}
                      for label in ("success", "failure")},
    }


def export(output, template, manifest, rows, extra=None):
    tasks = {row["task"]: row["task_name"] for row in rows}
    summary = {
        "protocol": PROTOCOL, "fps": manifest["fps"], "source": manifest["source"],
        "frames": sum(row["frames"] for row in rows),
        "sampled_images": sum(len(row["shots"]) for row in rows),
        "overall": metrics(rows), "tasks": [
            {"id": task, "name": title, **metrics([row for row in rows if row["task"] == task])}
            for task, title in tasks.items()
        ],
    }
    if extra:
        summary.update(extra)
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    keys = ["task_name", "episode_index", "source_episode", "label", "failure_type", "prediction", "seconds", "input_frames", "error"]
    if summary.get("stream"):
        keys.append("first_alarm_frame")
    with (output / "results.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in keys})
    if not template:
        return summary
    data = json.dumps({"summary": summary, "episodes": rows}, ensure_ascii=False, separators=(",", ":"))
    html = template.read_text(encoding="utf-8").replace("/*__BALANCED_DATA__*/", data.replace("<", r"\u003c"))
    (output / "index.html").write_text(html, encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--endpoint", default="http://127.0.0.1:18088")
    parser.add_argument("--template", type=Path, default=Path(__file__).with_name("balanced_eval_template.html"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    episodes = manifest["episodes"][:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "results.jsonl"
    saved = {}
    if checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["protocol"] == PROTOCOL:
                saved[row["episode_index"]] = row
    with checkpoint.open("a", encoding="utf-8") as log:
        for index, episode in enumerate(episodes, start=1):
            key = episode["episode_index"]
            if args.export_only:
                if key not in saved:
                    raise ValueError(f"Missing evaluation for episode {key}")
                continue
            if saved.get(key, {}).get("prediction") not in (None, "ERROR"):
                continue
            shots = collect_observations(args.data, episode)
            result = predict(args.endpoint.rstrip("/"), episode["instruction"], shots)
            record = {**episode, **result, "shots": shots, "protocol": PROTOCOL,
                      "input_frames": ",".join(str(shot["frame"]) for shot in shots)}
            saved[key] = record
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
            log.flush()
            print(f"{index}/{len(episodes)}  {key:06d}  {record['prediction']}  {record['seconds']:.2f}s", flush=True)
    summary = export(args.output, args.template if args.template.is_file() else None,
                     manifest, [saved[episode["episode_index"]] for episode in episodes])
    print(json.dumps(summary["overall"], ensure_ascii=False))


if __name__ == "__main__":
    main()

