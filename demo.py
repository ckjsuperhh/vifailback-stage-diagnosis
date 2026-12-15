"""Run the streaming monitor and export a self-contained frame-by-frame replay."""
import argparse
from base64 import b64encode
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from monitor import FAILURES, MODES, Monitor
from scenes import CASES, DT, INSTRUCTION, frames, perceive, png


def replay(case, modes):
    monitors = {mode: Monitor(mode) for mode in modes}
    alerts = {mode: set() for mode in modes}
    rows = []
    for frame in frames(case):
        start = perf_counter()
        obs = perceive(frame)
        vision_ms = (perf_counter() - start) * 1000
        results = {}
        for mode, monitor in monitors.items():
            start = perf_counter()
            result = monitor.update(obs)
            result["compute_ms"] = round(vision_ms + (perf_counter() - start) * 1000, 3)
            diagnostic = result["diagnostic"]
            kind = diagnostic["failure"] if diagnostic else None
            result["alert"] = kind is not None and kind not in alerts[mode]
            if kind:
                alerts[mode].add(kind)
            results[mode] = result
        rows.append({
            "step": frame.step, "time": frame.time, "results": results,
            "image": "data:image/png;base64," + b64encode(png(frame.rgb)).decode("ascii"),
        })
    return rows


def evaluate(runs, mode):
    tp = fp = fn = 0
    delays = []
    alarm_times = {}
    observations = []
    for case, run in runs.items():
        _, target, first_step = CASES[case]
        results = [row["results"][mode] for row in run["frames"]]
        observations.extend(results)
        alarms = [result for result in results if result["alert"]]
        match = next((result for result in alarms
                      if result["diagnostic"]["failure"] == target
                      and result["step"] >= first_step), None)
        tp += int(match is not None)
        fp += len(alarms) - int(match is not None)
        fn += int(target is not None and match is None)
        if match:
            delays.append((match["step"] - first_step) * DT)
        alarm_times[case] = [result["time"] for result in alarms]
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
        "mean_delay_s": mean(delays) if delays else None,
        "mean_compute_ms": round(mean(row["compute_ms"] for row in observations), 3),
        "peak_window": max(len(row["window_steps"]) for row in observations),
        "peak_events": max(len(row["events"]) for row in observations),
        "alarm_times": alarm_times,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["all", *CASES], default="all")
    parser.add_argument("--mode", choices=["all", *MODES], default="all")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "output")
    args = parser.parse_args()
    modes = MODES if args.mode == "all" else (args.mode,)
    cases = CASES if args.case == "all" else (args.case,)
    runs = {case: {"label": CASES[case][0], "frames": replay(case, modes)} for case in cases}
    metrics = {mode: evaluate(runs, mode) for mode in modes}
    args.output.mkdir(parents=True, exist_ok=True)
    template = Path(__file__).with_name("replay_template.html").read_text(encoding="utf-8-sig")
    payload = json.dumps({
        "instruction": INSTRUCTION, "failures": FAILURES, "modes": modes,
        "runs": runs, "metrics": metrics,
    }, ensure_ascii=False).replace("<", r"\u003c")
    (args.output / "replay.html").write_text(template.replace("/*__DEMO_DATA__*/", payload), encoding="utf-8")
    with (args.output / "steps.jsonl").open("w", encoding="utf-8") as log:
        for case, run in runs.items():
            for row in run["frames"]:
                for mode, result in row["results"].items():
                    log.write(json.dumps({"case": case, "mode": mode, **result}, ensure_ascii=False) + "\n")
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    for mode, score in metrics.items():
        print(f"{mode:7} TP={score['tp']} FP={score['fp']} FN={score['fn']} "
              f"F1={score['f1']:.2f} mean_delay_s={score['mean_delay_s']}")
    print(args.output / "replay.html")


if __name__ == "__main__":
    main()

