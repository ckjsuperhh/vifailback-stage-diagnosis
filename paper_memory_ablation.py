"""Run paired planning-memory ablations on the frozen 60-episode split."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from checkpoint_planner import fingerprint, validate


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/vifailback-paper60"
OUTPUT = ROOT / "output"
MODEL = "Qwen3VL-4B-Instruct-Q4_K_M.gguf"
SOURCES = ("vifailback-streaming-qwen3vl-4b-goal-full160", "vifailback-five50",
           "vifailback-placement-stage50-locked", "vifailback-new-tasks-80")
CONDITIONS = {
    "none": ("--no-experience",),
    "curated": ("--no-review-history",),
    "history": (),
    "balanced": ("--balanced-history",),
}

# Shared, task-specific outcomes, frozen before examining the 60 episode predictions.
TERMINALS = {
    "stack_three_color_cubes_ep1": (
        ("green_on_blue", "绿块在蓝块上", "left", "CURRENT", "Is the green cube resting on top of the blue cube?"),
        ("red_on_green", "红块在绿块上", "right", "CURRENT", "Is the red cube resting on top of the green cube?"),
    ),
    "pull_bottom_drawer_put_can_ep1": (
        ("drawer_closed", "抽屉关闭", "left", "CURRENT", "Is the bottom wooden drawer fully closed?"),
        ("can_in_drawer", "罐子在抽屉内", "right", "TIMELINE",
         "In a clear view with the bottom drawer open, is the food tin resting inside the drawer cavity?"),
    ),
    "pour_water_transparent_cup_ep1": (
        ("water_in_receiver", "透明杯中有水", "right", "CURRENT",
         "Is there colored liquid inside the transparent receiving cup?"),
    ),
}


def freeze_terminal_reference(manifest, destination):
    instructions = {e["task"]: e["instruction"] for e in manifest["episodes"]}
    reference = {}
    for task, definitions in TERMINALS.items():
        release = dict(id="reference_release", stage="放置", arm="right", trigger="GRIPPER_OPEN",
                       requires="NONE", delay_ms=400, evidence="RELEASE", fault="FAILED_ACTION",
                       applicability="Did the gripper attempt to release the task object?",
                       question="Did the object reach the intended location?",
                       verification="Did it remain there as the gripper moved away?",
                       recovery=dict(high="检查落位", low="复核落位后再试", verify="物体留在目标区域"))
        rules = [release]
        for ident, stage, arm, evidence, question in definitions:
            rules.append(dict(id=ident, stage=stage, arm=arm, evidence=evidence, question=question,
                              trigger="END", requires="NONE", delay_ms=0, fault="NONE",
                              applicability="", verification="", recovery=dict(high="", low="", verify="")))
        validate({"rules": rules})
        reference[task] = dict(instruction=instructions[task], rules=rules, plan_id=fingerprint(rules))
    encoded = json.dumps(reference, ensure_ascii=False, indent=2) + "\n"
    if destination.exists() and destination.read_text(encoding="utf-8") != encoded:
        raise ValueError("The frozen reference differs from the saved reference.")
    destination.write_text(encoded, encoding="utf-8")


def check_for_overlap(manifest):
    test_ids = {row["episode_index"] for row in manifest["episodes"]}
    if len(test_ids) != 60:
        raise ValueError("Expected 60 unique evaluation episodes.")
    for name in SOURCES:
        with (OUTPUT / name / "results.jsonl").open(encoding="utf-8") as handle:
            overlap = test_ids & {row["episode_index"] for row in map(json.loads, handle)}
        if overlap:
            raise ValueError(f"{name} contains evaluation episodes {sorted(overlap)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", nargs="*", choices=tuple(CONDITIONS))
    parser.add_argument("--endpoint", default="http://127.0.0.1:18090")
    parser.add_argument("--planner-endpoint")
    parser.add_argument("--planner-model", default=MODEL)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    check_for_overlap(manifest)
    reference = ROOT / "paper/paper60_terminal_reference.json"
    reference.parent.mkdir(exist_ok=True)
    freeze_terminal_reference(manifest, reference)

    failed = []
    for condition in args.condition or CONDITIONS:
        name = f"vifailback-paper60-locked-{condition}"
        command = [
            sys.executable, "-X", "utf8", "-B", "eval_streaming_split.py", str(DATA), str(OUTPUT / name),
            "--endpoint", args.endpoint, "--planner-model", args.planner_model, "--process-budget", "6",
            "--terminal-reference", str(reference), "--history-db", str(OUTPUT / (name + ".sqlite3")),
            *CONDITIONS[condition],
        ]
        if args.planner_endpoint:
            command += ["--planner-endpoint", args.planner_endpoint]
        if condition in ("history", "balanced"):
            for source in SOURCES:
                command += ["--history-source", str(OUTPUT / source / "results.jsonl")]
        if args.plan_only:
            command.append("--plan-only")
        print(f"Running {condition}", flush=True)
        result = subprocess.run(command, cwd=ROOT)
        if result.returncode:
            failed.append(condition)
    if failed:
        raise SystemExit("Incomplete conditions: " + ", ".join(failed))


if __name__ == "__main__":
    main()
