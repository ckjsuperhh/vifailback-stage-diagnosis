
"""Evaluate process alarms and the final physical goal as separate decisions."""

import argparse
from collections import Counter
import csv
from functools import partial
import json
from pathlib import Path
import re
from statistics import median

from checkpoint_history import History, relevant_lessons, snapshot
from checkpoint_planner import (SOCKET_TRIGGERS, TRIGGERS, Planner, calibrate_support_lift,
                                fingerprint, load_experience, lock_terminal, validate)
from checkpoint_runner import run_checkpoints
from eval_balanced import export, metrics, request_review
from eval_streaming import SUGGESTION, collect_reviews, observations
from goal_checks import CHECKS, check_goal, combine_checks
from eval_socket_window import TASK as SOCKET_TASK, replay as replay_socket
from grasp_review import POUR_TASK, TRIGGER as GRASP_TRIGGER, PourGraspReview

PROTOCOL = "balanced-stream-split-v7"
DYNAMIC_PROTOCOL = "dynamic-checkpoints-v3"
PROCESS_GRAMMAR = (
    r'root ::= "CLEAR" | "UNKNOWN" | "FAULT " kind " " frame " " frame' "\n"
    r'kind ::= "DROP" | "MISSED_GRASP" | "WRONG_OBJECT" | "WRONG_ORDER" | "FAILED_ACTION"' "\n"
    r'frame ::= [0-9]+'
)
PROCESS_RESPONSE = r"(CLEAR|UNKNOWN|FAULT (?:DROP|MISSED_GRASP|WRONG_OBJECT|WRONG_ORDER|FAILED_ACTION) [0-9]+ [0-9]+)"
PROCESS_PROMPT = (
    "Look for one observable manipulation error in these chronological views of a tabletop robot. "
    "The goal can still be in progress. CLEAR means no specific error is visible in the sampled views; "
    "UNKNOWN means a possible error cannot be resolved from the views. "
    "For a FAULT, give a category and two distinct supplied frame numbers, in chronological order: "
    "the preceding physical state and the later conflicting state. DROP requires visible loss of a "
    "previously held object before the intended release. MISSED_GRASP requires a completed grasp attempt "
    "followed by the gripper withdrawing empty while the target remains behind. WRONG_OBJECT requires "
    "clear manipulation of a different object than the task calls for. WRONG_ORDER requires two "
    "observable actions in a visibly reversed required order. FAILED_ACTION requires an attempt and its "
    "visibly unsuccessful result. A gripper closing, a stationary object before a pull, an unfinished "
    "step, and joint feedback alone do not establish a FAULT. Return CLEAR, UNKNOWN, or "
    "FAULT <category> <before frame> <after frame>."
)
FINAL_CRITERIA = {
    "pick_coke_bottle_place_plate_ep1": (
        "The red-label Coca-Cola bottle containing dark liquid is upright on the blue plate. "
        "Check the red-label bottle itself; a clear water bottle is a different object."
    ),
    "pour_water_transparent_cup_ep1": (
        "Colored liquid is visible inside the transparent receiving cup. Liquid remaining in the pink source cup "
        "does not count; if the transparent cup is visibly empty the goal is unmet."
    ),
    "stack_three_color_cubes_ep1": (
        "There is one three-cube tower on the table with blue at the bottom, green in the middle and red on top."
    ),
}
GOAL_PROMPT = (
    "Answer a concrete question about visible objects in the supplied images. "
    "The last image is the final state. Say YES when the stated relation is visible, NO when "
    "a visible object or relation contradicts it, or UNKNOWN when the relevant objects are hidden. "
    "If the question explicitly refers to an earlier event, use earlier images to check it."
)
GOAL_GRAMMAR = 'root ::= "YES" | "NO" | "UNKNOWN"'
GOAL_RESULT = {"YES": "SUCCESS", "NO": "FAILURE", "UNKNOWN": "UNCERTAIN", "ERROR": "ERROR"}
PLATE_RESULT = {"DARK": "SUCCESS", "CLEAR": "FAILURE", "EMPTY": "FAILURE",
                "UNKNOWN": "UNCERTAIN", "ERROR": "ERROR"}
PLATE_QUESTION = (
    "Which object is sitting upright in the blue plate? Answer DARK for the black drink bottle "
    "with a red cap or label, CLEAR for the transparent water bottle, EMPTY for an empty plate "
    "or any other visible non-target state, UNKNOWN if obscured."
)
FAULT_QUESTIONS = {
    "DROP": "Was the target visibly between the jaws in the first image, then clearly separated from the jaws "
            "and outside its intended destination in the second image? If it still touches or sits between the jaws "
            "in the second image, answer NO.",
    "MISSED_GRASP": "Does the later image show the jaws already withdrawn empty, with the target visibly left behind "
                     "after an actual grasp attempt in the earlier image?",
    "WRONG_OBJECT": "Do the two images show the gripper grasping or moving a different identifiable object "
                    "instead of the one specified in the task?",
    "WRONG_ORDER": "Do the two images visibly establish that the required operations occurred in reversed order?",
    "FAILED_ACTION": "Do the two images visibly establish an attempted action and its completed unsuccessful result?",
}
PROCESS_FOCUS = {
    "drag_basket_place_cube_ep1": (
        "Check which gripper dragged the basket and whether the left gripper placed the blue cube only after the drag."
    ),
    "pick_coke_bottle_place_plate_ep1": (
        "Distinguish the red-label Coca-Cola bottle with dark liquid from the clear water bottle. "
        "Moving the clear water bottle instead of the red-label bottle is WRONG_OBJECT."
    ),
}


def review_process(endpoint, instruction, memory, trigger, _end, focus=""):
    shots = memory.samples()
    frame = shots[-1]["frame"]
    facts = [{"step": entry[0], "evidence": text} for entry, text in memory.events]
    result = request_review(
        endpoint, instruction, shots, PROCESS_PROMPT + (" " + focus if focus else ""),
        "Is there a specific observable process fault? Return the fault and its two evidence frames, or CLEAR / UNKNOWN.",
        PROCESS_GRAMMAR, PROCESS_RESPONSE, 36,
    )
    status = result["prediction"]
    record = {
        **result, "prediction": "UNCERTAIN", "kind": "process", "frame": frame, "trigger": trigger,
        "process_status": status, "shots": shots, "evidence": facts, "window_start": shots[0]["frame"],
    }
    if status == "ERROR":
        record["prediction"] = "ERROR"
    elif status.startswith("FAULT "):
        _, fault, before, after = status.split()
        before, after = int(before), int(after)
        shown = {shot["frame"] for shot in shots}
        if before < after and {before, after} <= shown:
            record.update(prediction="FAILURE", process_status="FAULT",
                          fault={"type": fault, "before": before, "after": after}, suggestion=SUGGESTION)
            record = verify_fault(endpoint, instruction, record)
        else:
            record.update(process_status="UNKNOWN", rejected_evidence=True)
    memory.last_check = frame
    return record


def verify_fault(endpoint, instruction, review):
    fault = review["fault"]
    frames = {fault["before"], fault["after"]}
    shots = [{"frame": shot["frame"], "image": shot["image"]} for shot in review["shots"] if shot["frame"] in frames]
    check = request_review(
        endpoint, instruction, shots,
        "Check the physical facts in these two images. Answer YES only if both required states are clearly visible. "
        "Answer NO if an image contradicts the claim and UNKNOWN if the evidence is hidden or ambiguous.",
        FAULT_QUESTIONS[fault["type"]] + " Answer YES, NO, or UNKNOWN.",
        GOAL_GRAMMAR, r"(YES|NO|UNKNOWN)", 12,
    )
    record = {**review, "verification": check,
              "seconds": round(review["seconds"] + check["seconds"], 3)}
    if check["prediction"] != "YES":
        record["candidate_fault"] = record.pop("fault")
        record.pop("suggestion", None)
        record.update(prediction="UNCERTAIN", process_status="UNKNOWN")
        if check["prediction"] == "ERROR":
            record.update(prediction="ERROR", process_status="ERROR", error=check["error"])
    return record


def review_goal(endpoint, dataset, episode, process_reviews):
    if episode["task"] in CHECKS:
        final = process_reviews[-1]["shots"][-1]
        checks, shots = check_goal(endpoint, dataset / episode["video"], final["frame"], episode["task"])
        prediction = combine_checks(checks)
        criterion = " / ".join(check["label"] for check in checks)
        failed = [check["label"] for check in checks if check["prediction"] == "FAILURE"]
        record = {
            "prediction": prediction, "goal_answer": prediction, "checks": checks,
            "raw": " | ".join(f'{check["label"]}: {check["raw"]}' for check in checks),
            "error": next((check["error"] for check in checks if check["error"]), None) if prediction == "ERROR" else None,
            "seconds": round(sum(check["seconds"] for check in checks), 3),
            "attempts": sum(check["attempts"] for check in checks),
            "kind": "goal", "criterion": criterion, "frame": final["frame"], "trigger": "终点验收",
            "shots": shots, "evidence": [], "window_start": shots[0]["frame"],
        }
        if failed:
            record["suggestion"] = {
                "high": "重新执行未完成的终点步骤。",
                "low": "用视角清晰的画面确认目标物与容器或夹爪的位置。",
                "verify": "、".join(failed),
            }
        return record
    criterion = FINAL_CRITERIA.get(episode["task"], episode["instruction"])
    final = process_reviews[-1]["shots"][-1]
    shots = [final]
    visual_shots = [{"frame": shot["frame"], "image": shot["image"]} for shot in shots]
    if episode["task"] == "pick_coke_bottle_place_plate_ep1":
        result = request_review(
            endpoint, "Identify the visible object on the blue plate.", visual_shots,
            "Answer using the visible contents of the blue plate.", PLATE_QUESTION,
            'root ::= "DARK" | "CLEAR" | "EMPTY" | "UNKNOWN"', r"(DARK|CLEAR|EMPTY|UNKNOWN)", 12,
        )
        prediction = PLATE_RESULT[result["prediction"]]
    else:
        result = request_review(
            endpoint, criterion, visual_shots, GOAL_PROMPT,
            "Does the image evidence show this specific physical condition? Answer YES, NO, or UNKNOWN.",
            GOAL_GRAMMAR, r"(YES|NO|UNKNOWN)", 12,
        )
        prediction = GOAL_RESULT[result["prediction"]]
    record = {
        **result, "prediction": prediction, "goal_answer": result["prediction"],
        "kind": "goal", "criterion": criterion, "frame": final["frame"], "trigger": "终点验收",
        "shots": shots, "evidence": [], "window_start": shots[0]["frame"],
    }
    if prediction == "FAILURE":
        record["suggestion"] = {
            "high": "复核未达标的终点条件，重新执行相应的放置或操作步骤。",
            "low": "先核对目标物身份，再检查它的位置和朝向。",
            "verify": criterion,
        }
    return record


def evaluate_episode(endpoint, dataset, episode, fps):
    if episode["task"] == SOCKET_TASK:
        return {**replay_socket(dataset, episode, fps, seconds=0.8), "protocol": PROTOCOL}
    focus = PROCESS_FOCUS.get(episode["task"], "")
    reviewer = partial(review_process, focus=focus)
    monitor = PourGraspReview(fps) if episode["task"] == POUR_TASK else None
    memory, reviews = collect_reviews(endpoint, dataset, episode, fps, reviewer, monitor=monitor)
    reviews.append(reviewer(endpoint, episode["instruction"], memory, "终点回看动作", True))
    if monitor is not None:
        reviews = sorted(reviews + monitor.reviews, key=lambda item: item["frame"])
    reviews.append(review_goal(endpoint, dataset, episode, reviews))
    return summarize_episode(episode, reviews)


def refresh_grasp_reviews(dataset, episode, fps, reviews):
    monitor = PourGraspReview(fps)
    for sample in observations(dataset, episode):
        monitor.observe(sample)
    original = [review for review in reviews if review["trigger"] != GRASP_TRIGGER]
    return sorted(original + monitor.reviews, key=lambda item: item["frame"])


def summarize_episode(episode, reviews):
    final = reviews[-1]
    process = reviews[:-1]
    first_alarm = next((review for review in process if review["process_status"] == "FAULT"), None)
    process_counts = Counter(review["process_status"] for review in process)
    errors = [review["error"] for review in reviews if review["error"]]
    prediction = final["prediction"]
    if first_alarm:
        prediction = "FAILURE"
    elif prediction == "SUCCESS" and errors:
        prediction = "ERROR"
    featured = first_alarm or final
    return {
        **episode, "protocol": PROTOCOL, "prediction": prediction,
        "error": errors[0] if prediction == "ERROR" and errors else None,
        "goal_prediction": final["prediction"], "goal_criterion": final["criterion"],
        "process_counts": dict(process_counts), "first_fault": first_alarm["fault"] if first_alarm else None,
        "seconds": round(sum(review["seconds"] for review in reviews), 3),
        "input_frames": ",".join(str(shot["frame"]) for shot in featured["shots"]),
        "first_alarm_frame": first_alarm["frame"] if first_alarm else None,
        "shots": featured["shots"], "reviews": reviews,
    }


def load_rows(path):
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as handle:
        return {row["episode_index"]: row for row in map(json.loads, handle)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--endpoint", default="http://127.0.0.1:18090")
    parser.add_argument("--reference", type=Path, help="Previous results.jsonl. Selects the same episodes and adds a comparison.")
    parser.add_argument("--episode", type=int, action="append", help="Only run these episode numbers.")
    parser.add_argument("--reuse-process", action="store_true", help="Re-evaluate the goal from --reference; socket episodes always replay their confirmation window.")
    parser.add_argument("--rules", choices=("dynamic", "fixed"), default="dynamic",
                        help="Generate task rules (default), or run the original fixed-rule baseline.")
    parser.add_argument("--planner-endpoint", help="OpenAI-compatible base URL. Defaults to the local visual endpoint.")
    parser.add_argument("--planner-api", choices=("chat", "responses"), default="chat",
                        help="Planner backend protocol (the visual endpoint keeps its own protocol).")
    parser.add_argument("--planner-model", default="local", help="Planner model ID or local server alias.")
    parser.add_argument("--planner-key-env", help="Name of the environment variable containing the planner API key.")
    parser.add_argument("--experience", type=Path, default=Path(__file__).with_name("checkpoint_experience.json"))
    parser.add_argument("--no-experience", action="store_true", help="Generate rules without historical lessons.")
    parser.add_argument("--history-db", type=Path, help="Local history DB; defaults to checkpoint_history.sqlite3 beside the run folder.")
    parser.add_argument("--history-source", type=Path, action="append", default=[],
                        help="Import an earlier development results.jsonl as experience. Repeat for multiple runs.")
    parser.add_argument("--learn-from-run", action="store_true",
                        help="Make this development run eligible to inform future plans. Leave off for evaluation.")
    parser.add_argument("--cross-task-history", action="store_true",
                        help="Retrieve related experience only from other task families.")
    parser.add_argument("--balanced-history", action="store_true",
                        help="Deduplicate history by episode and rank lessons by family-normalized support.")
    parser.add_argument("--no-review-history", action="store_true",
                        help="Disable lessons retrieved from past reviews while retaining the curated lessons.")
    parser.add_argument("--stage-goal", help="Carry a generated release checkpoint into goal acceptance (single task).")
    parser.add_argument("--terminal-reference", type=Path,
                        help="Use END rules from a prior rule_plans.json while generating new process rules.")
    parser.add_argument("--frozen-plan", type=Path,
                        help="Replay archived rule_plans.json without calling a planner.")
    parser.add_argument("--no-planner-priors", action="store_true", help="Disable the additional planning rubric.")
    parser.add_argument("--process-budget", type=int, default=6, help="Maximum dynamic process calls per episode, including confirmation.")
    parser.add_argument("--plan-only", action="store_true", help="Generate or load rules without decoding video or running visual reviews.")
    args = parser.parse_args()
    dynamic = args.rules == "dynamic"
    protocol = DYNAMIC_PROTOCOL if dynamic else PROTOCOL
    if args.reuse_process and (not args.reference or dynamic):
        parser.error("--reuse-process requires --reference and --rules fixed.")
    if args.stage_goal and not dynamic:
        parser.error("--stage-goal requires dynamic rules.")
    if args.terminal_reference and not dynamic:
        parser.error("--terminal-reference requires dynamic rules.")
    if args.frozen_plan and (not dynamic or args.plan_only):
        parser.error("--frozen-plan requires a dynamic replay.")
    if args.plan_only and not dynamic:
        parser.error("--plan-only requires dynamic rules.")
    if args.process_budget < 3:
        parser.error("--process-budget must be at least three to allow visual confirmation.")

    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    reference = load_rows(args.reference) if args.reference else {}
    if args.reference and not reference:
        parser.error("The reference has no results.")
    eligible = {row["episode_index"]: row for row in manifest["episodes"]}
    ids = list(dict.fromkeys(args.episode or list(reference or eligible)))
    if not set(ids) <= eligible.keys() or (reference and not set(ids) <= reference.keys()):
        parser.error("Requested episodes are missing from the manifest or reference.")

    if args.stage_goal and len({eligible[index]["task"] for index in ids}) != 1:
        parser.error("--stage-goal requires selecting one task.")
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "results.jsonl"
    saved = load_rows(checkpoint)
    if any(row["protocol"] != protocol for row in saved.values()):
        parser.error("Use an output folder dedicated to the selected protocol.")

    plans = {}
    history = None
    if dynamic:
        try:
            experience = [] if args.no_experience else load_experience(args.experience)
            history = History(args.history_db or args.output.parent / "checkpoint_history.sqlite3")
            for source in args.history_source:
                if source.resolve() == checkpoint.resolve():
                    raise ValueError("Use --learn-from-run for this output, or import an earlier development result.")
                print(f"Imported {history.import_development(source)} development episodes from {source.name}", flush=True)
            if args.terminal_reference and args.terminal_reference.resolve() == (args.output / "rule_plans.json").resolve():
                raise ValueError("Use a separate run as the terminal reference.")
            terminal_reference = (json.loads(args.terminal_reference.read_text(encoding="utf-8"))
                                  if args.terminal_reference else None)
            frozen = (json.loads(args.frozen_plan.read_text(encoding="utf-8"))
                      if args.frozen_plan else None)
            lessons = {}
            if frozen is None and not args.no_experience and not args.no_review_history:
                tasks = {eligible[index]["task"]: eligible[index]["instruction"] for index in ids}
                past = [item for item in history.development_rows() if item[1]["episode"] not in ids]
                scope = "cross-task" if args.cross_task_history else "related"
                lessons = snapshot(
                    args.output / "planning_history.json", tasks,
                    lambda task, instruction: relevant_lessons(task, instruction, past, cross_task=args.cross_task_history,
                                                               balanced=args.balanced_history),
                    scope + "-balanced" if args.balanced_history else scope,
                )
            if frozen is None:
                planner = Planner(args.output / "rule_plans.json", args.planner_endpoint or args.endpoint,
                                  args.planner_model, args.planner_key_env, experience, api=args.planner_api,
                                  audit=history, historical_lessons=lessons, use_priors=not args.no_planner_priors)
            for index in ids:
                episode = eligible[index]
                task, instruction = episode["task"], episode["instruction"]
                if task not in plans:
                    print(f"Planning: {task}", flush=True)
                    if terminal_reference is not None and task not in terminal_reference:
                        raise ValueError(f"Terminal reference has no rules for task {task}.")
                    if frozen is None:
                        plan = planner.plan(task, instruction)
                    else:
                        plan = frozen.get(task)
                        if not plan or plan.get("instruction") != instruction:
                            raise ValueError(f"Frozen plan missing or incompatible for task {task}.")
                        triggers = {name: value for name, value in TRIGGERS.items()
                                    if task == SOCKET_TASK or name not in SOCKET_TRIGGERS}
                        rules = validate({"rules": plan["rules"]}, triggers)
                        if plan["plan_id"] != fingerprint([plan["cache_key"], rules]):
                            raise ValueError(f"Frozen plan fingerprint mismatch for task {task}.")
                    generated = calibrate_support_lift(plan)
                    plans[task] = (lock_terminal(generated, terminal_reference[task], task)
                                   if terminal_reference is not None else generated)
                    if args.stage_goal:
                        plan = plans[task]
                        rule = next((r for r in plan["rules"] if r["id"] == args.stage_goal), None)
                        if not rule or (rule["trigger"], rule["evidence"]) != ("GRIPPER_OPEN", "RELEASE"):
                            raise ValueError("Stage goal must refer to a generated GRIPPER_OPEN/RELEASE check.")
                        plans[task] = {**plan, "stage_goal": args.stage_goal,
                                       "plan_id": fingerprint(["stage-goal-v1", plan["plan_id"], args.stage_goal])}
                elif plans[task]["instruction"] != instruction:
                    raise ValueError(f"Task {task} has multiple different instructions.")
                if index in saved and (saved[index].get("plan_id") != plans[task]["plan_id"]
                                       or saved[index].get("process_budget") != args.process_budget):
                    raise ValueError(f"Plan or process budget changed for episode {index}. Use a new output folder.")
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            parser.error(str(exc))
        if args.plan_only:
            print(f"{len(plans)} plans saved to {args.output / 'rule_plans.json'}")
            return

    with checkpoint.open("a", encoding="utf-8") as handle:
        for number, index in enumerate(ids, start=1):
            row = saved.get(index)
            if not row or any(review["prediction"] == "ERROR" for review in row["reviews"]):
                endpoint = args.endpoint.rstrip("/")
                episode = eligible[index]
                if dynamic:
                    plan = plans[episode["task"]]
                    try:
                        reviews, trace = run_checkpoints(endpoint, args.data, episode, manifest["fps"], plan, args.process_budget)
                    except (OSError, ValueError, RuntimeError) as exc:
                        history.generation(episode["task"], 0, "evaluation_error",
                                           {"episode": index, "plan_id": plan["plan_id"], "error_type": type(exc).__name__})
                        raise
                    row = {**summarize_episode(episode, reviews), "protocol": protocol,
                           "prediction": reviews[-1]["prediction"], "error": reviews[-1]["error"],
                           "plan_id": plan["plan_id"], "process_budget": args.process_budget,
                           **({"generated_plan_id": plan["generated_plan_id"],
                               "terminal_reference_plan_id": plan["terminal_reference_plan_id"]}
                              if "terminal_reference_plan_id" in plan else {}),
                           "checkpoint_trace": trace}
                elif args.reuse_process and episode["task"] != SOCKET_TASK:
                    old = reference[index]
                    reviews = old["reviews"][:-1]
                    if (not reviews or any(review.get("kind") != "process" for review in reviews)
                            or old["reviews"][-1].get("kind") != "goal" or old["video"] != episode["video"]
                            or reviews[-1]["frame"] != episode["frames"] - 1):
                        parser.error(f"Reference has incompatible process reviews for episode {index}.")
                    final = review_goal(endpoint, args.data, episode, reviews)
                    if episode["task"] == POUR_TASK:
                        reviews = refresh_grasp_reviews(args.data, episode, manifest["fps"], reviews)
                    row = summarize_episode(episode, reviews + [final])
                else:
                    row = evaluate_episode(endpoint, args.data, episode, manifest["fps"])
                saved[index] = row
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
            if history is not None:
                history.evaluation(row, development=args.learn_from_run)
            print(f'{number}/{len(ids)} ep{index} {row["label"]}: goal={row["goal_prediction"]} '
                  f'alarm={row["first_alarm_frame"]} fault={row["first_fault"]} result={row["prediction"]}', flush=True)

    rows = [
        {**saved[index], "previous_prediction": reference.get(index, {}).get("prediction")}
        for index in ids
    ]
    socket_rows = [row for row in rows if row.get("socket_window")]
    calls = [review for row in rows if not row.get("socket_window") for review in row["reviews"]]
    verifications = [review["verification"] for review in calls if "verification" in review]
    applicability_calls = [review for review in calls if "applicability" in review]
    goal_calls = [check for review in calls if review["kind"] == "goal" for check in review.get("checks", [review])]
    process_calls = [review for review in calls if review["kind"] == "process" and review["trigger"] != GRASP_TRIGGER]
    grasp_alarms = sum(review["trigger"] == GRASP_TRIGGER for review in calls)
    online = [row for row in rows if row["first_alarm_frame"] is not None and row["first_alarm_frame"] < row["frames"] - 1]
    fields = ["episode_index", "task_name", "label", "previous_prediction", "prediction",
              "goal_prediction", "first_alarm_frame", "first_fault", "process_counts"]
    if dynamic:
        fields.extend(("plan_id", "checkpoint_trace"))
    with (args.output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "first_fault": json.dumps(row["first_fault"]), "process_counts": json.dumps(row.get("process_counts", {})),
                                 "checkpoint_trace": json.dumps(row.get("checkpoint_trace"))})
    summary = export(args.output, Path(__file__).with_name("balanced_eval_template.html"), manifest, rows, {
        "protocol": protocol, "stream": True, "split_review": True,
        "video_directory": args.data.resolve().name,
        **({"rule_generation": {"enabled": True, "process_budget": args.process_budget,
                                "experience": not args.no_experience, "planner_api": args.planner_api,
                                "review_history": not (args.no_experience or args.no_review_history),
                                "balanced_history": args.balanced_history,
                                "planner_priors": not args.no_planner_priors,
                                "frozen_plan": args.frozen_plan is not None,
                                "locked_terminal": args.terminal_reference is not None,
                                "tasks": {task: {key: plan[key] for key in ("model", "experience_ids", "rules", "history_ids",
                                                                      "prior_version", "plan_id", "generated_plan_id",
                                                                      "terminal_reference_plan_id", "support_lift_wording", "stage_goal") if key in plan}
                                          for task, plan in plans.items()}}} if dynamic else {}),
        "model": "Qwen3-VL-4B", "model_calls": len(process_calls) + sum(check.get("model_calls", 1) for check in goal_calls) + len(verifications) + len(applicability_calls),
        "goal_model_calls": sum(check.get("model_calls", 1) for check in goal_calls), "reused_process": args.reuse_process and len(socket_rows) < len(rows),
        "socket_replay_count": len(socket_rows), "grasp_alarms": grasp_alarms,
        "fault_verification_counts": dict(Counter(item["prediction"] for item in verifications)),
        "goal_counts": dict(Counter(row["goal_prediction"] for row in rows)),
        "early_true_alarms": sum(row["label"] == "failure" for row in online),
        "early_false_alarms": sum(row["label"] == "success" for row in online),
        "process_alarm_counts": dict(Counter(row["label"] for row in rows if row["first_fault"])),
        "process_review_counts": dict(Counter(review["process_status"] for review in calls if review["kind"] == "process")),
        "sampled_images": sum(len(review["shots"]) for review in process_calls)
                          + sum(len(review["shots"]) for review in applicability_calls)
                          + sum(len(review["shots"]) if dynamic else 2 for review in process_calls if "verification" in review)
                          + sum(check.get("sampled_images", len(check["frames"])) if "frames" in check else len(check["shots"]) for check in goal_calls),
        "review_errors": sum(review["prediction"] == "ERROR" for review in calls),
        "median_review_seconds": median(review["seconds"] for review in process_calls + goal_calls)
                                 if process_calls or goal_calls else None,
        "baseline_label": "同批上一版终点验收",
        "baseline": metrics([reference[index] for index in ids]) if reference else None,
    })
    print(json.dumps({name: summary[name] for name in ("overall", "goal_counts", "process_alarm_counts",
                                                       "process_review_counts", "median_review_seconds")}, ensure_ascii=False))


if __name__ == "__main__":
    main()

