
"""Object-level checks for the terminal acceptance step."""

from base64 import b64encode

import cv2

from eval_balanced import request_review

# Each check asks about one state that can be contradicted by a visible image.
# History is used only when the object may be hidden by the final closure.
CHECKS = {
    "drag_basket_place_cube_ep1": (
        ("蓝积木入篮", "Is the blue cube visibly inside the light-colored basket?", False),
        ("篮子位置", "Is the light-colored basket in the central work area of the white table, away from the table edges?", False),
    ),
    "grab_socket_unplug_charger_ep1": (
        ("充电头已拔出", "Is the white rectangular charger physically separate from the white power strip? "
         "Look for the distinct white adapter body at the strip's leftmost receptacle. If it is visibly seated "
         "in that receptacle, answer NO, even if a gripper lifted the strip. If there is a visible gap or the "
         "charger lies separately on the table, answer YES.", False),
    ),
    "lift_lid_and_place_cube_ep1": (
        ("锅盖盖好", "Look at the center of the silver pot. Is there a raised narrow silver handle over the "
         "middle, and not beside the pot?", False),
        ("红积木在锅内", "Look for the release of the red cube. Do you see the red cube resting below the rim "
         "inside the exposed pot in an earlier image while the glass lid and its raised center handle "
         "are visibly moved aside? If the cube is set on the glass with the center lid handle still in place, "
         "answer NO. A red cube merely appearing within the circular outline of a covered pot is not evidence.", True),
    ),
    "pick_marker_draw_cross_ep1": (
        ("笔已归还绿杯", "Where is the white marker with a black tip in the final image? Answer CUP if visibly "
         "standing in the green cup, GRIPPER if visibly held in robot jaws, TABLE if clearly outside the cup "
         "on the work surface, or UNKNOWN if you cannot locate it.", False),
        ("桌面有黑色十字", "Do you see two crossing black pen strokes on the tabletop in the final image? "
         "An X-shaped or plus-shaped mark counts. Separate short strokes without an intersection answer NO.", False),
    ),
    "pull_bottom_drawer_put_can_ep1": (
        ("底层抽屉关闭", "Is the front of the bottom wooden drawer flush with the cabinet and the drawer cavity "
         "fully hidden? Answer NO if the drawer protrudes and any part of its open wooden cavity is visible.", False),
        ("罐子放在底层抽屉内", "In the views where the lower drawer is open, is the small food tin visibly "
         "resting in its wooden cavity behind the front lip, with the gripper away? The tin has a gold lid "
         "and a colorful blue printed side. Sometimes only that blue side peeks above the inside of the front "
         "lip. The last view may hide the tin when the drawer closes. Answer NO only for a visibly wrong location.", True),
    ),
}
YES_NO = {"YES": "SUCCESS", "NO": "FAILURE", "UNKNOWN": "UNCERTAIN"}
MARKER_LOCATION = {"CUP": "SUCCESS", "GRIPPER": "FAILURE", "TABLE": "FAILURE", "UNKNOWN": "UNCERTAIN"}
OPTIONS = {"笔已归还绿杯": MARKER_LOCATION}
HISTORY_PORTIONS = {
    "lift_lid_and_place_cube_ep1": (0.35, 0.58, 0.73, 0.88, 1),
    "pull_bottom_drawer_put_can_ep1": (0.70, 0.77, 0.84, 0.94, 1),
}
VIEW_CROPS = {"pull_bottom_drawer_put_can_ep1": (0.18, 0.07, 0.76, 0.80)}
VISION_PROMPT = (
    "Answer from directly visible evidence about the particular object or relation asked for. "
    "For a yes/no question answer NO for a visible contradiction, or UNKNOWN if the decisive region is obscured. "
    "For a location question choose its named option, or UNKNOWN if the object is not identifiable."
)


def goal_frames(video, frames, crop=None):
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise OSError(f"Unable to open video for goal evidence: {video}")
    shots = {}
    try:
        for frame in frames:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = capture.read()
            if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                raise OSError(f"Unable to read evidence frame {frame}: {video}")
            if crop:
                width, height = image.shape[1], image.shape[0]
                left, top, right, bottom = crop
                image = image[round(top * height):round(bottom * height), round(left * width):round(right * width)]
            ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if not ok:
                raise OSError(f"Unable to encode evidence frame {frame}: {video}")
            shots[frame] = {"frame": frame, "image": "data:image/jpeg;base64," + b64encode(jpeg).decode("ascii")}
    finally:
        capture.release()
    return shots


def ask(endpoint, shots, question, expected, system=VISION_PROMPT, focused=False):
    choices = "|".join(expected)
    grammar = "root ::= " + " | ".join(f'"{answer}"' for answer in expected)
    instruction = "Look closely at the target region." if focused else "Inspect the supplied camera evidence."
    if not focused:
        question += " Answer one of " + ", ".join(expected) + "."
    return request_review(endpoint, instruction, shots, system, question, grammar, f"({choices})", 12)


def placement_review(endpoint, title, frames, evidence, question):
    if title == "罐子放在底层抽屉内":
        outcomes = []
        for index in evidence[:-1]:
            response = ask(
                endpoint, [frames[index]],
                "In the open bottom drawer, a wood cavity is visible. Is there a small colorful object "
                "peeking over the inner edge of the drawer front? Answer OBJECT if any colored tin or blue printed "
                "edge is visibly inside, EMPTY if the visible drawer cavity is empty, or UNKNOWN if obscured.",
                ("OBJECT", "EMPTY", "UNKNOWN"), "Answer a concrete visual question.", focused=True,
            )
            outcomes.append((index, response))
            if response["prediction"] == "OBJECT":
                break
        answer = next((response for _, response in outcomes if response["prediction"] == "OBJECT"), None)
        if answer is None and all(response["prediction"] == "ERROR" for _, response in outcomes):
            return aggregate_placement(outcomes, outcomes[-1][1], "ERROR")
        return aggregate_placement(outcomes, answer, "OBJECT")

    options = ("YES", "NO", "UNKNOWN")
    base = ask(endpoint, [frames[index] for index in evidence], question, options)
    if base["prediction"] in {"YES", "ERROR"}:
        return base, evidence, 1
    outcomes = [(index, ask(
        endpoint, [frames[index]],
        "Is there a separate round clear lid visible immediately to the left side of the silver pot? "
        "Answer YES when you can see the separate round glass piece there, NO when the left side is seen "
        "and empty, or UNKNOWN.",
        options, "Answer a concrete visual question.",
    )) for index in evidence[1:3]]
    for index, response in outcomes.copy():
        if response["prediction"] != "YES":
            continue
        inside = ask(
            endpoint, [frames[index]],
            "Is the red cube visibly within the inner metal rim of the open silver pot, apart from both robotic "
            "grippers? Answer YES for a cube visible inside the rim and NO for one outside or in a gripper.",
            options, "Answer a concrete visual question.",
        )
        outcomes.append((index, inside))
        if inside["prediction"] == "YES":
            return aggregate_placement(outcomes, inside, "YES", base, evidence)
    return aggregate_placement(outcomes, base, base["prediction"], base, evidence)


def aggregate_placement(outcomes, answer, accepted, previous=None, previous_frames=()):
    responses = [response for _, response in outcomes]
    if previous:
        responses.insert(0, previous)
    answer = answer or {}
    result = {
        "prediction": accepted if answer else "UNKNOWN",
        "raw": " | ".join(response["raw"] for response in responses),
        "error": answer.get("error"),
        "seconds": round(sum(response["seconds"] for response in responses), 3),
        "attempts": sum(response["attempts"] for response in responses),
        "sampled_images": len(outcomes) + len(previous_frames),
    }
    frames = sorted(set(previous_frames) | {index for index, _ in outcomes})
    return result, frames, len(responses)


def check_goal(endpoint, video, frame, task):
    specifications = CHECKS[task]
    history = sorted({round(frame * portion) for portion in HISTORY_PORTIONS.get(task, (1,))})
    used_frames = history if any(uses_history for _, _, uses_history in specifications) else [frame]
    frames = goal_frames(video, used_frames, VIEW_CROPS.get(task))
    if task == "lift_lid_and_place_cube_ep1":
        frames.update(goal_frames(video, [frame], (0.15, 0.25, 0.66, 0.80)))
    elif task == "pull_bottom_drawer_put_can_ep1":
        frames.update(goal_frames(video, [frame]))
    records = []
    for title, question, uses_history in specifications:
        evidence = history if uses_history else [frame]
        expected = OPTIONS.get(title, YES_NO)
        if uses_history:
            result, evidence, calls = placement_review(endpoint, title, frames, evidence, question)
            if title == "罐子放在底层抽屉内":
                expected = {"OBJECT": "SUCCESS", "UNKNOWN": "UNCERTAIN"}
        else:
            focused = title == "锅盖盖好"
            system = "Answer a concrete visual question." if focused else VISION_PROMPT
            query = question + " Answer YES, NO, or UNKNOWN." if focused else question
            result = ask(endpoint, [frames[index] for index in evidence], query, expected, system, focused=focused)
            calls = 1
        records.append({
            **result, "label": title, "criterion": question, "answer": result["prediction"],
            "prediction": expected.get(result["prediction"], "ERROR"), "frames": evidence, "model_calls": calls,
        })
    return records, list(frames.values())


def combine_checks(records):
    states = {record["prediction"] for record in records}
    if "FAILURE" in states:
        return "FAILURE"
    if "ERROR" in states:
        return "ERROR"
    if not states or "UNCERTAIN" in states:
        return "UNCERTAIN"
    return "SUCCESS"

