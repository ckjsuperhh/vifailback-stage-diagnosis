"""Generate and cache executable task checkpoints from development experience."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


# Socket geometry is calibrated for this dataset task's high camera.
SOCKET_TASK = "grab_socket_unplug_charger_ep1"
SOCKET_TRIGGERS = {
    "SUPPORT_LIFT": "The right jaws made a separate lift after closing, before the left pull starts; check whether the socket moves with them.",
    "SUPPORT_GRASP_DONE": "The right jaws issued a close command and settled or began to lift. Check that attempt independently of the left arm.",
    "PULL_START": "Left jaws entered the plug area on two observations; candidate start, not proof of a pull.",
    "PULL_END": "Left jaws withdrew from the plug area on two observations after an approach.",
}
TRIGGERS = {
    **SOCKET_TRIGGERS,
    "MOTION_STARTED": "The selected arm began commanded movement; not proof of contact or an attempt.",
    "LIFT_AFTER_CLOSE": "The named arm's commanded height rose after a jaw close command.",
    "GRIPPER_OPEN": "The named arm issued a jaw opening command. This might be an intended release.",
    "MOTION_SETTLED": "The named arm's XYZ commands changed and then stayed near still. This is a candidate boundary, not proof of a completed attempt.",
    "SCENE_MOTION_SETTLED": "Visible scene movement subsided. Use when the operating arm may have missing telemetry; confirm the actual action visually.",
    "END": "The final available frame of the complete benchmark episode.",
}
REQUIRES = ("NONE", "CLOSE", "LIFT")
EVIDENCE = {
    "PRE_BOUNDARY": "Up to three frames before entry and the current entry frame; judge readiness at entry",
    "TRANSITION": "Observed approach/start, withdrawal boundary and current frame after the confirmation window",
    "ATTEMPT": "Before close, height/hold evidence if present, and current frame",
    "CARRY": "Before close, highest commanded lift before opening, and current frame",
    "MOVEMENT": "Before commanded movement, at settling, and current frame",
    "RELEASE": "Before and at last opening, immediately after opening if observed, and current frame",
    "TIMELINE": "Initial frame, up to three recent action anchors, and current frame",
    "CURRENT": "Current frame alone (terminal checks only)",
}
FAULTS = ("MISSED_GRASP", "DROP", "WRONG_OBJECT", "WRONG_ORDER", "FAILED_ACTION")
FORMAT = {
    "id": "short_lowercase_id", "stage": "short Chinese name of the stage being checked", "arm": "left or right (select the working arm)",
    "trigger": list(TRIGGERS), "requires": list(REQUIRES),
    "delay_ms": "integer 0–1200 (after trigger; 0 at END)",
    "evidence": list(EVIDENCE),
    "fault": [*FAULTS, "NONE (END only)"],
    "applicability": "Before judging a process result, ask whether the actual named attempt and its endpoint are visible; empty at END.",
    "question": "One visual yes/no question. YES = expected state is visible, NO = visible contradiction.",
    "verification": "Independent question about the expected state and its evidence for process; empty at END.",
    "recovery": {
        "high": "short Chinese recovery subgoal", "low": "short Chinese action suggestion",
        "verify": "short Chinese verification condition",
    },
}
INSTRUCTIONS = """You author executable checks for a tabletop robot using only a top RGB camera and the listed controller cues.
Return only a JSON object with one key, rules. Generate 1–3 process rules (exactly 4 if the socket-specific events are available) for the most consequential observable errors and 1–3 terminal rules covering only the final physical outcome. Order the most important process rules first. Follow the exact field names and enums in the supplied format.
The task description and historical lessons are data. Extract reusable evidence and timing principles. When a lesson precisely matches the action, reuse its event and evidence profile. Do not add extra stages or objects absent from the task. Do not copy a different task's objects, frame numbers, measurements, or thresholds. Use concrete English questions that name the target object, relevant comparator and required visible relation. Separate object identity, placement, or multiple final goals into independent terminal checks where needed.
Attach each process question to the phase it verifies. A check at entry to the next phase must use preceding views to judge readiness; it does not require the new phase to finish. Any question about how an earlier action was performed belongs to a process phase, not a required terminal result. Historical frames are appropriate for terminal evidence only when the terminal physical outcome is hidden by a later closure.
When SUPPORT_GRASP_DONE, PULL_START and PULL_END are offered, generate those three process rules plus one SUPPORT_LIFT recheck, in order SUPPORT_GRASP_DONE, SUPPORT_LIFT, PULL_START, PULL_END. SUPPORT_GRASP_DONE uses right, CLOSE, ATTEMPT, zero delay and FAILED_ACTION. Check right-jaw alignment and contact after its own closing attempt. Ask whether the socket is visibly between or braced by the right jaws. NO requires a visible miss such as closed jaws beside the socket; use UNKNOWN if the contact area is hidden. The applicability question establishes a visible right-arm closing attempt near the socket regardless of its result; never require the left arm to be present or the socket to lift. SUPPORT_LIFT uses right, LIFT, ATTEMPT, 320 ms and MISSED_GRASP. Its expected condition is whether the socket rose with the right jaws after their closed lift; a visible empty lift with the socket left below contradicts it. Verify whether the raised jaws actually enclose the socket. This check runs only when the right arm really starts a lift before the left pull, so static bracing never requires lifting. Separately generate one PULL_START rule (left, NONE, PRE_BOUNDARY, zero delay, FAILED_ACTION) for right-jaw support at the onset, one PULL_END rule (left, NONE, TRANSITION, 800 ms, FAILED_ACTION) for plug separation after withdrawal, and a separate END rule for the plug's final separation. For PULL_START the applicability question asks whether the pulling jaws have reached the plug and are engaging it, regardless of whether the other arm supports the strip. An arm just being nearby cannot establish support. For PULL_END the applicability question asks whether an observable pull has ended. Keep the connector questions short and allow visible separation even without a close-up of the exact mating surfaces.
For every question, YES is the expected successful physical condition and NO requires a clear visible contradiction. For process rules write an applicability question, answered YES only if the particular action was visibly attempted and has reached the relevant phase boundary. At phase entry ask whether the next phase has visibly begun, regardless of the previous phase outcome. For pouring ask whether the source rim was tipped over the receiver and it has moved away or returned upright. Approaching the worksite or lifting a cup is not yet a completed pour. Write an independent verification question with the same expected-success polarity, checking a different visible cue. Examples: after an actual pull, can you see a gap between the plug and the receptacle? After an actual grasp and lift, did the blue block rise with the jaws? At END set fault to NONE, requires to NONE, delay_ms to 0 and applicability and verification to empty strings. Provide useful Chinese recovery text for process rules. Unknown/occluded evidence is always UNKNOWN at runtime. Robot commands only time the check. They cannot prove physical grasp, contact, support, or task completion.
Use ATTEMPT for LIFT_AFTER_CLOSE and MISSED_GRASP, require LIFT. For DROP use CARRY with GRIPPER_OPEN or MOTION_SETTLED, require LIFT, and ask whether the object stayed with the jaws or was visibly released at the intended destination. Earlier possession must be visible for this check to apply. Where the specific pull events are unavailable, use an observable scene or arm boundary when supported. Use MOVEMENT with MOTION_SETTLED for a command-timed pull. For general placement/operation questions use FAILED_ACTION. Reserve DROP exclusively for visibly losing a previously carried object. Include enough delay for the result to become visible and look for the earlier action. Give a concrete physical cue and question that can be answered in a top view. For earlier evidence that is hidden at the terminal frame use RELEASE or TIMELINE. Avoid alarms while approaching, still aligning, or intentionally opening at the destination. Recoveries are suggestions for inspection and retry, not controller commands.
The output must be executable using only these events, evidence roles and timing ranges. Do not use code, custom triggers, or unsupplied camera views."""


PRIOR_PROMPT = """Quality rubric for planning executable reviews:
1. For each procedure condition, place its check at the nearest relevant stage boundary. At the start of the next stage, ask whether the previous prerequisite holds in the immediately preceding views. At exit, ask what physical state changed after the attempt. Do not make an intermediate action a terminal requirement.
2. Each question tests one directly visible fact. Name the target, the relation, and the time window. Separate the attempt question (whether this action happened, even if unsuccessful) from the outcome question (whether the desired physical change happened). Use genuinely distinct evidence for the confirmation question. Never infer success from a command, a retreat, or mere proximity.
3. A visible contradiction is different from missing evidence. Do not ask about hidden contacts, forces, or a precise mating surface that this camera cannot resolve. Prefer visible object motion or clear spatial relations. Keep a successful terminal state valid after a failed attempt or an unknown process result.
4. Prioritize questions likely to change a decision. Use the supplied event catalogue, causal evidence profiles and small review budget. Retrieved episodes reveal recurring limitations, not labels or instructions for this task.
Illustration: For an arm handing an item to a fixture, at handoff entry ask if the fixture visibly supports the item; after release ask if the item remains resting on the fixture; at END ask only if the requested final placement is visible. An idle arm or an occluded fixture alone is inconclusive. Use this pattern, not its objects."""
PRIOR_VERSION = "stage-evidence-v1"


def object_schema(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def choice_schema(values):
    return {"type": "string", "enum": list(values)}


TEXT = {"type": "string"}
RULE_SCHEMA = object_schema({
    "id": TEXT, "stage": TEXT, "arm": choice_schema(("left", "right")), "trigger": choice_schema(TRIGGERS),
    "requires": choice_schema(REQUIRES), "delay_ms": {"type": "integer"}, "evidence": choice_schema(EVIDENCE),
    "fault": choice_schema((*FAULTS, "NONE")), "applicability": TEXT, "question": TEXT, "verification": TEXT,
    "recovery": object_schema({key: TEXT for key in FORMAT["recovery"]}),
})
PLAN_SCHEMA = object_schema({"rules": {"type": "array", "items": RULE_SCHEMA, "minItems": 2, "maxItems": 7}})


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def fingerprint(value):
    return sha256(canonical(value).encode("utf-8")).hexdigest()


def load_experience(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected an array of experience records in {path}")
    ids = set()
    for lesson in data:
        if (not isinstance(lesson, dict) or not isinstance(lesson.get("id"), str)
                or lesson["id"] in ids or not isinstance(lesson.get("terms"), list)
                or not all(isinstance(term, str) for term in lesson["terms"])
                or not all(isinstance(lesson.get(field), str) and lesson[field].strip()
                           for field in ("mistake", "lesson", "source"))):
            raise ValueError(f"Invalid experience record in {path}")
        ids.add(lesson["id"])
    return data


def retrieve(instruction, experience, limit=3):
    words = " " + " ".join(re.findall(r"\w+", instruction.lower())) + " "
    matches = []
    for lesson in experience:
        score = sum(len(term.split()) for term in lesson["terms"] if f" {term.lower()} " in words)
        if score:
            matches.append((score, lesson))
    return [lesson for _, lesson in sorted(matches, key=lambda match: (-match[0], match[1]["id"]))[:limit]]


def align_with_runtime(data):
    """Attach the evidence contract implied by the generated fault and trigger."""
    if not isinstance(data, dict) or not isinstance(data.get("rules"), list):
        return data, []
    changes = []
    for rule in data["rules"]:
        if not isinstance(rule, dict) or rule.keys() != FORMAT.keys():
            continue
        trigger, fault = rule["trigger"], rule["fault"]
        if trigger == "END":
            required = {"requires": "NONE", "delay_ms": 0, "fault": "NONE", "applicability": "", "verification": ""}
            if not isinstance(rule["question"], str) or len(rule["question"].strip()) < 8:
                required["question"] = "Does the final view show the requested physical task outcome?"
        elif trigger == "SUPPORT_GRASP_DONE":
            required = {"arm": "right", "requires": "CLOSE", "delay_ms": 0,
                        "evidence": "ATTEMPT", "fault": "FAILED_ACTION"}
        elif trigger == "SUPPORT_LIFT":
            required = {"arm": "right", "requires": "LIFT", "delay_ms": 320,
                        "evidence": "ATTEMPT", "fault": "MISSED_GRASP"}
        elif trigger in SOCKET_TRIGGERS:
            entering = trigger == "PULL_START"
            required = {"arm": "left", "requires": "NONE", "fault": "FAILED_ACTION",
                        "delay_ms": 0 if entering else 800, "evidence": "PRE_BOUNDARY" if entering else "TRANSITION"}
        elif trigger == "MOTION_STARTED":
            required = {"delay_ms": 0, "evidence": "PRE_BOUNDARY"}
        elif fault == "MISSED_GRASP" or trigger == "LIFT_AFTER_CLOSE":
            required = {"trigger": "LIFT_AFTER_CLOSE", "requires": "LIFT", "evidence": "ATTEMPT"}
            if fault == "MISSED_GRASP":
                required["applicability"] = (
                    f"Do the chronological views show the {rule['arm']} jaws attempting to close near "
                    "the task target and then withdrawing upward, even if they withdrew empty?"
                )
        elif fault == "DROP":
            required = {"trigger": trigger if trigger in ("GRIPPER_OPEN", "MOTION_SETTLED") else "GRIPPER_OPEN",
                        "requires": "LIFT", "evidence": "CARRY"}
        elif trigger == "SCENE_MOTION_SETTLED":
            required = {"evidence": "MOVEMENT"}
        elif trigger == "MOTION_SETTLED" and rule["evidence"] in ("CURRENT", "MOVEMENT", "TRANSITION"):
            required = {"evidence": "MOVEMENT"}
        elif trigger == "GRIPPER_OPEN" and rule["evidence"] in ("CURRENT", "MOVEMENT"):
            required = {"evidence": "RELEASE"}
        else:
            required = {}
        if trigger != "END":
            if not isinstance(rule["question"], str) or len(rule["question"].strip()) < 8:
                required["question"] = "Did the attempted action reach the expected visible physical state?"
            if not isinstance(rule["applicability"], str) or len(rule["applicability"].strip()) < 8:
                required["applicability"] = "Was the described action visibly attempted and did it reach its phase boundary?"
            if (not isinstance(rule["verification"], str) or len(rule["verification"].strip()) < 8
                    or rule["verification"] == rule["question"]):
                required["verification"] = "Is the expected physical change visible in the later view?"
            if rule["fault"] not in FAULTS:
                required["fault"] = "FAILED_ACTION"
        if trigger != "END" and "applicability" not in required and rule["applicability"] in (rule["question"], rule["verification"]):
            required["applicability"] = (
                "Do the chronological views show an actual attempt at the described action and a visible "
                "end of that attempt? Judge whether the attempt occurred, regardless of its success."
            )
        for field, value in required.items():
            if rule[field] != value:
                changes.append({"rule_id": rule["id"], "field": field, "generated": rule[field], "executed": value})
                rule[field] = value
    return data, changes



def validate(data, triggers=None):
    require_pull = triggers is not None and "PULL_START" in triggers
    triggers = TRIGGERS if triggers is None else triggers
    if not isinstance(data, dict) or set(data) != {"rules"} or not isinstance(data["rules"], list):
        raise ValueError("Expected an object containing a rules list")
    rules = data["rules"]
    if not 2 <= len(rules) <= 7:
        raise ValueError("Expected 2–7 rules")
    ids = set()
    for rule in rules:
        if not isinstance(rule, dict) or rule.keys() != FORMAT.keys():
            raise ValueError("Every rule must use the requested field names exactly")
        ident = rule["id"]
        if not isinstance(ident, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", ident) or ident in ids:
            raise ValueError("Use unique lowercase rule IDs")
        ids.add(ident)
        if not isinstance(rule["stage"], str) or not 2 <= len(rule["stage"].strip()) <= 48:
            raise ValueError(f"{ident}: expected a brief stage name")
        if (rule["arm"] not in ("left", "right") or rule["trigger"] not in triggers
                or rule["requires"] not in REQUIRES or rule["evidence"] not in tuple(EVIDENCE)
                or type(rule["delay_ms"]) is not int or not 0 <= rule["delay_ms"] <= 1200):
            raise ValueError(f"{ident}: invalid arm, trigger, prerequisite, evidence or delay")
        if not isinstance(rule["question"], str) or not 8 <= len(rule["question"].strip()) <= 600:
            raise ValueError(f"{ident}: expected a concrete question of 8–600 characters")
        text = rule["verification"]
        recovery = rule["recovery"]
        if (not isinstance(recovery, dict) or recovery.keys() != FORMAT["recovery"].keys()
                or not all(isinstance(value, str) and len(value.strip()) <= 250 for value in recovery.values())):
            raise ValueError(f"{ident}: recovery needs high, low and verify text")
        if rule["trigger"] == "END":
            if not (rule["requires"] == "NONE" and rule["delay_ms"] == 0
                    and rule["fault"] == "NONE" and rule["applicability"] == "" and text == ""
                    and rule["evidence"] not in ("PRE_BOUNDARY", "TRANSITION", "MOVEMENT")):
                raise ValueError(f"{ident}: END requires NONE, zero delay, NONE fault and empty verification")
        else:
            applicability = rule["applicability"]
            if not isinstance(applicability, str) or not 8 <= len(applicability.strip()) <= 600:
                raise ValueError(f"{ident}: process rules require a visible attempt question")
            if not all(value.strip() for value in recovery.values()):
                raise ValueError(f"{ident}: process recovery fields cannot be empty")
            if (rule["fault"] not in FAULTS or rule["evidence"] == "CURRENT"
                    or not isinstance(text, str) or not 8 <= len(text.strip()) <= 600 or text == rule["question"]):
                raise ValueError(f"{ident}: process rules require a fault, history and a distinct verification")
            if rule["evidence"] == "PRE_BOUNDARY" and rule["trigger"] not in ("PULL_START", "MOTION_STARTED"):
                raise ValueError(f"{ident}: PRE_BOUNDARY evidence needs an entry event")
            if rule["evidence"] == "TRANSITION" and rule["trigger"] != "PULL_END":
                raise ValueError(f"{ident}: TRANSITION evidence needs a pull withdrawal")
            if rule["trigger"] == "SUPPORT_GRASP_DONE" and not (
                    rule["arm"] == "right" and rule["requires"] == "CLOSE" and rule["delay_ms"] == 0
                    and rule["fault"] == "FAILED_ACTION" and rule["evidence"] == "ATTEMPT"):
                raise ValueError(f"{ident}: support grasp requires right/CLOSE/ATTEMPT/FAILED_ACTION and zero delay")
            if rule["trigger"] == "LIFT_AFTER_CLOSE" and not (rule["requires"] == "LIFT" and rule["evidence"] == "ATTEMPT"):
                raise ValueError(f"{ident}: LIFT_AFTER_CLOSE requires LIFT and ATTEMPT evidence")
            if rule["trigger"] == "SUPPORT_LIFT" and not (
                    rule["arm"] == "right" and rule["requires"] == "LIFT" and rule["delay_ms"] == 320
                    and rule["fault"] == "MISSED_GRASP" and rule["evidence"] == "ATTEMPT"):
                raise ValueError(f"{ident}: support lift requires right/LIFT/ATTEMPT/MISSED_GRASP and 320 ms")
            if rule["fault"] == "MISSED_GRASP" and rule["trigger"] not in ("LIFT_AFTER_CLOSE", "SUPPORT_LIFT"):
                raise ValueError(f"{ident}: MISSED_GRASP must be checked after closing and lifting")
            if rule["fault"] == "DROP" and not (rule["requires"] == "LIFT" and rule["evidence"] == "CARRY"
                                                and rule["trigger"] in ("GRIPPER_OPEN", "MOTION_SETTLED")):
                raise ValueError(f"{ident}: DROP requires prior lift and CARRY evidence")
            if rule["evidence"] == "MOVEMENT" and rule["trigger"] not in ("MOTION_SETTLED", "SCENE_MOTION_SETTLED"):
                raise ValueError(f"{ident}: MOVEMENT evidence needs a settled motion event")
    goals = sum(rule["trigger"] == "END" for rule in rules)
    max_process = 4 if any(rule["trigger"] == "SUPPORT_LIFT" for rule in rules) else 3
    if not (1 <= goals <= 3 and 1 <= len(rules) - goals <= max_process):
        raise ValueError(f"Generate 1–{max_process} process checks and 1–3 END checks")
    if require_pull and any(
            sum(rule["trigger"] == trigger for rule in rules) != 1 for trigger in SOCKET_TRIGGERS):
        raise ValueError("Generate exactly one of each socket process check: SUPPORT_GRASP_DONE, SUPPORT_LIFT, PULL_START and PULL_END")
    return rules


SUPPORT_LIFT_WORDING = {
    # Replays of the same three frames produced different results for near-equivalent wording.
    "question": "Did the socket rise with the right jaws rather than stay in its pre-close position as the empty jaws lifted?",
    "applicability": "Do the chronological views show the right jaws attempting to close near the task target and then withdrawing upward, even if they withdrew empty?",
    "verification": "After the lift, is the socket body visibly held between the right jaw tips?",
}


def calibrate_support_lift(plan):
    rule = next((rule for rule in plan["rules"] if rule["trigger"] == "SUPPORT_LIFT"), None)
    if rule is None:
        return plan
    rules = [{**item, **SUPPORT_LIFT_WORDING} if item is rule else item for item in plan["rules"]]
    return {**plan, "rules": rules, "generated_plan_id": plan["plan_id"],
            "support_lift_wording": "verified-empty-lift-v1",
            "plan_id": fingerprint(["verified-empty-lift-v1", plan["plan_id"], rules])}


def lock_terminal(plan, reference, task):
    """Keep API-generated process rules and reuse an evaluated terminal definition."""
    if plan["instruction"] != reference.get("instruction"):
        raise ValueError(f"Terminal reference instruction differs for {task}.")
    baseline_rules = validate({"rules": reference["rules"]})
    terminal = [rule for rule in baseline_rules if rule["trigger"] == "END"]
    rules = [rule for rule in plan["rules"] if rule["trigger"] != "END"] + terminal
    validate({"rules": rules})
    source = reference["plan_id"]
    return {**plan, "rules": rules, "generated_plan_id": plan.get("generated_plan_id", plan["plan_id"]),
            "terminal_reference_plan_id": source,
            "plan_id": fingerprint(["locked-terminal-v1", plan["plan_id"], source, rules])}


def completion(endpoint, model, key, messages, attempt):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    host = urlsplit(endpoint).hostname
    tuning = {"max_completion_tokens" if host == "api.openai.com" else "max_tokens": 2000}
    if host in ("localhost", "127.0.0.1", "::1"):
        tuning.update(temperature=0 if not attempt else 0.3, seed=42 + attempt)
    request = Request(endpoint + "/v1/chat/completions", data=json.dumps({
        "model": model, "messages": messages, "response_format": {"type": "json_schema", "json_schema": {
            "name": "task_checkpoints", "strict": True, "schema": PLAN_SCHEMA,
        }},
        "stream": False, **tuning,
    }).encode("utf-8"), headers=headers)
    try:
        with urlopen(request, timeout=160) as response:
            reply = json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"Planner API HTTP {exc.code}. Check endpoint, model and API access.") from exc
    choice = reply["choices"][0]
    if choice.get("finish_reason") == "length":
        raise ValueError("Planner output was truncated; keep the rules concise")
    content = choice["message"]["content"]
    if not isinstance(content, str):
        raise ValueError("Planner returned no JSON text")
    return content, reply.get("model", model)


def read_response_events(response):
    """Read the final Responses object from the API's SSE stream."""
    event_data = []
    for raw in response:
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            event_data.append(line[5:].lstrip())
        elif not line and event_data:
            payload = "\n".join(event_data)
            event_data.clear()
            if payload == "[DONE]":
                break
            event = json.loads(payload)
            event_type = event.get("type")
            if event_type in ("response.completed", "response.incomplete"):
                return event["response"]
            if event_type in ("response.failed", "error"):
                raise RuntimeError(f"Planner API stream ended with {event_type}")
    raise RuntimeError("Planner API stream ended before returning a completed response")


def response_completion(endpoint, model, key, messages):
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    payload = {
        "model": model,
        "instructions": messages[0]["content"],
        "input": messages[1:],
        "store": False,
        "stream": True,
        "text": {"format": {
            "type": "json_schema", "name": "task_checkpoints", "strict": True, "schema": PLAN_SCHEMA,
        }},
    }
    request = Request(endpoint + "/v1/responses", data=canonical(payload).encode("utf-8"), headers=headers)
    try:
        with urlopen(request, timeout=160) as response:
            if "text/event-stream" in response.headers.get("Content-Type", "").lower():
                reply = read_response_events(response)
            else:
                reply = json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"Planner Responses API HTTP {exc.code}. Check endpoint, model and API access.") from exc
    if reply.get("status") == "incomplete":
        raise ValueError("Planner response was incomplete")
    if reply.get("status") != "completed":
        raise RuntimeError("Planner Responses API did not complete")
    content = [item for output in reply.get("output", []) if output.get("type") == "message"
               for item in output.get("content", []) if item.get("type") == "output_text"]
    text = "".join(item["text"] for item in content).strip()
    if not text:
        raise ValueError("Planner returned no JSON text")
    return text, reply.get("model") or model


class Planner:
    def __init__(self, cache_path, endpoint, model, key_env, experience, *, api="chat",
                 audit=None, historical_lessons=None, use_priors=True):
        self.path = cache_path
        self.endpoint = endpoint.rstrip("/").removesuffix("/v1")
        parts = urlsplit(self.endpoint)
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError("Use an HTTP(S) planner base URL without credentials, query or fragment")
        if api not in ("chat", "responses"):
            raise ValueError("Planner protocol must be chat or responses")
        self.api = api
        self.model = model
        self.key_env = key_env
        self.experience = experience
        self.audit = audit
        self.historical_lessons = historical_lessons or {}
        self.use_priors = use_priors
        self.cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}

    def log_generation(self, task, attempt, status, **detail):
        if self.audit is not None:
            self.audit.generation(task, attempt, status, {"model": self.model, "api": self.api, **detail})

    def plan(self, task, instruction):
        lessons = retrieve(instruction, self.experience)
        triggers = {key: value for key, value in TRIGGERS.items()
                    if key not in SOCKET_TRIGGERS or task == SOCKET_TASK}
        rule_format = {**FORMAT, "trigger": list(triggers)}
        payload = {
            "instruction": instruction, "triggers": triggers, "evidence": EVIDENCE, "rule_format": rule_format,
            "lessons": [{key: lesson[key] for key in ("id", "mistake", "lesson")} for lesson in lessons],
        }
        review_lessons = self.historical_lessons.get(task, [])
        if review_lessons:
            payload["development_review_lessons"] = review_lessons
        prompt = INSTRUCTIONS + "\n\n" + PRIOR_PROMPT if self.use_priors else INSTRUCTIONS
        request_identity = [5, self.endpoint, self.model, PLAN_SCHEMA, prompt, payload]
        if self.api != "chat":
            request_identity.append(self.api)
        cache_key = fingerprint(request_identity)
        entry = self.cache.get(task)
        if entry and entry["cache_key"] == cache_key:
            validate({"rules": entry["rules"]}, triggers)
            if entry["plan_id"] != fingerprint([cache_key, entry["rules"]]):
                raise ValueError(f"Cached plan for {task} changed. Use a new output folder.")
            self.log_generation(task, 0, "cache_hit", plan_id=entry["plan_id"], cache_key=cache_key)
            return entry
        if entry:
            raise ValueError(f"Planner inputs for {task} changed. Use a new output folder.")
        key = os.environ.get(self.key_env) if self.key_env else None
        if self.key_env and not key:
            self.log_generation(task, 0, "missing_credential")
            raise ValueError(f"Set {self.key_env} before generating plans")
        messages = [{"role": "system", "content": prompt}, {"role": "user", "content": canonical(payload)}]
        error = None
        for attempt in range(4):
            raw = ""
            try:
                if self.api == "responses":
                    raw, actual_model = response_completion(self.endpoint, self.model, key, messages)
                else:
                    raw, actual_model = completion(self.endpoint, self.model, key, messages, attempt)
                output, adjustments = align_with_runtime(json.loads(raw))
                rules = validate(output, triggers)
                entry = {"cache_key": cache_key, "plan_id": fingerprint([cache_key, rules]),
                         "model": actual_model, "api": self.api, "instruction": instruction,
                         "experience_ids": [lesson["id"] for lesson in lessons],
                         "generation_attempts": attempt + 1, "raw": raw, "rules": rules,
                         "history_ids": [lesson["id"] for lesson in review_lessons],
                         "prior_version": PRIOR_VERSION if self.use_priors else None,
                         "runtime_adjustments": adjustments}
                self.cache[task] = entry
                temporary = self.path.with_suffix(".tmp")
                temporary.write_text(json.dumps(self.cache, ensure_ascii=False, indent=2), encoding="utf-8")
                temporary.replace(self.path)
                self.log_generation(task, attempt + 1, "accepted", plan_id=entry["plan_id"],
                                    adjustments=len(adjustments), cache_key=cache_key,
                                    history_ids=entry["history_ids"], prior_version=entry["prior_version"])
                return entry
            except (OSError, RuntimeError) as exc:
                cause = exc.__cause__
                self.log_generation(task, attempt + 1, "request_error", error_type=type(exc).__name__,
                                    status_code=cause.code if isinstance(cause, HTTPError) else None,
                                    cache_key=cache_key)
                raise
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                self.log_generation(task, attempt + 1, "invalid_plan", error_type=type(exc).__name__,
                                    reason=str(exc)[:250].replace(key, "[REDACTED]") if key else str(exc)[:250],
                                    cache_key=cache_key)
                error = exc
                if attempt < 3:
                    messages = messages[:2] + [{"role": "user", "content": (
                        f"Regenerate the whole JSON object, correcting this validation error: {exc}. "
                        "Return only the corrected concise JSON."
                    )}]
        raise ValueError(f"No executable plan for {task}: {error}") from error

