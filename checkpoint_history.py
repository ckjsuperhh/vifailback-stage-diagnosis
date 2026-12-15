"""Local audit records and compact, evidence-aware lessons for planning."""

from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
import json
import re
import sqlite3


# Raw runs and official outcomes stay local. Only these vetted summaries can enter a prompt.
LESSONS = {
    "boundary_recheck": {
        "observation": "Previous process reviews reached a candidate boundary but could not confirm the attempt.",
        "guidance": "Ask a separate question that establishes the attempt occurred, regardless of success. Use before/after views from the actual stage and defer if either state is hidden.",
    },
    "pull_result_visibility": {
        "observation": "Several withdrawal checks still could not resolve the connector state.",
        "guidance": "Use the contact view before withdrawal and a clear view after it. Ask about physical connector separation only. A jaw leaving the area is a time cue; if the connector is obscured, defer.",
    },
    "separate_procedure_and_goal": {
        "observation": "The development audit found differences between terminal predictions and trajectory outcome labels.",
        "guidance": "Use one directly visible physical relation per final question. Keep arm support, grip technique, and intermediate order as separate process questions. Unknown visual evidence alone cannot establish failure.",
    },
    "missing_boundary": {
        "observation": "Some scheduled process checks did not get reviewed before the observation window ended.",
        "guidance": "Use the earliest supported observable boundary and the shortest confirmation delay justified by the action. Keep a distinct terminal check and leave an incomplete stage unresolved.",
    },
    "budget_pressure": {
        "observation": "Earlier process candidates exhausted the review budget in some runs.",
        "guidance": "Prioritize independently observable high-impact transitions. Avoid redundant questions that fire on routine motion and reserve capacity for the later outcome check.",
    },
}
TOKEN = re.compile(r"[a-z0-9]+")


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def family(task):
    return re.sub(r"(?:_ep(?:isode)?_?\d+)$", "", task.lower())


def words(value):
    return set(TOKEN.findall(value.lower())) - {"the", "and", "from", "with", "place", "pick", "put", "grasp", "take"}


def snapshot(path, tasks, lookup, scope):
    """A resumed task uses the same lessons as its first invocation."""
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["scope"] != scope:
            raise ValueError("History scope changed. Use a new output folder.")
    else:
        data = {"scope": scope, "tasks": {}}
    missing = tasks.keys() - data["tasks"].keys()
    if not missing:
        return data["tasks"]
    data["tasks"].update({task: lookup(task, tasks[task]) for task in sorted(missing)})
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return data["tasks"]


class History:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=15)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS generation (
                    id INTEGER PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP,
                    task TEXT NOT NULL, attempt INTEGER NOT NULL, status TEXT NOT NULL,
                    detail TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS evaluation (
                    signature TEXT PRIMARY KEY, task TEXT NOT NULL, development INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS evaluation_development ON evaluation(development);
            """)

    def generation(self, task, attempt, status, detail):
        with closing(sqlite3.connect(self.path, timeout=15)) as db, db:
            db.execute("INSERT INTO generation(task, attempt, status, detail) VALUES (?,?,?,?)",
                       (task, attempt, status, encode(detail)))

    def evaluation(self, row, *, development=False):
        reviews = []
        for item in row["reviews"]:
            review = {key: item.get(key) for key in (
                "kind", "frame", "event_frame", "rule_id", "trigger", "process_status", "prediction",
                "answer", "alarm_withheld",
            )}
            review["frames"] = [shot["frame"] for shot in item.get("shots", [])]
            review["checks"] = [{key: check.get(key) for key in ("rule_id", "prediction", "answer", "frames")}
                                for check in item.get("checks", [])]
            for key in ("applicability", "verification"):
                if key in item:
                    review[key] = item[key].get("prediction")
            reviews.append(review)
        payload = {
            "task": row["task"], "episode": row["episode_index"], "plan_id": row.get("plan_id"),
            "label": row["label"], "goal": row.get("goal_prediction", row["prediction"]),
            "trace": row.get("checkpoint_trace", {}), "reviews": reviews,
        }
        signature = sha256(encode(payload).encode("utf-8")).hexdigest()
        with closing(sqlite3.connect(self.path, timeout=15)) as db, db:
            db.execute("""INSERT INTO evaluation VALUES (?,?,?,?)
                          ON CONFLICT(signature) DO UPDATE SET
                          development=MAX(evaluation.development, excluded.development)""",
                       (signature, row["task"], int(development), encode(payload)))

    def import_development(self, path):
        # JSONL is append-only; evaluate its last completed version of each episode.
        rows = {}
        with path.open(encoding="utf-8") as handle:
            for row in map(json.loads, handle):
                if isinstance(row.get("reviews"), list):
                    rows[row["episode_index"]] = row
        if not rows:
            raise ValueError(f"No evaluated episodes with reviews in {path}")
        for row in rows.values():
            self.evaluation(row, development=True)
        return len(rows)

    def development_rows(self):
        with closing(sqlite3.connect(self.path, timeout=15)) as db:
            return [(task, json.loads(payload))
                    for task, payload in db.execute("SELECT task, payload FROM evaluation WHERE development=1")]


def relevant_lessons(task, instruction, history, *, cross_task=False, balanced=False):
    """Mine repeated observations; labels alone never certify a process alarm."""
    related = defaultdict(list)
    seen = set()
    target = family(task)
    terms = words(target + " " + instruction)
    for source, row in history:
        same = family(source) == target
        overlap = len(terms & words(source))
        if (same and not cross_task) or (not same and overlap):
            identity = (source, row["episode"])
            if balanced and identity in seen:
                continue
            seen.add(identity)
            related[(same, family(source))].append(row)

    scores = Counter()
    for (same, source_family), rows in related.items():
        weight = 2 if same else 1
        if balanced:
            overlap = len(terms & words(source_family))
            weight = (1.0 if same else overlap / len(terms | words(source_family))) / len(rows)
        reviews = [item for row in rows for item in row["reviews"] if item["kind"] == "process"]
        pulls = [item for item in reviews if item["trigger"] == "PULL_END"]
        unknown_pulls = sum(item["process_status"] == "UNKNOWN" for item in pulls)
        if unknown_pulls >= 2 and unknown_pulls * 2 >= len(pulls):
            support = sum(any(item["trigger"] == "PULL_END" and item["process_status"] == "UNKNOWN"
                              for item in row["reviews"] if item["kind"] == "process")
                          for row in rows) if balanced else unknown_pulls
            if support >= 2:
                scores["pull_result_visibility"] += weight * support
        unknown_attempts = (sum(any(item.get("applicability") in ("NO", "UNKNOWN") for item in row["reviews"])
                                for row in rows) if balanced else
                            sum(item.get("applicability") in ("NO", "UNKNOWN") for item in reviews))
        if unknown_attempts >= 2:
            scores["boundary_recheck"] += weight * unknown_attempts
        mismatches = sum(row["goal"] in ("FAILURE", "SUCCESS") and row["goal"].lower() != row["label"]
                         for row in rows)
        if mismatches:
            scores["separate_procedure_and_goal"] += weight * mismatches
        for event, lesson in (("window_incomplete:", "missing_boundary"), ("budget_skipped:", "budget_pressure")):
            total = (sum(any(key.startswith(event) and count for key, count in row["trace"].items())
                         for row in rows) if balanced else
                     sum(count for row in rows for key, count in row["trace"].items() if key.startswith(event)))
            if total >= 2:
                scores[lesson] += weight * total
    return [{"id": key, **LESSONS[key]} for key in sorted(scores, key=lambda key: (-scores[key], key))[:3]]

