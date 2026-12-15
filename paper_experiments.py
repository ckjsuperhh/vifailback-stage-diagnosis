"""Build reproducible paper tables from completed ViFailBack experiments."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PAPER = ROOT / "paper"

EXPERIMENTS = [
    {
        "id": "five50_dynamic",
        "name": "五任务动态检查点",
        "path": "output/vifailback-five50/summary.json",
        "scope": "heldout-five-tasks-250",
        "role": "main",
        "note": "五个任务各 25 条成功和 25 条失败。",
    },
    {
        "id": "five50_fixed",
        "name": "五任务固定规则基线",
        "path": "output/vifailback-five50-fixed/summary.json",
        "scope": "heldout-five-tasks-250",
        "role": "baseline",
        "note": "与动态检查点使用相同轨迹和视觉模型。过程检查、终点问题和推理次数均可不同。",
    },
    {
        "id": "drawer_stage50",
        "name": "抽屉叠块阶段验收",
        "path": "output/vifailback-placement-stage50-locked/summary.json",
        "scope": "development-cohort-50",
        "role": "ablation",
        "note": "锁定原来稳定的蓝块终点问题，新增粉块落桌阶段验收。",
    },
    {
        "id": "drawer_holdout25",
        "name": "抽屉叠块新增失败集",
        "path": "output/vifailback-placement-holdout/summary.json",
        "scope": "new-failure-trajectories-25",
        "role": "holdout",
        "note": "规则冻结后抽取的 25 条未用失败轨迹。没有成功轨迹，不能估计误报率。",
    },
    {
        "id": "drawer_rest65",
        "name": "抽屉叠块剩余失败集",
        "path": "output/vifailback-placement-rest/summary.json",
        "scope": "remaining-failures-65",
        "role": "holdout",
        "note": "规则冻结后抽取的剩余 65 条失败轨迹。含 1 条误判成功和 4 条不确定。",
    },
    {
        "id": "drawer_audit140",
        "name": "抽屉叠块先验配对审计",
        "path": "output/vifailback-placement-prior-audit140/summary.json",
        "scope": "paired-development-audit-140",
        "role": "development-audit",
        "note": "复用原过程和终点答案，仅补做候选视觉检查。不得作为独立测试集结果。",
    },
    {
        "id": "socket_local20",
        "name": "插座拔取本地动态规划",
        "path": "output/vifailback-dynamic-stages-local20/summary.json",
        "scope": "development-20",
        "role": "task-case",
        "note": "本地规划器和 Qwen3-VL-4B。",
    },
    {
        "id": "socket_api20",
        "name": "插座拔取 API 规划",
        "path": "output/vifailback-dynamic-stages-codexzh-sol/summary.json",
        "scope": "development-20",
        "role": "planner-ablation",
        "note": "API 规划模型生成规则，Qwen3-VL-4B 执行视觉检查。",
    },
    {
        "id": "socket_history20",
        "name": "插座拔取历史经验规划",
        "path": "output/vifailback-dynamic-stages-history-prior/summary.json",
        "scope": "development-20",
        "role": "history-ablation",
        "note": "历史经验版本，需与 API 规划版本结合规则差异解释。",
    },
] + [
    {
        "id": f"paper60_{key}",
        "name": name,
        "path": f"output/vifailback-paper60-locked-{key}/summary.json",
        "scope": "new-episodes-three-seen-task-families",
        "role": "memory-ablation",
        "note": "同一批 60 条新轨迹，固定终点问题与过程调用预算。",
    }
    for key, name in (
        ("none", "无记忆"),
        ("curated", "仅人工先验"),
        ("history", "人工先验与历史回放"),
        ("balanced", "人工先验与平衡历史回放"),
    )
]


def read_summary(relative: str):
    path = ROOT / relative
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def metric_row(spec, summary):
    if summary is None:
        return {
            **spec,
            "status": "pending",
            "total": "",
            "correct": "",
            "accuracy": "",
            "coverage": "",
            "precision": "",
            "recall": "",
            "f1": "",
            "uncertain": "",
            "early_true_alarms": "",
            "early_false_alarms": "",
        }
    overall = summary.get("overall", {})
    return {
        **spec,
        "status": "complete",
        "total": overall.get("total"),
        "correct": overall.get("correct"),
        "accuracy": overall.get("accuracy"),
        "coverage": overall.get("coverage"),
        "precision": overall.get("precision"),
        "recall": overall.get("recall"),
        "f1": overall.get("f1"),
        "uncertain": overall.get("uncertain"),
        "early_true_alarms": summary.get("early_true_alarms"),
        "early_false_alarms": summary.get("early_false_alarms"),
    }


def pct(value):
    return "—" if value in (None, "") else f"{value * 100:.1f}%"


def markdown(rows):
    lines = [
        "# ICRCA 实验汇总",
        "",
        "本表由 `paper_experiments.py` 从各评测目录的 `summary.json` 自动生成。开发集配对审计和独立冻结后测试分开标注。",
        "",
        "| 实验 | 范围 | 状态 | 条数 | 判对 | 准确率 | 覆盖率 | 失败召回 | F1 | 不确定 | 说明 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {name} | {scope} | {status} | {total} | {correct} | {accuracy} | {coverage} | {recall} | {f1} | {uncertain} | {note} |".format(
                name=row["name"],
                scope=row["scope"],
                status="已完成" if row["status"] == "complete" else "待运行",
                total=row["total"] or "—",
                correct=row["correct"] or "—",
                accuracy=pct(row["accuracy"]),
                coverage=pct(row["coverage"]),
                recall=pct(row["recall"]),
                f1=f"{row['f1']:.3f}" if isinstance(row["f1"], (int, float)) else "—",
                uncertain=row["uncertain"] if row["uncertain"] != "" else "—",
                note=row["note"],
            )
        )
    lines.extend([
        "",
        "## 投稿时的结果边界",
        "",
        "- `five50_dynamic` 和 `five50_fixed` 才能组成同一 250 条轨迹上的主对照。",
        "- `drawer_holdout25` 和 `drawer_rest65` 只有失败轨迹，适合报告失败召回，不适合报告成功误报率。",
        "- `drawer_audit140` 复用了开发集中的旧回答和部分被用于提炼先验的样本，只能说明机制和错误类型。",
        "- `socket_*` 结果用于说明规划模型、历史经验和阶段检查点的消融，样本量小于主实验。",
    ])
    return "\n".join(lines) + "\n"


def main():
    PAPER.mkdir(exist_ok=True)
    rows = [metric_row(spec, read_summary(spec["path"])) for spec in EXPERIMENTS]
    (PAPER / "experiment_matrix.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (PAPER / "experiment_matrix.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (PAPER / "experiment_matrix.md").write_text(markdown(rows), encoding="utf-8")
    print(json.dumps({"complete": sum(row["status"] == "complete" for row in rows), "total": len(rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
