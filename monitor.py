"""Causal progress, bounded memory, failure diagnosis and recovery suggestions."""
from collections import deque
from dataclasses import asdict, dataclass
from math import dist
from typing import Optional, Tuple

from scenes import Observation

MODES = ("current", "window", "hybrid")
STAGES = {
    "approach": "接近", "grasp": "抓取", "lift": "抬升确认",
    "move": "搬运", "place": "放置",
}
FAILURES = {
    "grasp_failure": "抓取失败",
    "slip": "搬运滑落",
    "off_target": "放置偏差",
}


@dataclass(frozen=True)
class Event:
    kind: str
    step: int
    wrist_y: Optional[float] = None
    block_y: Optional[float] = None


@dataclass(frozen=True)
class Diagnostic:
    failure: str
    evidence: str
    high: str
    low: str
    verify: str


def holding(obs):
    return obs.closed and obs.block is not None and obs.wrist is not None and (
        dist(obs.block, obs.wrist) <= 10 and obs.block[1] < 59
    )


def diagnose(kind, evidence, obs):
    high, verify = {
        "grasp_failure": ("回到抓取阶段，重新对准积木，确认夹持后再搬运。",
                          "小幅抬升后确认积木随夹爪移动。"),
        "slip": ("暂停搬运，重新定位掉落的积木并抓取。",
                 "再次确认夹持后再恢复搬运。"),
        "off_target": ("回退到抓取阶段，再次抓取并把积木搬到盒上方。",
                       "松爪后确认积木稳定留在目标区。"),
    }[kind]
    dx = obs.block[0] - obs.wrist[0]
    align = "视图中水平位置已对齐" if abs(dx) < 2 else (
        "将夹爪朝画面" + ("右" if dx > 0 else "左") + "侧对准积木"
    )
    release = "确认夹爪为空后，张开夹爪。" if obs.closed else ""
    low = release + align + "，再沿画面向下接近、闭合夹爪并小幅上抬。方向均以侧视相机画面为参考。"
    return Diagnostic(kind, evidence, high, low, verify)


class Monitor:
    def __init__(self, mode, window=4, budget=4):
        self.mode = mode
        self.recent = deque(maxlen=0 if mode == "current" else window)
        self.events = deque(maxlen=budget if mode == "hybrid" else 0)

    def remember(self, event):
        # One record per event type. Refreshing moves it to the end of the queue.
        for previous in self.events:
            if previous.kind == event.kind:
                self.events.remove(previous)
                break
        self.events.append(event)

    def update(self, obs: Observation):
        past = tuple(self.recent)
        used = []
        if self.mode != "current":
            self.recent.append(obs)

        if obs.block is None or obs.wrist is None or obs.goal is None:
            state, evidence = "证据不足", "关键视觉目标不可见，等待下一帧确认。"
            diagnostic = None
        else:
            state, evidence, diagnostic, used = self.assess(obs, past)
            if self.mode == "hybrid":
                if obs.action == "grasp" and obs.closed and not any(
                    entry.kind == "夹爪闭合" for entry in self.events
                ):
                    self.remember(Event("夹爪闭合", obs.step, obs.wrist[1], obs.block[1]))
                if holding(obs) and not any(entry.kind == "已确认夹持" for entry in self.events):
                    self.remember(Event("已确认夹持", obs.step))
                if diagnostic and not any(entry.kind == "出现异常" for entry in self.events):
                    self.remember(Event("出现异常", obs.step))

        return {
            "step": obs.step, "time": obs.time, "stage": STAGES.get(obs.action, "阶段未知"),
            "status": state, "evidence": evidence, "observation": asdict(obs),
            "diagnostic": asdict(diagnostic) if diagnostic else None,
            "window_steps": [item.step for item in self.recent],
            "events": [asdict(event) for event in self.events],
            "retrieved_events": [asdict(event) for event in used],
        }

    def assess(self, obs, past: Tuple[Observation, ...]):
        used = []
        state = "进行中"
        evidence = "视觉观测与当前动作阶段相符。"
        kind = None
        on_table = obs.block[1] >= 63
        if obs.action == "place" and not obs.closed and on_table:
            if abs(obs.block[0] - obs.goal[0]) <= 10:
                state, evidence = "任务完成", "夹爪已打开，积木位于盒子的可见范围内。"
            else:
                kind, evidence = "off_target", "夹爪已打开，积木在盒子的可见范围之外。"
        elif obs.action == "lift" and obs.closed and on_table:
            # A short window may miss slow displacement from the closing frame.
            candidates = [item for item in past if item.closed and item.block and item.wrist]
            anchor = candidates[0] if candidates else None
            anchor_y = anchor.wrist[1] if anchor else None
            block_y = anchor.block[1] if anchor else None
            if self.mode == "hybrid" and not any(item.action == "grasp" for item in candidates):
                event = next((entry for entry in self.events if entry.kind == "夹爪闭合"), None)
                if event:
                    anchor_y, block_y = event.wrist_y, event.block_y
                    used.append(event)
            if anchor_y is not None and anchor_y - obs.wrist[1] >= 9 and abs(block_y - obs.block[1]) <= 2:
                kind, evidence = "grasp_failure", f"夹爪已闭合，参照帧以来抬升 {anchor_y - obs.wrist[1]:g} 像素，积木仍在桌面。"
            elif obs.block[1] - obs.wrist[1] >= 22:
                kind, evidence = "grasp_failure", "夹爪已闭合且明显高于桌面上的积木。"
            else:
                state, evidence = "待确认", "积木仍在桌面，等待足够的抬升证据。"
        elif obs.action == "move" and obs.closed and on_table:
            carried = any(holding(item) for item in past)
            if not carried:
                event = next((entry for entry in self.events if entry.kind == "已确认夹持"), None)
                if event:
                    carried = True
                    used.append(event)
            if carried:
                kind, evidence = "slip", "此前闭合夹爪附近观测到已离开桌面的积木，当前积木出现在桌面。"
            else:
                state, evidence = "待确认", "积木在桌面，当前可用观测缺少此前夹持证据。"
        elif holding(obs):
            evidence = "积木离开桌面，且位于闭合夹爪附近。"

        if kind:
            return "失败", evidence, diagnose(kind, evidence, obs), used
        return state, evidence, None, used



