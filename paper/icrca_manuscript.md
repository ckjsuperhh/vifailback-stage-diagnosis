# Phase-Aware Diagnosis of Robotic Manipulation with Executable Visual Checkpoints

中文题目：基于可执行视觉检查点的机器人操作阶段诊断

## 投稿定位

主线采用**阶段感知的机器人操作诊断**。给定任务指令、单目录像和控制器信号，规划器生成何时检查、检查什么以及用哪几帧作证。视觉模型判断可观察的物理条件，系统分别记录过程报警和最终诊断。论文用因果回放评估这一系统，并用抽屉叠块研究早期证据被遮挡的问题。历史检索是辅助模块及消融问题，恢复建议作为界面输出展示。

## Abstract

Robot manipulation failures are difficult to diagnose when later actions obscure evidence of earlier subtasks. We present a phase-aware diagnosis system that compiles natural-language task instructions into executable visual checkpoints. Each checkpoint specifies a trigger, a visual question, and a selection of evidence frames. A compact vision-language model evaluates the checkpoints using observations available at the time, while the system reports process alerts separately from final verdicts. On 250 ViFailBack trajectories covering five tasks, the checkpoint system classified 209 trajectories correctly, compared with 84 for a fixed monitoring pipeline using the same vision-language model. Under matched terminal-only readout, the respective counts were 209 and 69. The systems also differ in their visual questions and scheduling, so this comparison measures the full pipeline. In a 50-trajectory drawer-and-stacking study, retaining visible placement evidence from an earlier phase while fixing the later stacking question improved final diagnosis from 28 to 45 correct verdicts. The frozen configuration detected 83 of 90 additional failures from the same task. A separate memory ablation on 60 additional trajectories from three previously studied task families produced identical terminal verdicts across four conditions, while process alert rates varied. We discuss how evidence timing, wording, and alert verification constrain causal replay.

## 1. Introduction

第一段用轨迹 3253 引出问题。右爪放下粉块时，可直接观察粉块是否离开抽屉。左爪叠蓝块后，粉块与桌面的空间关系更难从末帧确认。模型仍应判断最终是否叠好，因此需要在各事实可见的时间分别取证。

第二段定义研究对象。系统输入视频流、夹爪和运动信号，以及自然语言任务。输出任意时刻的过程报警和结束时的最终目标判定。两种输出服务于不同问题。前者定位可观察的异常尝试，后者判断任务最终有没有达到目标，中途纠正的轨迹可能两者同时成立。

贡献可写为三项。

1. 把任务指令转成可验证的阶段检查点，明确触发条件、证据选择和视觉问答接口。
2. 在事件触发的回放中保留此前确认的落位证据，使需要分别观察的物理条件能够共同进入最终判定。
3. 在 ViFailBack 上报告系统级配对对照、阶段证据实验和历史消融，并分别给出最终判定和过程报警的结果。

## 2. Related Work

按执行中监测、计划断言与视觉提问、机器人失败诊断数据集三段组织。DoReMi 是周期约束监测的近邻，RePLan 和 ProgPrompt 适合解释任务计划如何连接视觉核验，ViFailBack 放在数据和失败反馈背景中。外部方法现阶段用于定位工作，实验表中列当前项目的固定流程。选题说明保留了更完整的基线接入设计。[DoReMi](https://arxiv.org/abs/2307.00329) · [RePLan](https://arxiv.org/abs/2401.04157) · [ProgPrompt](https://arxiv.org/abs/2209.11302) · [ViFailBack](https://github.com/x1nyuzhou/ViFailback)

## 3. Method

### 3.1 生成可执行检查点

任务开始前生成并缓存一份计划。每条规则包含工作臂、触发事件、先决条件、等待时间、证据类型、主问题、尝试是否发生的核验问题、独立复核问题和恢复建议。运行时先校验规则结构和事件约束。五任务实验的规划端记录为 API 模型标识 gpt-6.2-sol，60 条历史消融使用本地 Qwen3-VL-4B 规划。模型标识按运行记录报告。

### 3.2 按事件选取当时可用的证据

夹爪打开、闭合后抬升、运动趋稳等信号用于决定何时发问。证据包括当前帧、动作前参照和动作结果帧。视觉端统一采用 Qwen3-VL-4B-Instruct，Q4_K_M 权重和 Q8_0 视觉投影。答案为 YES、NO 或 UNKNOWN。过程问题答 NO 后，预算允许时再确认尝试确实发生且独立复核仍为 NO，才触发报警。动态组每条轨迹最多执行 6 次过程视觉调用，终点检查另计。

### 3.3 阶段证据与最终验收

抽屉叠块的阶段验收配置在右爪释放后确认粉块落位，保留该检查的证据，最终再检查蓝块是否叠在粉块上。两项都通过才判成功，明确反证判失败，关键证据缺失保留未知。实验通过选定一条释放规则启用阶段验收，其他任务是否自动选出有效阶段条件留给后续验证。

### 3.4 历史用于计划生成

先验库存储常见的观测错误、适用场景和提问建议。开发日志提取候选边界未确认、窗口不足、调用预算不足等统计信号。平衡检索按轨迹去重、按任务族归一化。应在图中画开规划前的跨轨迹历史和执行中的当前轨迹证据，其作用和评测条件不同。

## 4. Experimental Setup

| 实验 | 数据 | 控制与范围 |
|---|---|---|
| 系统对照 | 五任务共 250 条，每任务 25 成功、25 失败 | 同一视觉模型、同一轨迹。调度、视觉问题、证据和最终判定策略有变化 |
| 阶段证据 | 抽屉叠块原 50 条 | 新版本提前确认粉块落位，锁定原蓝块终点问题。过程规则也有差异 |
| 冻结后复跑 | 同任务新增 90 条失败轨迹 | 只评估同任务失败召回 |
| 历史消融 | 三个已有任务族共 60 条新轨迹，各 10 成功、10 失败 | 同一规划与视觉模型、同一终点问题、同一过程预算。评测轨迹与历史日志无交集 |
| 错误分析 | 抽屉叠块全量 140 条，含上述 50＋90 | 开发集配对复核，复用已有答案并针对性补问。样本与前两行抽屉实验重叠 |

主要指标为全样本准确率、失败召回率、成功轨迹误判为失败比例和覆盖率。UNKNOWN 计入总样本并单独报告。早于末帧的首次报警按轨迹标签分别计数。一次失败轨迹上的报警可能指向其他动作，成功轨迹也可能经历自我纠正，因此这两类计数应与事件级正确率分开。

## 5. Results

### 5.1 五任务主结果

| 最终判定口径 | 固定流程 | 动态检查点 |
|---|---:|---:|
| 各自原始口径 | 84/250（33.6%） | 209/250（83.6%） |
| 两组仅采用终点输出 | 69/250（27.6%） | 209/250（83.6%） |
| 两组均让已确认的过程报警覆盖终点输出 | 84/250（33.6%） | 206/250（82.4%） |

后两行根据原日志重新评分。原始口径下，失败检出 66/125 → 119/125，成功误判失败 82/125 → 32/125，不确定 70 → 4，视觉调用 1342 → 1483。失败轨迹中的中途报警从 27/125 降为 11/125，成功轨迹从 31/125 降为 8/125。最终诊断改善伴随着更少的中途报警，图表应同时呈现这两个方向。

### 5.2 何时观察决定哪些证据可用

原 50 条的判对数从 28 提升到 45。案例 3253 在第 122 帧用第 53、102、122 帧确认落位，第 356 帧确认叠放。冻结后同任务新增失败轨迹检出 83/90（92.2%）。两条新增先验在 140 条配对开发复核中把判对数从 128 提升到 135，合计找回 7 条失败。其作用是识别仍位于源区域的整叠积木和看似叠好、实际仍被夹住的顶块。改写整套问题的探索运行只有 2/50 判对、48 条不确定，可写为措辞敏感性的反例。

### 5.3 历史消融

| 规划记忆 | 最终判对 | 中途报警的失败轨迹 | 中途报警的成功轨迹 | 视觉调用 |
|---|---:|---:|---:|---:|
| 无记忆 | 40/60 | 1/30 | 2/30 | 368 |
| 仅人工先验 | 40/60 | 2/30 | 5/30 | 333 |
| 人工先验与原始历史检索 | 40/60 | 4/30 | 4/30 | 388 |
| 人工先验与平衡历史检索 | 40/60 | 5/30 | 7/30 | 391 |

四组逐条终点结论一致。平衡检索和原始检索给三个任务返回相同的历史条目集合，其中两个任务的排序不同。打开底层抽屉放罐的 10 条成功轨迹均在入屉检查中回答 NO。透明杯倒水的 10 条成功中 8 条被末帧问题判 NO。对代表性放罐轨迹的追踪显示，终点历史通常由初始帧和接近任务结束的几个事件组成，应继续核对是否错过抽屉打开且罐子已释放的窗口。当前历史消融支持报警行为会变化，终点改善及跨任务族迁移仍待评估。

## 6. Discussion 与下一轮改进

| 优先级 | 改动 | 如何验证 |
|---|---|---|
| P0 | 给目标条件绑定证据出现的阶段。放罐后、合屉前独立验收并保存；倒水对比倾倒前与杯子移开后的接收杯 | 先在开发样本定位失败原因，再冻结措辞，跑未参与调试的轨迹。固定问题做阶段帧与末帧对照。逐条件报告 YES、NO、UNKNOWN 与误报 |
| P0 | 做等预算调度对照 | 固定规则、视觉模型、帧数上限和判定方式，只替换事件调度与周期调度。在开发集预先设周期，报告实际调用量和样本级配对差异 |
| P1 | 把报警评到具体事件 | 用官方帧作复核起点，人工标注首次可确认失败帧、对应尝试和是否恢复。报告事件匹配率、检测延迟、每分钟误报和系统墙钟延迟 |
| P1 | 优化历史检索的适用性 | 为先验标记动作阶段、能观测到的物理事实、可用信号、反例和验证状态。按动作与证据匹配检索。冻结条目后按任务族留出，分别比较无历史、文本匹配、阶段匹配以及等长度无关历史 |
| P2 | 评估恢复建议 | 先做人评，检查建议是否对应故障和证据、能否执行。闭环恢复成功率需要真实执行任务 |

本文使用已录制真机轨迹的因果回放。回放帧时间不能当作系统墙钟延迟。抽屉阶段记忆是单任务验证，历史消融是已见任务族上的新轨迹。恢复建议尚无闭环执行结果。

## 7. Conclusion

本工作建立了一条从任务描述、阶段检查点到因果视觉核验的诊断链路。五任务对照显示最终轨迹诊断改善。抽屉实验展示了保留遮挡前证据的价值。历史检索在固定终点下改变了过程报警，算法的早期定位和跨任务历史迁移需要独立验证。

## 图表与写作顺序

1. 图 1 画任务指令和历史 → 规划器 → 事件与取帧 → 视觉核验 → 过程报警和最终诊断。
2. 图 2 用 3253 的释放前、释放后、叠放后三张图标注证据作用及帧号。
3. 表 1 放五任务总体与分任务结果，正文交代统一判定口径的两行复算。
4. 表 2 放抽屉阶段实验和冻结后的 90 条，140 条配对复核放错误分析。
5. 表 3 放四组历史消融，正文并列呈现失败和成功轨迹上的报警。
6. 投稿前核对会议模板、页数、匿名和代码链接规则。
