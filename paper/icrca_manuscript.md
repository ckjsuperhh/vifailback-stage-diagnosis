# Phase-Aware Diagnosis of Robotic Manipulation with Executable Visual Checkpoints

**[TO COMPLETE — Author names, affiliations, and corresponding-author details. Apply the venue's anonymity requirements before submission.]**

## Abstract

Later actions in a manipulation task can obscure evidence needed to verify earlier steps. We present a phase-aware diagnosis system that uses a language model to convert a task instruction into executable visual checkpoints. Each checkpoint specifies an event, a question about a physical condition, and a set of evidence frames. A quantized Qwen3-VL-4B model evaluates each checkpoint using observations available at the time of review. The system reports process alerts separately from final task outcomes. On 250 ViFailBack trajectories spanning five tasks, the checkpoint system correctly classified 209 trajectories, compared with 84 for a fixed monitoring pipeline using the same visual model. Using terminal verdicts alone for both systems yielded 209 and 69 correct classifications, respectively. In a 50-trajectory drawer-and-stacking study, checking the lower block's placement before occlusion while retaining the original terminal stacking question increased correct classifications from 28 to 45. The frozen configuration detected 83 of 90 additional failures from the same task. In a separate 60-trajectory ablation, four ways of supplying planning memory produced identical terminal verdicts, while the frequency of process alerts varied. The results characterize where phase-specific evidence aids final diagnosis and where earlier failure localization remains difficult.

**Keywords** — Robotic manipulation, failure diagnosis, visual checkpoints, vision-language models, causal replay

## 1. Introduction

In a tabletop manipulation task, a robot may have to move a pink block from a drawer to the table and then stack a blue block on top. The camera can show the pink block's landing area after the first release. Once the second block is in place, it can be harder to judge the relation between the pink block and the table. A model that first asks about both conditions at the end of the trajectory may miss information that was visible earlier. Conversely, a gripper approaching an object provides little evidence of a failed grasp while the robot is still aligning. These examples motivate a monitor that aligns each question with the phase in which the relevant evidence can be observed.

We study diagnosis of recorded robot manipulation using a natural-language instruction, a single camera stream, and available controller signals. A language model generates checkpoints before a task is replayed. During replay, controller and visual events determine when to check a condition, and a small vision-language model answers using selected frames. An alert records a suspected procedure failure that passed visual verification. The final verdict evaluates the requested physical outcome. A trajectory can contain a verified failed attempt and still finish successfully after a retry.

We investigate three questions. **RQ1** asks how the complete checkpoint pipeline compares with the project's fixed monitoring pipeline on the same trajectories. **RQ2** asks whether a stage check can supply evidence for a final goal whose earlier condition may be obscured. **RQ3** asks how curated lessons and summaries of development logs affect the behavior of generated checks under fixed terminal rules. Our contributions are an executable checkpoint interface, an event-triggered replay implementation that can retain stage evidence for terminal acceptance, and a paired evaluation that reports terminal outcomes and process alerts separately.

## 2. Related Work

**Execution monitoring and replanning.** DoReMi uses a language model to produce execution constraints and a vision-language model to check for constraint violations during execution [1]. RePLan uses visual grounding to adapt behavior when the initial plan fails to achieve the intended goal [2]. These methods motivate checking intermediate physical conditions. Our experiments focus on event-triggered selection and retention of visual evidence during replay. A matched-budget periodic implementation is a separate comparison for future evaluation.

**Structured task plans.** ProgPrompt uses program-like descriptions of actions and objects to guide language models toward situated task plans [3]. Our planner generates monitoring rules that a replay engine can validate against an event and evidence catalogue. Checks ask about observable physical conditions such as whether an object rose with the jaws or remained at a destination after release.

**Failure diagnosis from robot observations.** ViFailBack introduces real-world manipulation trajectories, a visual question-answering benchmark, and text and visual correction guidance [4]. We use its trajectories and official outcome labels to evaluate a separate replay task. Scores in this paper measure trajectory verdicts under our selected splits. The original ViFailBack-Bench evaluates a different set of question-answering tasks.

## 3. Method

### 3.1 Problem formulation

A trajectory consists of a task instruction \(u\) and observations \(o_0,\ldots,o_T\). Each observation contains a camera frame and the available gripper and motion signals. At frame \(t\), the monitor may issue a process alert using observations through \(t\). At the end, it produces a verdict in \(\{\text{success},\text{failure},\text{uncertain}\}\). Service failures are logged separately as execution errors. Outcome labels are used to score replay outputs. Development labels can contribute to aggregate planning lessons through the history importer.

### 3.2 Checkpoint generation

Given \(u\), the supported event catalogue, and optional planning experience, the planner produces a task-level JSON plan that can be cached across episodes. Each checkpoint defines an arm, a trigger, an optional prerequisite, a delay, and an evidence-selection rule. It also provides a primary question about the expected condition, a question that checks whether the attempt occurred, a second question about the result, and a recovery suggestion. The planner's questions are written so that YES establishes the expected condition. The runtime maps permissible trigger and evidence combinations to the available observations and validates the resulting plan before execution. For example, a missed-grasp check uses a close-and-lift event and asks whether the target rose with the gripper.

### 3.3 Event-triggered visual review

The replay loop detects candidate events such as motion onset, lift after closing, jaw opening, and settled motion. These events select a review time. The model evaluates the physical outcome from camera evidence. For a check delayed after event time \(t_e\), the evidence uses only frames available when the delay expires. Depending on the rule, the input can contain a pre-action reference, an event frame, and a later view after the action. The timeline memory retains the initial frame and up to three recent event anchors. Process frames are resized to 320 × 240. Terminal reviews decode the selected frames at the source resolution.

The visual model answers YES, NO, or UNKNOWN. A candidate process alert begins with a NO to the primary question. When the remaining budget permits, the system asks whether the relevant attempt or boundary was observed and checks the outcome with a second question. An alert is issued when the attempt is confirmed and the second answer also contradicts success. A hidden outcome, an unfinished review window, or insufficient evidence can leave a check unresolved. For the dynamic configurations evaluated here, the process budget is six visual calls per trajectory, including confirmation. Terminal checks have a separate budget determined by the plan.

### 3.4 Carrying stage evidence into the final verdict

A task may require several physical conditions that are easiest to verify at different times. For the drawer-and-stacking study, we designated one generated release checkpoint as a goal condition. After the right gripper opens following a candidate lift, the checkpoint asks whether the pink block rests on the tabletop outside the drawer. The system retains the most recent candidate placement review. A later candidate placement supersedes the earlier record, and unavailable evidence leaves the placement condition unresolved. A distinct terminal check asks whether the blue block rests on the pink block. The combined verdict is success when both checks pass, failure when either condition is contradicted, and uncertain when a required result remains unresolved and no condition is contradicted. This configuration was selected for the drawer-and-stacking task. Automatic selection of persistent stage conditions across tasks remains to be evaluated.

~~~mermaid
flowchart LR
    I["Task instruction and event catalogue"] --> P["Language-model planner"]
    H["Optional development history"] --> P
    P --> C["Validated checkpoints"]
    O["Camera stream and controller signals"] --> E["Event detection and evidence selection"]
    C --> E
    E --> V["Visual question answering"]
    V --> A["Verified process alerts"]
    V --> S["Retained release evidence"]
    V --> T["Terminal checks"]
    S --> T
    T --> G["Final trajectory verdict"]
~~~

**Figure 1.** Planning uses task-level inputs and optional development history. During execution, each checkpoint uses the available observations. Retained placement evidence can contribute to the terminal verdict.

### 3.5 Planning memory

We use two forms of memory. The curated library contains 10 lessons covering issues such as insufficient lift evidence, object identity, release before occlusion, and continued gripper contact. A lexical relevance score selects up to three curated lessons for a task instruction. The second source is aggregate evidence from development logs. The importer records review outcomes and trace events. It uses recurrent signals such as unclear action boundaries, incomplete windows and exhausted budgets to select up to three predefined lessons for the planner. The balanced variant deduplicates episodes and normalizes the contribution of each task family. The history conditions in the evaluation draw from separate development logs. Runtime evidence for a current trajectory is collected independently of this planning memory.

## 4. Experimental Protocol

### 4.1 Data and splits

We use the LeRobot release of ViFailBack at revision `619791b94f61667333fe179d471051e0bca0e06f` with the high camera and controller records at 25 frames per second. The split manifests identify the original episodes, video paths and state files.

| Evaluation | Composition | Use |
|---|---|---|
| Five-task comparison | 250 trajectories, 25 successes and 25 failures per task | System-level comparison |
| Drawer-and-stacking development cohort | 50 trajectories, 25 successes and 25 failures, drawn from the 250 above | Stage-evidence case study |
| Frozen drawer-and-stacking follow-up | 90 additional failure trajectories, in batches of 25 and 65 | Same-task failure recall |
| Drawer-and-stacking audit | The same 50 and 90 trajectories combined | Paired diagnostic analysis using stored answers and supplemental checks |
| Planning-memory ablation | 60 additional trajectories from three previously studied task families, 10 successes and 10 failures per family | Paired memory ablation |

The five tasks involve transferring a marker to a plate, opening a rice cooker and placing a spoon inside, moving and stacking two blocks, transferring a Pepsi can to a plate, and transferring a cube to a basket. The three memory-ablation families involve stacking three colored cubes, placing a can in a bottom drawer, and pouring colored water into a transparent cup. The 60 evaluation episodes do not occur in the imported history logs. The drawer audit reuses earlier samples. It is a secondary analysis rather than an independent accuracy estimate.

### 4.2 Systems and controls

The fixed pipeline uses a generic process review prompt with a separate terminal criterion and can let a confirmed process alarm override the terminal verdict. The dynamic pipeline uses generated questions, event-specific evidence and terminal criteria. Its original trajectory verdict is the terminal output. Both use Qwen3-VL-4B-Instruct [5], with Q4_K_M weights and a Q8_0 multimodal projector. The five-task planner ran through a Responses-compatible API under the recorded model identifier `gpt-6.2-sol`. The 60-trajectory ablation used local Qwen3-VL-4B for planning and kept the terminal questions, visual backend and process budget fixed across conditions. The visual decoding setup uses temperature zero and a constrained answer grammar. Archived rules allow replay without regenerating API plans.

**[TO COMPLETE — Record exact llama.cpp build and execution hardware used for each reported run if required by the venue.]**

### 4.3 Metrics

Accuracy is the number of correct verdicts divided by all labeled trajectories. Failure recall counts trajectories labeled as failures that receive a failure verdict. The success-to-failure error rate measures incorrect failure verdicts on labeled successes. Coverage is the fraction that receive a success or failure verdict. Uncertain verdicts remain in the denominator of accuracy and count as missed detections when the trajectory is a failure. For process alerts, we count trajectories whose first alert occurs before the final frame, separately by outcome label. Establishing whether a particular alert matched a valid failed attempt requires event-level annotation.

## 5. Results

### 5.1 RQ1 — Five-task system comparison

| Method | Accuracy | Failure recall | Successes judged failures | Coverage | Uncertain | Early alerts on failures / successes | Visual calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed pipeline | 84/250 (33.6%) | 66/125 | 82/125 | 72.0% | 70 | 27 / 31 | 1,342 |
| Dynamic checkpoints | 209/250 (83.6%) | 119/125 | 32/125 | 98.4% | 4 | 11 / 8 | 1,483 |

**Table 1.** Results under the original verdict policy of each pipeline on the same 250 trajectories. Each alert count has a denominator of 125. Visual calls are measured across the cohort, including terminal checks.

| Task | Fixed | Dynamic |
|---|---:|---:|
| Marker transfer to plate | 16/50 | 48/50 |
| Rice cooker and spoon | 25/50 | 47/50 |
| Drawer and two-block stacking | 4/50 | 28/50 |
| Pepsi can transfer to plate | 23/50 | 46/50 |
| Cube transfer to basket | 16/50 | 40/50 |

**Table 2.** Correct verdicts per task. The initial drawer-and-stacking run is used here, so the later stage experiment does not replace any main-table result.

Under the original readouts, 132 trajectories changed from incorrect to correct and seven changed from correct to incorrect. We rescored the recorded answers with the same policy for both systems. With terminal outputs alone, the fixed and dynamic pipelines classified 69 and 209 trajectories correctly. When a recorded confirmed process alert overrode the terminal output for both, the counts were 84 and 206. These paired rescoring analyses account for the verdict policy. The systems also differ in questions, evidence selection and scheduling, which makes the result a full-pipeline comparison. The dynamic pipeline issued fewer preterminal alerts on both labeled successes and labeled failures. Final diagnosis and early localization therefore warrant separate evaluations.

### 5.2 RQ2 — Stage evidence before occlusion

| Configuration and cohort | Correct verdicts | Failure detections | Uncertain |
|---|---:|---:|---:|
| Original configuration, 50 development trajectories | 28/50 | 25/25 | 0 |
| Stage placement plus original stacking question, same 50 | 45/50 | 25/25 | 4 |
| Frozen stage configuration, 25 new failure trajectories | 23/25 | 23/25 | 2 |
| Frozen stage configuration, 65 additional failure trajectories | 60/65 | 60/65 | 4 |

**Table 3.** End-to-end replay results for drawer and two-block stacking. The stage variant also uses revised process rules. The last two rows contain only failures.

In the original cohort, 22 of 25 labeled successes received a failure verdict. The stage configuration accepted 20 of 25, rejected one and left four uncertain. In episode 3253, the opening event was registered at frame 108 and placement was reviewed at frame 122 using frames 53, 102 and 122. The model later returned YES to the stacking question at frame 356. Both pieces of evidence contributed to the successful final verdict. A separate exploratory planner run that also changed the stacking question yielded 2/50 correct and 48 uncertain verdicts. The stage result should therefore be interpreted alongside the sensitivity to question wording.

After freezing the stage configuration, we detected 83 of 90 additional failures (92.2%). Six were uncertain and one was judged successful. In a subsequent paired development audit over all 140 drawer-and-stacking trajectories, we retained the previous answers and queried two additional conditions when applicable. Comparing the beginning and end of the episode located six missed failures where the earlier placement was unresolved. Asking whether the blue block was still visibly held caught one additional miss. The audit increased correct verdicts from 128 to 135 and left the 25 successful trajectories' verdicts unchanged. These supplemental checks were selected from the observed errors.

![Four evidence frames from ViFailBack episode 3253](figures/episode-3253-evidence.jpg)

**Figure 2.** Episode 3253 in ViFailBack. In A, the pink block starts on the drawer. In B, the right gripper carries the block to the table. In C, the gripper has opened and the pink block rests separately on the tabletop. The placement check uses A–C. The terminal check uses D to evaluate the blue-on-pink relation.

### 5.3 RQ3 — Planning memory

| Planner input | Correct verdicts | Early alerts on failures | Early alerts on successes | Visual calls |
|---|---:|---:|---:|---:|
| No memory | 40/60 | 1/30 | 2/30 | 368 |
| Curated lessons | 40/60 | 2/30 | 5/30 | 333 |
| Curated lessons and original log retrieval | 40/60 | 4/30 | 4/30 | 388 |
| Curated lessons and balanced log retrieval | 40/60 | 5/30 | 7/30 | 391 |

**Table 4.** Paired memory ablation with shared terminal rules on 60 newly evaluated trajectories from three previously studied task families.

All four conditions produced identical terminal verdicts on every trajectory. Each correctly identified the 30 failures and accepted 10 of 30 successes. The conditions generated different process rules and produced different alert counts. For the three evaluated tasks, balanced and original retrieval selected the same log-derived lessons, with a change in ranking for two tasks. Under the shared terminal rules, the can-in-drawer question returned NO on all 10 successful drawer episodes, and the receiving-cup question returned NO on eight of 10 successful pouring episodes. In inspected drawer examples, the retained timeline relied heavily on late frames. The results expose a limitation of the shared terminal evidence and leave open whether the process changes improve event-level diagnosis.

## 6. Discussion and Limitations

**Evidence selection.** Attaching a question to the stage where its answer is visible can preserve information needed at the end. The drawer-and-stacking study demonstrates the implementation on one task. A controlled comparison should reuse the same physical condition, question, model and frame budget while varying when the images are taken. For placing a can in a drawer, the relevant interval is after the right gripper releases the can and before the left arm closes the drawer. For pouring, comparing the receiving cup before the attempt and after the source cup moves away can make a change in liquid level easier to judge. These variants require held-out replay after the prompts and frame rules are fixed.

**Alert evaluation.** A process alert can refer to an actual failed attempt in an ultimately successful trajectory. Likewise, a failed trajectory can trigger an alert about the wrong phase. A follow-up evaluation should match an alert to an annotated attempt and measure delay from the first frame in which the fault is observable. Causal replay ensures that a check uses frames already observed. The replay frame index and the wall-clock time at which a live system would produce the alert measure different quantities.

**History and generalization.** The current history experiment uses new episodes from familiar task families and observes identical terminal results across conditions. An evaluation of transfer should freeze the library and rule-generation protocol, hold out complete task families, and track whether retrieved lessons match the relevant action, sensor cue and evidence type. Comparing stage-based retrieval with lexical retrieval and an equal-length unrelated-history control would help identify the role of relevance. A larger library should record the counterexamples and validation scope of each lesson.

**Evaluation scope.** The five-task comparison evaluates two complete systems with different questions and evidence schedules. The drawer audit is an analysis of observed errors, and its supplemental checks require independent evaluation. All results use recorded real-robot trajectories. The system can display recovery suggestions, and their quality or impact on robot task completion remains to be measured.

## 7. Conclusion

Executable visual checkpoints connect natural-language task descriptions to time-specific observations in robot replay. In the five-task comparison, generated checkpoints improved the final verdicts over the project's fixed pipeline. In the drawer-and-stacking study, earlier placement evidence contributed to a final verdict that would otherwise depend on a partially obscured relationship. Planning memory altered process alerts under locked terminal rules while producing the same terminal verdicts. These findings identify evidence timing, question wording, and event-level verification as priorities for further evaluation.

## Data and Code Availability

The experiments use the ViFailBack LeRobot dataset [6]. The project archives the episode manifests, executable plans, compact development logs and result tables. **[TO COMPLETE — Insert the permitted anonymous or public code link according to the submission rules.]**

**[TO COMPLETE — Acknowledgments, author contributions and disclosure statements if required.]**

## References

[1] Y. Guo, Y.-J. Wang, L. Zha, and J. Chen, “DoReMi: Grounding Language Model by Detecting and Recovering from Plan-Execution Misalignment,” arXiv:2307.00329, 2023. [Paper](https://arxiv.org/abs/2307.00329)

[2] M. Skreta et al., “RePLan: Robotic Replanning with Perception and Language Models,” arXiv:2401.04157, 2024. [Paper](https://arxiv.org/abs/2401.04157)

[3] I. Singh et al., “ProgPrompt: Generating Situated Robot Task Plans using Large Language Models,” arXiv:2209.11302, 2022. [Paper](https://arxiv.org/abs/2209.11302)

[4] X. Zeng et al., “Diagnose, Correct, and Learn from Manipulation Failures via Visual Symbols,” arXiv:2512.02787, 2025. [Paper](https://arxiv.org/abs/2512.02787)

[5] S. Bai et al., “Qwen3-VL Technical Report,” arXiv:2511.21631, 2025. [Paper](https://arxiv.org/abs/2511.21631)

[6] ViFailBack project, “ViFailBack Dataset, LeRobot release.” [Dataset](https://huggingface.co/datasets/sii-rhos-ai/vifailback-dataset-lerobot)

## Draft Appendix — Reserved Results

An em dash marks a result that has no completed evaluation. Remove unused rows and this appendix from the submission version if they remain unfilled.

| Reserved comparison or evidence | Frozen control or required annotation | Results |
|---|---|---|
| Event-triggered versus periodic checks | Same visual model, questions, evidence count, verdict policy and review budget | — |
| Stage frames versus terminal frames | Same condition, question and visual budget, tested on new trajectories | — |
| Event-level diagnosis and latency | Matched attempt, first observable fault frame, false alerts per minute and wall-clock delay | — |
| History transfer to unseen task families | Family-disjoint split, frozen lesson library and equal-length unrelated-history control | — |
| Recovery quality and execution | Human-rated suggestion quality and measured closed-loop recovery success | — |
