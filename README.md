# Phase-aware diagnosis of robotic manipulation

This repository contains the experimental code and paper materials for a ViFailBack replay study. A planner generates executable visual checkpoints from task instructions and optional development experience. The replay monitor uses event signals to choose evidence frames and Qwen3-VL-4B to verify observable physical conditions.

## Paper and results

- [Manuscript and proposed improvements](paper/icrca_manuscript.md)
- [Experiment record](paper/icrca_experiment_notes.md)
- [Experiment matrix](paper/experiment_matrix.md)
- [Per-task metrics](paper/submission_results.csv)
- [Paired statistics](paper/submission_paired.json)
- [Frozen manifests and plans](paper/artifacts/)

## Run a replay

Use Python 3.13 for the recorded dependency versions. Run these commands at the repository root.

```sh
python -m pip install -r requirements.txt
python paper/fetch_split.py paper/artifacts/five50/manifest.json data/vifailback-five50 --episode 3253
python eval_streaming_split.py data/vifailback-five50 output/vifailback-five50-fixed --rules fixed --episode 3253
node serve_replay.mjs
```

The evaluator expects a local OpenAI-compatible llama.cpp vision server on port 18090. Start it with your Qwen3-VL-4B-Instruct Q4_K_M GGUF and its corresponding Q8_0 multimodal projector.

```sh
llama-server -m Qwen3VL-4B-Instruct-Q4_K_M.gguf --mmproj mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf -ngl 99 -c 4096 -np 1 --host 127.0.0.1 --port 18090
```

Open [the example replay](http://127.0.0.1:8787/output/vifailback-five50-fixed/index.html?episode=3253). To run the full fixed baseline, download the manifest without the `--episode` filter, then evaluate into a separate output folder or resume the example output directory without the evaluation filter.

For a fresh dynamic run, use the same evaluation entry point with `--rules dynamic` and a separate output directory. The historical five-task run used the planner model identifier `gpt-6.2-sol` via a Responses-compatible endpoint. Set the endpoint, model and credential environment variable through `--planner-endpoint`, `--planner-model`, `--planner-api responses` and `--planner-key-env`. A local planner can use the same llama.cpp endpoint with the default Chat Completions mode. A fresh plan can differ from the archived plan.

Replay the archived five-task plan using the following command after downloading the complete split.

```sh
python eval_streaming_split.py data/vifailback-five50 output/vifailback-five50 --frozen-plan paper/artifacts/five50/rule_plans.json --planner-api responses
```

For the stage-aware drawer example, add the stage and terminal reference options below.

```sh
python eval_streaming_split.py data/vifailback-five50 output/vifailback-placement-stage50-locked --episode 3253 --frozen-plan paper/artifacts/drawer-stage/rule_plans.json --planner-api responses --stage-goal pink_on_table --terminal-reference paper/artifacts/drawer-stage/terminal_source.json
```

For the local four-condition memory study, download the `paper60` split to `data/vifailback-paper60`, restore the compact logs with `python paper/restore_history.py`, then run `python paper_memory_ablation.py`. The compact logs provide the episode metadata and review fields used by the history importer. The experiment output contains the executable rule definitions and new answers.

Videos, telemetry, model weights and machine-local outputs are stored separately. Obtain the original data from its pinned revision and follow its terms. [ViFailBack LeRobot dataset](https://huggingface.co/datasets/sii-rhos-ai/vifailback-dataset-lerobot)
