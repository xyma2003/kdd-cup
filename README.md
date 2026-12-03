# KDD Cup 2026 DataAgent-Bench

English | [中文](README.zh.md)

Personal competition code and notes, built on the [official DataAgent-Bench starter kit](https://github.com/HKUSTDial/kddcup2026-data-agents-starter-kit). Competition work has ended; this repository is retained as a record of the implementation and lessons learned. Documentation closed out on 2026-12-03.

## What is here

The task is to answer questions over CSV, JSON, SQLite and text files, then produce an answer table for evaluation.

Two implementations coexist. The current CLI explicitly sets `use_xyma=True` and selects the rule classifier plus dedicated SQL, pandas and document solvers. ReAct code is also present as an alternative experiment; it is not the current CLI route.

```text
entrypoint.sh → dabench run-benchmark
                         ↓
                   task classifier
                         ↓
          SQL / pandas / document solver
                         ↓
             prediction.csv + trace.json
```

## Reading the project

| Document | Contents |
|---|---|
| [Project summary](PROJECT_SUMMARY.md) | Final scope, source map and result provenance, in Chinese |
| [Competition retrospective](LEARNINGS.md) | Historical experiments and lessons |
| [ReAct notes](REACT_ANALYSIS.md) | Alternative design and its limitations |
| [Starter-kit reference](STARTER_KIT.md) | Retained setup, configuration and command reference |

## Results and limits

The historical notes report approximately **32/50 on the public demo set**, using Qwen3.5-35B via SiliconFlow. The matching per-task outputs and official score record are not included in this snapshot. This is a historical note, not a verified final competition score or ranking, and it cannot be attributed reliably to either implementation from the available files alone.

This repository contains code and notes, not a complete reproduction bundle. Dataset files, local run artifacts and the exact configuration tied to that result are not bundled. No new benchmark was run for this documentation closeout.

## Code map

| Path | Role |
|---|---|
| [cli.py](src/data_agent_baseline/cli.py) | CLI commands and implementation selection |
| [runner.py](src/data_agent_baseline/run/runner.py) | Task execution, timeout handling and output files |
| [solvers](src/data_agent_baseline/solvers/) | Classifier and dedicated solvers |
| [agents](src/data_agent_baseline/agents/) | ReAct, prompts and model adapter |
| [eval_xyma.py](eval_xyma.py) | Run and score dedicated solvers |
| [run_incremental.py](run_incremental.py) | Rerun selected tasks and compare with an existing run |
| [score_run.py](score_run.py) | Score existing predictions without new model inference |

The code remains unchanged. Generated Python runs in a local subprocess; the working directory is not a security sandbox. The retained execution reference is for controlled local research, not a public code-execution service.

Original licensing is retained in [LICENSE](LICENSE).
