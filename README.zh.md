# KDD Cup 2026 DataAgent-Bench

[English](README.md) | 中文

基于[官方 DataAgent-Bench starter kit](https://github.com/HKUSTDial/kddcup2026-data-agents-starter-kit)的个人参赛代码与复盘。比赛阶段已结束，仓库保留实现过程和经验，暂不继续开发。文档于 2026-12-03 整理收尾。

## 做了什么

根据自然语言问题，处理 CSV、JSON、SQLite 和文本文档，最后输出可评分的答案表格。

仓库里保留了两套实现。**当前命令行入口选择“规则分类器 + 专用求解器”**：先判断数据类型，再分给 SQL、pandas 或文档处理路径。ReAct 实现也在代码中，属于另一套实验，不是当前 CLI 实际选择的路径。

```text
entrypoint.sh → dabench run-benchmark
                         ↓
                     任务分类器
                         ↓
              SQL / pandas / 文档求解器
                         ↓
             prediction.csv + trace.json
```

## 从哪里看

| 文档 | 内容 |
|---|---|
| [项目总结](PROJECT_SUMMARY.md) | 最终实现范围、代码入口和结果材料 |
| [比赛复盘](LEARNINGS.md) | 当时尝试过的方法及经验 |
| [ReAct 分析](REACT_ANALYSIS.md) | 另一套实现的设计和局限 |
| [原 starter kit 使用参考](STARTER_KIT.zh.md) | 保留的安装、配置和命令说明 |

## 结果记录

旧复盘记录了使用 Qwen3.5-35B、通过 SiliconFlow 在**公开 demo 集上约 32/50** 的结果。当前版本没有随仓库保存对应的逐题输出或官方成绩记录，因此这里保留为历史记录，不作为已核验的正式比赛成绩或排名，也不能可靠归到某一套架构上。

仓库保存了代码和复盘，没有完整的数据集、运行产物，以及与该成绩一一对应的配置记录。本次整理没有重新跑比赛。

## 代码入口

| 路径 | 用途 |
|---|---|
| [cli.py](src/data_agent_baseline/cli.py) | 命令入口，两处运行命令均选择 `use_xyma=True` |
| [runner.py](src/data_agent_baseline/run/runner.py) | 任务运行、超时处理和结果保存 |
| [solvers](src/data_agent_baseline/solvers/) | 分类器及 SQL、pandas、文档求解器 |
| [agents](src/data_agent_baseline/agents/) | ReAct、提示词和模型适配 |
| [eval_xyma.py](eval_xyma.py) | 运行专用求解器并评分 |
| [run_incremental.py](run_incremental.py) | 重跑选定任务，与已有结果比较 |
| [score_run.py](score_run.py) | 只给已有预测打分，不重新推理 |

代码保持原样。模型生成的 Python 会在本机子进程执行，工作目录并不提供安全隔离；保留的运行说明适用于受控本地研究，不代表可直接开放成公共服务。

原许可保留在 [LICENSE](LICENSE)。
