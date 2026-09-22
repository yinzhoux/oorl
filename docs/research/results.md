# OOO / IOE 实验结果

主指标：`eval_retrain/score`（最终剥削重训）。次要：`eval/score`（在线剥削头）。不要用探索者回报当下结论。

机器：5090 / lightyear，每作业一张卡。wandb group：`ooo-ioe`。

| 时间 | 任务 | 方法 | seed | GPU | wandb | 阶段 | `eval/score` | `eval_retrain/score` | 备注 |
|------|------|------|------|-----|-------|------|--------------|----------------------|------|
| 2026-09-23 01:03 | halfcheetah medium | IOE | 0 | 0 | [an0zbgbt](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/an0zbgbt) | offline pretrain | — | — | 全预算刚起步；日志 `runs/logs/mujoco_halfcheetah_medium-v0_ioe_seed0.log` |

还没有可比较的终值。下一行应是同一任务的 RND seed 0。
