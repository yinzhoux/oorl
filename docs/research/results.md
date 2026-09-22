# OOO / IOE 实验结果

主指标：`eval_retrain/score`（最终剥削重训）。次要：`eval/score`（在线剥削头）。不要用探索者回报当下结论。

机器：5090 / lightyear，每作业一张卡。wandb group：`ooo-ioe`。

| 时间 | 任务 | 方法 | seed | GPU | wandb | 阶段 | `eval/score` | `eval_retrain/score` | 备注 |
|------|------|------|------|-----|-------|------|--------------|----------------------|------|
| 2026-09-23 01:03 | halfcheetah medium | IOE | 0 | 0 | [an0zbgbt](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/an0zbgbt) | offline 62% @ ~100 it/s | **15424**（step 539500） | — | 全预算预训中；探索头 8927。GPU0 |
| 2026-09-23 02:02 | halfcheetah medium | shared offline IQL | 0 | 1 | wandb offline `8x3sfzdn` | **完成** 1e6 / 99 min | — | — | `runs/ckpts/mujoco_halfcheetah_medium-v0_offline_s0.pt`（13.3 MB） |
| 2026-09-23 03:42 | halfcheetah medium | RND | 0 | 1 | [jdpyvouc](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/jdpyvouc) | online（跳过 offline） | — | — | `--load-offline-ckpt` 共享头；~106 it/s |

还没有可比较的终值。共享 offline ckpt 大约 30 分钟后写出，之后再上 RND。
