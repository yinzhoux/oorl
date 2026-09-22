# OOO / IOE 实验结果

主指标：`eval_retrain/score`（最终剥削重训）。次要：`eval/score`（在线剥削头）。不要用探索者回报当下结论。

机器：5090 / lightyear，每作业一张卡。wandb group：`ooo-ioe`。

| 时间 | 任务 | 方法 | seed | GPU | wandb | 阶段 | `eval/score` | `eval_retrain/score` | 备注 |
|------|------|------|------|-----|-------|------|--------------|----------------------|------|
| 2026-09-23 01:03 | halfcheetah medium | IOE | 0 | 0 | [an0zbgbt](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/an0zbgbt) | offline ~18% @ 85–95 it/s | **10867**（step 175700） | — | 预训剥削头；探索头 1949。GPU0 |
| 2026-09-23 02:02 | halfcheetah medium | shared offline IQL | 0 | 1 | wandb offline `8x3sfzdn` | offline ~7k/1e6 @ 242 it/s | — | — | exploit-only；约 1 h 后写 `runs/ckpts/mujoco_halfcheetah_medium-v0_offline_s0.pt` |
| 2026-09-23 01:10 | halfcheetah medium | RND | 0 | 1 | — | 启动失败 | — | — | tyro 把 `--train.*` 绑到 `algo:iql-ooo`；已修，等待共享 ckpt 再重跑 |

还没有可比较的终值。共享 offline ckpt 尚未写出。2026-09-23 01:18 起 5090 SSH 超时，本拍没有新指标。
