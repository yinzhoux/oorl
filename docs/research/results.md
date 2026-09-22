# OOO / IOE 实验结果

主指标：`eval_retrain/score`（最终剥削重训）。次要：`eval/score`（在线剥削头）。不要用探索者回报当下结论。

机器：5090 / lightyear，每作业一张卡。wandb group：`ooo-ioe`。

| 时间 | 任务 | 方法 | seed | GPU | wandb | 阶段 | `eval/score` | `eval_retrain/score` | 备注 |
|------|------|------|------|-----|-------|------|--------------|----------------------|------|
| 2026-09-23 01:03 | halfcheetah medium | IOE | 0 | 0 | [an0zbgbt](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/an0zbgbt) | offline 22% @ 85 it/s | 7458（step 224050；175k 时曾到 10867） | — | 预训波动；探索头 2359。GPU0 |
| 2026-09-23 02:02 | halfcheetah medium | shared offline IQL | 0 | 1 | wandb offline `8x3sfzdn` | offline 9% @ 230 it/s | — | — | exploit-only；ETA ~66 min 写 ckpt |
| 2026-09-23 01:10 | halfcheetah medium | RND | 0 | 1 | — | 启动失败 | — | — | tyro 把 `--train.*` 绑到 `algo:iql-ooo`；已修，等待共享 ckpt 再重跑 |

还没有可比较的终值。共享 offline ckpt 尚未写出。2026-09-23 01:18 起 5090 SSH 超时，本拍没有新指标。
