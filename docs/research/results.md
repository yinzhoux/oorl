# OOO / IOE 实验结果

主指标：`eval_retrain/score`（最终剥削重训）。次要：`eval/score`（在线剥削头）。不要用探索者回报当下结论。

机器：5090 / lightyear，每作业一张卡。wandb group：`ooo-ioe`。

| 时间 | 任务 | 方法 | seed | GPU | wandb | 阶段 | `eval/score` | `eval_retrain/score` | 备注 |
|------|------|------|------|-----|-------|------|--------------|----------------------|------|
| 2026-09-23 01:03 | halfcheetah medium | IOE 全预算 | 0 | 0 | [an0zbgbt](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/an0zbgbt) | retrain 86% | **15368** | **15422*** | 探索头 10972；`*` 中间值；约 22 min 终值；`D_on` 146M |
| 2026-09-23 02:02 | halfcheetah medium | shared offline IQL | 0 | — | wandb offline `8x3sfzdn` | **完成** | — | — | `runs/ckpts/mujoco_halfcheetah_medium-v0_offline_s0.pt` |
| 2026-09-23 03:42 | halfcheetah medium | RND from ckpt | 0 | 1 | [jdpyvouc](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/jdpyvouc) | **完成** | **15365** | **15420** | 第一份终值；探索头 11661；`D_on` 146M |
| 2026-09-23 05:03 | halfcheetah medium | IOE from ckpt | 1 | 2 | [2hfz12w7](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/2hfz12w7) | **完成** | **15313** | **15396** | 同 ckpt 公平终值；探索头 11316；`D_on` 146M |
| 2026-09-23 11:23 | halfcheetah medium | RND from ckpt | 1 | 1 | [s8snek4a](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/s8snek4a) | online 22% | **14080** | — | 同一份 offline ckpt；早期在线分 |
| 2026-09-23 12:00 | halfcheetah medium | IOE from ckpt | 2 | 2 | [sbdvhm2z](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/sbdvhm2z) | online 0% | — | — | 同一份 offline ckpt；刚启动 |

## 公平对照（同一份 offline 头，同一 \(B\)，同一 \(\mathcal{A}_{\mathrm{ext}}\)）

| 方法 | seed | `eval_retrain/score` |
|------|------|----------------------|
| RND | 0 | **15420** |
| IOE | 1 | **15396** |

差 24，小于重训过程中 ±300–400 的抖动。H2 在 halfcheetah medium 的 n=1 上不成立。第二对（RND s1 / IOE s2）在跑。全预算 IOE 是另一条曲线（offline 也加了 bonus）。
