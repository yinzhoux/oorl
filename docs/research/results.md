# OOO / IOE 实验结果

主指标：`eval_retrain/score`（最终剥削重训）。次要：`eval/score`（在线剥削头）。不要用探索者回报当下结论。

机器：5090 / lightyear，每作业一张卡。wandb group：`ooo-ioe`。

| 时间 | 任务 | 方法 | seed | GPU | wandb | 阶段 | `eval/score` | `eval_retrain/score` | 备注 |
|------|------|------|------|-----|-------|------|--------------|----------------------|------|
| 2026-09-23 01:03 | halfcheetah medium | IOE 全预算 | 0 | 0 | [an0zbgbt](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/an0zbgbt) | online 97% | **15316** | — | 探索头 12463；约 5 min 后 retrain |
| 2026-09-23 02:02 | halfcheetah medium | shared offline IQL | 0 | — | wandb offline `8x3sfzdn` | **完成** | — | — | `runs/ckpts/mujoco_halfcheetah_medium-v0_offline_s0.pt` |
| 2026-09-23 03:42 | halfcheetah medium | RND from ckpt | 0 | 1 | [jdpyvouc](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/jdpyvouc) | retrain 52% | **15309** | **15265*** | 探索头 11035；`*` 中间值；`D_on` 146M |
| 2026-09-23 05:03 | halfcheetah medium | IOE from ckpt | 1 | 2 | [2hfz12w7](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/2hfz12w7) | retrain 25% | **15355** | **13985*** | 探索头 11565；`*` 中间值，从 15032 回落；`D_on` 146M |

还没有 `eval_retrain` 终值。公平对照两边都在重训：RND@40% = 15189，IOE@13% = 15032。早期同预算点 IOE@263k 已 15032，而 RND@282k 当时只有 11050，待 IOE 到 40% 再比。GPU0 全预算 IOE 是另一条曲线（offline 阶段也加了 IOE bonus）。
