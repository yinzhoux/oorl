# OOO / IOE 实验结果

主指标：`eval_retrain/score`（最终剥削重训）。次要：`eval/score`（在线剥削头）。不要用探索者回报当下结论。

机器：5090 / lightyear，每作业一张卡。wandb group：`ooo-ioe`。

| 时间 | 任务 | 方法 | seed | GPU | wandb | 阶段 | `eval/score` | `eval_retrain/score` | 备注 |
|------|------|------|------|-----|-------|------|--------------|----------------------|------|
| 2026-09-23 01:03 | halfcheetah medium | IOE 全预算 | 0 | 0 | [an0zbgbt](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/an0zbgbt) | **完成** | **15397** | **15529** | offline 也加了 IOE bonus，不是公平对照；探索头 11436；`D_on` 146M |
| 2026-09-23 02:02 | halfcheetah medium | shared offline IQL | 0 | — | wandb offline `8x3sfzdn` | **完成** | — | — | `runs/ckpts/mujoco_halfcheetah_medium-v0_offline_s0.pt` |
| 2026-09-23 03:42 | halfcheetah medium | RND from ckpt | 0 | 1 | [jdpyvouc](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/jdpyvouc) | **完成** | **15365** | **15420** | 第一份终值；探索头 11661；`D_on` 146M |
| 2026-09-23 05:03 | halfcheetah medium | IOE from ckpt | 1 | 2 | [2hfz12w7](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/2hfz12w7) | **完成** | **15313** | **15396** | 同 ckpt 公平终值；探索头 11316；`D_on` 146M |
| 2026-09-23 11:23 | halfcheetah medium | RND from ckpt | 1 | 1 | [s8snek4a](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/s8snek4a) | retrain 70% | **15385** | **15388*** | 探索头 11473；`*` 上一轮中间值，summary 尚未落盘；`D_on` 146M |
| 2026-09-23 12:00 | halfcheetah medium | IOE from ckpt | 2 | 2 | [sbdvhm2z](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/sbdvhm2z) | retrain 31% | **15521** | **15077*** | 探索头 12117；`*` 上一轮中间值；`D_on` 146M |
| 2026-09-23 12:38 | halfcheetah medium | RND from ckpt | 2 | 3 | [q1f83zf6](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/q1f83zf6) | retrain 20% | **15400** | **3956*** | 探索头 11765；`*` 极早期低谷，仍在爬；`D_on` 146M |

## 公平对照（同一份 offline 头，同一 \(B\)，同一 \(\mathcal{A}_{\mathrm{ext}}\)）

| 方法 | seed | `eval_retrain/score` |
|------|------|----------------------|
| RND | 0 | **15420** |
| IOE | 1 | **15396** |

差 24，小于重训过程中 ±300–400 的抖动。H2 在 halfcheetah medium 的 n=1 上不成立。第二对（RND s1 / IOE s2）和第三颗 RND s2 在最终重训（约 70% / 31% / 20%）。全预算 IOE s0 终值 **15529**，但 offline 阶段也加了 IOE bonus，不能跟上面两行直接比。

kitchen mixed 还不能当 IOE/RND 任务：历史 online return 恒 0 是环境恢复问题，不是探索方法问题。`recover_environment()` 一旦丢掉 Minari kwargs，`FrankaKitchen-v1` 退回稀疏 one-shot（没做完子任务就每步 0）。代码已强制 `remove_task_when_completed=False` 并用 `kitchen.py` 按目标重算持续奖励。5090 共用 venv 仍缺 `gymnasium-robotics`，且 mujoco 是 **3.11**（数据约 3.2.x）。未做隔离栈上的 replay 验证之前不起 kitchen 训练。
