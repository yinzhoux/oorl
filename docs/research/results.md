# OOO / IOE 实验结果

主指标：`eval_retrain/score`（最终剥削重训）。次要：`eval/score`（在线剥削头）。不要用探索者回报当下结论。

机器：5090 / lightyear，每作业一张卡。wandb group：`ooo-ioe`。

| 时间 | 任务 | 方法 | seed | GPU | wandb | 阶段 | `eval/score` | `eval_retrain/score` | 备注 |
|------|------|------|------|-----|-------|------|--------------|----------------------|------|
| 2026-09-23 01:03 | halfcheetah medium | IOE 全预算 | 0 | 0 | [an0zbgbt](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/an0zbgbt) | **完成** | **15397** | **15529** | offline 也加了 IOE bonus，不是公平对照；探索头 11436；`D_on` 146M |
| 2026-09-23 02:02 | halfcheetah medium | shared offline IQL | 0 | — | wandb offline `8x3sfzdn` | **完成** | — | — | `runs/ckpts/mujoco_halfcheetah_medium-v0_offline_s0.pt` |
| 2026-09-23 03:42 | halfcheetah medium | RND from ckpt | 0 | 1 | [jdpyvouc](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/jdpyvouc) | **完成** | **15365** | **15420** | 第一份终值；探索头 11661；`D_on` 146M |
| 2026-09-23 05:03 | halfcheetah medium | IOE from ckpt | 1 | 2 | [2hfz12w7](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/2hfz12w7) | **完成** | **15313** | **15396** | 同 ckpt 公平终值；探索头 11316；`D_on` 146M |
| 2026-09-23 11:23 | halfcheetah medium | RND from ckpt | 1 | 1 | [s8snek4a](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/s8snek4a) | **完成** | **15406** | **15548** | 探索头 10413；`D_on` 146M |
| 2026-09-23 12:00 | halfcheetah medium | IOE from ckpt | 2 | 2 | [sbdvhm2z](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/sbdvhm2z) | **完成** | **15484** | **15402** | 探索头 12611；`D_on` 146M |
| 2026-09-23 12:38 | halfcheetah medium | RND from ckpt | 2 | 3 | [q1f83zf6](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/q1f83zf6) | **完成** | **15299** | **15537** | 探索头 12025；`D_on` 146M |
| 2026-09-23 16:37 | kitchen mixed | IOE from scratch | 0 | 0 | [fvtxwkpx](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/fvtxwkpx) | **online 24%** | **0*** | — | rollout 窗口 **13/500 非 0**（最高 749）；IOE 统计仍 NaN |
| 2026-09-23 17:49 | kitchen mixed | shared offline IQL | 0 | 1 | wandb offline `nsj2itdb` | **完成** | — | — | `runs/ckpts/D4RL_kitchen_mixed-v2_offline_s0.pt`（14M） |
| 2026-09-23 19:15 | kitchen mixed | RND from ckpt | 0 | 1 | [n3tujtnd](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/n3tujtnd) | **online 34%** | **0*** | — | 加载 eval 582 后 34 次 eval 为 0。rollout 窗口 **3/500 非 0**（最高 751） |
| 2026-09-23 19:53 | kitchen mixed | IOE from ckpt | 1 | 2 | [mw46td1c](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/mw46td1c) | 作废 | — | — | 7 min 即 IOE NaN，已停 |
| 2026-09-23 20:03 | kitchen mixed | IOE from ckpt | 1 | 2 | [fncvei39](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/fncvei39) | **online 8%** | **0*** | — | 加载 eval 732；bonus=0、nonfinite_rate=0；`ioe_pi_mean` 日志仍 NaN。rollout **1/177 非 0**（407） |

## 公平对照（同一份 offline 头，同一 \(B\)，同一 \(\mathcal{A}_{\mathrm{ext}}\)）

| 方法 | seed | `eval_retrain/score` | `eval/score` | 探索头 |
|------|------|----------------------|--------------|--------|
| RND | 0 | **15420** | 15365 | 11661 |
| IOE | 1 | **15396** | 15313 | 11316 |
| RND | 1 | **15548** | 15406 | 10413 |
| IOE | 2 | **15402** | 15484 | 12611 |
| RND | 2 | **15537** | 15299 | 12025 |

from-ckpt 均值：RND n=3 为 **15502**，IOE n=2 为 **15399**（Δ103）。seed 间 RND 本身就有 128 的跨度。H2 在 halfcheetah medium 上不成立。探索头 10–13k，剥削重训 15.3–15.5k，H4 成立。全预算 IOE s0 **15529** 不能直接比。

kitchen mixed：不新建环境。online 不是恒 0，但非零越来越稀（RND 窗口 3/500，IOE-scratch 13/500，公平 IOE 1/177）。`fncvei39` 的 sanitizer 生效：`ioe_bonus_mean=0`、`nonfinite_rate=0`，探索头不再吃 NaN；但 bonus 恒 0 等于没加 IOE，`ioe_pi_mean` 日志仍 NaN（\(0\times\infty\)）。RND/IOE 加载后 eval 都掉到 0，不是 IOE 独有。主指标仍等 `eval_retrain`。
