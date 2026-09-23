# OOO / IOE 实验结果

主指标：`eval_retrain/score`（最终剥削重训）。次要：`eval/score`（在线剥削头）。不要用探索者回报当下结论。

机器：5090 / lightyear，每作业一张卡。wandb group：`ooo-ioe`。

| 时间 | 任务 | 方法 | seed | GPU | wandb | 阶段 | `eval/score` | `eval_retrain/score` | 备注 |
|------|------|------|------|-----|-------|------|--------------|----------------------|------|
| 2026-09-23 01:03 | halfcheetah medium | IOE 全预算 | 0 | 0 | [an0zbgbt](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/an0zbgbt) | **完成** | **15397** | **15529** | offline 也加了 IOE bonus，不是公平对照；探索头 11436；`D_on` 146M |
| 2026-09-23 02:02 | halfcheetah medium | shared offline IQL | 0 | — | wandb offline `8x3sfzdn` | **完成** | — | — | `runs/ckpts/mujoco_halfcheetah_medium-v0_offline_s0.pt` |
| 2026-09-23 03:42 | halfcheetah medium | RND from ckpt | 0 | 1 | [jdpyvouc](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/jdpyvouc) | **完成** | **15365** | **15420** | 第一份终值；探索头 11661；`D_on` 146M |
| 2026-09-23 05:03 | halfcheetah medium | IOE from ckpt | 1 | 2 | [2hfz12w7](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/2hfz12w7) | **完成** | **15313** | **15396** | 同 ckpt 公平终值；探索头 11316；`D_on` 146M |
| 2026-09-23 11:23 | halfcheetah medium | RND from ckpt | 1 | 1 | [s8snek4a](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/s8snek4a) | **完成** | **15406** | **15548** | 探索头 10413；`D_on` 146M；第二对 RND 终值 |
| 2026-09-23 16:37 | kitchen mixed | IOE from scratch | 0 | 0 | [fvtxwkpx](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/fvtxwkpx) | offline 25% | **293.2** | — | 现成 oorl venv；live eval **不是 0**（explore 121.3）；尚未 online |
| 2026-09-23 12:00 | halfcheetah medium | IOE from ckpt | 2 | 2 | [sbdvhm2z](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/sbdvhm2z) | retrain 91% | **15521** | **15447*** | 探索头 12117；`*` 重训 1.833M；`D_on` 146M |
| 2026-09-23 12:38 | halfcheetah medium | RND from ckpt | 2 | 3 | [q1f83zf6](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/q1f83zf6) | retrain 83% | **15400** | **15428*** | 探索头 11765；`*` 重训 1.667M；早先 3956 已回来；`D_on` 146M |

## 公平对照（同一份 offline 头，同一 \(B\)，同一 \(\mathcal{A}_{\mathrm{ext}}\)）

| 方法 | seed | `eval_retrain/score` |
|------|------|----------------------|
| RND | 0 | **15420** |
| IOE | 1 | **15396** |

差 24，小于重训过程中 ±300–400 的抖动。H2 在 halfcheetah medium 的 n=1 上不成立。第二对：RND s1 终值 **15548**；IOE s2 / RND s2 重训中间值 **15447** / **15428**（也打平）。全预算 IOE s0 终值 **15529**，offline 也加了 bonus，不能直接比。

kitchen mixed：不新建环境，现成 `oorl` venv 直接跑。demo 回放 live 407/358；训练作业 offline eval **293**（explore **121**），历史「online 一直 0」的环境路径已经不是 0。online 采集回报还没到。
