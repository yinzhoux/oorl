# 实验协议（请你跑，结果发我）

有实验室两台 8 卡机时，按 [lab_compute.md](lab_compute.md) 把 SSH 公钥配上，我这边调度。没有算力时仍请你按下面命令跑。

下面所有命令都**不要改** \(\mathcal{A}_{\mathrm{ext}}\)（IQL 超参、`data_schedule: natural`、batch、更新次数），只改探索奖励。

主指标（越高越好）：

- `eval_retrain/score`：最终离线重训后的剥削策略（OOO 的正式输出）
- `eval/score`：在线阶段并行剥削头（次要，但应一起看）

不要用 `eval_explore/score` 或 `rollout/episode_return` 当成功标准。

建议 `wandb.group`：`ooo-ioe`，run name 里写清 `bonus` 和 `seed`。启动脚本会传 `--train.seed`。

共享 offline 初始化（加快对照，不改 \(\mathcal{A}_{\mathrm{ext}}\)）：

```bash
# 只训剥削头，拷到探索头，存 ckpt，退出
CUDA_VISIBLE_DEVICES=1 ./scripts/launch_ooo_job.sh --pretrain-only --seed 0

# 之后 IOE / RND 跳过 1e6 offline
CUDA_VISIBLE_DEVICES=1 ./scripts/launch_ooo_job.sh --bonus rnd --seed 0 \
  --load-offline-ckpt runs/ckpts/mujoco_halfcheetah_medium-v0_offline_s0.pt
```

`eval_retrain` 仍从零重训；ckpt 只省采集前的 IQL 预热。

---

## A. 冒烟（先确认能跑）

```bash
python main_offline2online2offline.py \
  --algo iql-ooo --task mujoco/halfcheetah/medium-v0 \
  --algo.explore-bonus ioe \
  --train.offline-updates 2000 \
  --train.online-frames 2000 \
  --train.eval-freq 2000 \
  --wandb.mode offline
```

应正常结束，日志里有 `explore/train/ioe_pi_mean`。若这里就炸，把 traceback 发我。

采集时请顺手存 \(D_{\mathrm{on}}\)（后面 H3 用，几乎不占训练时间）：

```bash
--train.save-online-buffer runs/hc_ioe_seed0.npz
```

---

## B. 主比较（需要可观结果）

任务先跑这两个（仓库已有 yaml 与离线基线）：

1. `mujoco/halfcheetah/medium-v0`
2. `D4RL/kitchen/mixed-v2`

每个任务 × 每个方法 × **至少 3 个 seed**（0, 1, 2）。全预算与现有 OOO 配置一致：`offline_updates=1e6`，`online_frames=1e6`。

| 方法 | 命令要点 |
|------|----------|
| RND（OOO 原文基线） | `--algo iql-ooo --task <task>`（默认 `explore_bonus=rnd`） |
| 任务奖励探索 | 同上，加 `--algo.intrinsic-scale 0` |
| **IOE（主方法）** | `--algo.explore-bonus ioe` |
| IOE+覆盖（消融） | `--algo.explore-bonus ioe_rnd` |
| IOE+\(I_Q\)（消融） | `--algo.explore-bonus ioe --algo.ioe-q-coef 1` |
| IOE+握住（厨房） | `--bonus ioe_hold`（yaml `D4RL_kitchen_mixed-v2_ioe_hold.yaml`；线上 \(\tau=\)`hold_streak`；不改 \(\mathcal{A}_{\mathrm{ext}}\)） |

例子：

```bash
# RND
python main_offline2online2offline.py --algo iql-ooo --task mujoco/halfcheetah/medium-v0

# IOE
python main_offline2online2offline.py --algo iql-ooo --task mujoco/halfcheetah/medium-v0 \
  --algo.explore-bonus ioe --wandb.group ooo-ioe

# kitchen — 5090 用现成 oorl venv 直接跑，不要新建环境
python scripts/diagnose_kitchen_reward.py --task D4RL/kitchen/mixed-v2 --episodes 5
python main_offline2online2offline.py --algo iql-ooo --task D4RL/kitchen/mixed-v2 \
  --algo.explore-bonus ioe --wandb.group ooo-ioe
```

也可用现成 yaml：

- `configs/ooo/iql-ooo/mujoco_halfcheetah_medium-v0_ioe.yaml`
- `configs/ooo/iql-ooo/D4RL_kitchen_mixed-v2_ioe.yaml`

```bash
python main_offline2online2offline.py --config configs/ooo/iql-ooo/mujoco_halfcheetah_medium-v0_ioe.yaml
```

---

## C. 请回传的内容

对每个 run：

1. wandb id / 本地 log 路径
2. 最终 `eval_retrain/score`、`eval/score`、`eval_explore/score`（mean ± 若你有多次 eval）
3. seed、任务、`explore_bonus`、`intrinsic_scale`、`ioe_q_coef`
4. 若方便：在线阶段 `explore/train/ioe_pi_mean` 与 `explore/train/ioe_pos_rate` 的曲线

有这些我就能判断 H2/H4，并决定下一轮是改公式、加机制实验（H3），还是换任务。

---

## D. H3（有 B 的 npz 之后再跑）

同一 \(\mathcal{A}_{\mathrm{ext}}\)、同一 \(T\)，只换 \(D_{\mathrm{on}}\)：

```bash
CUDA_VISIBLE_DEVICES=0 ./scripts/launch_ooo_retrain.sh \
  --buffer runs/buffers/mujoco_halfcheetah_medium-v0_ioe_seed1.npz \
  --retrain-updates 2000000

CUDA_VISIBLE_DEVICES=3 ./scripts/launch_ooo_retrain.sh \
  --buffer runs/buffers/mujoco_halfcheetah_medium-v0_rnd_seed0.npz \
  --retrain-updates 2000000
```

halfcheetah medium 第一对的 in-loop `eval_retrain` 已经是同一 \(\mathcal{A}_{\mathrm{ext}}\) 换 \(D_{\mathrm{on}}\)（RND 15420 vs IOE 15396）。独立 H3 脚本是复现，不是新比较。

`retrain-updates` 必须两边相同。默认 OOO 全预算大约是 `offline_updates + online_frames`（`rev_utd=1` 时为 2e6）。只比 `eval_retrain/score`。

---

## E. 先不要做

- 不要为了抬探索者回报去改 IQL 的 \(\beta,\tau\) 或 `data_schedule`
- 不要在主表里混进“换了剥削算法”的 run
- 全预算没跑完之前，不必上 AntMaze / Adroit
