# 研究笔记

## 2026-09-22  第 1 轮

### 问题

OOO 把采集和评估解耦之后，\(\pi_{\mathrm{exp}}\) 应该优化什么？目标写在 `docs/ooo_exploration_objective.md`：最大化 \(\mathbb{E}[J(\mathcal{A}_{\mathrm{ext}}(D_{\mathrm{off}}\cup D_{\mathrm{on}}))]\)。仓库里的 `iql-ooo` 用的是 OOO 论文的 RND，与该双层目标没有一阶对应。

### 文献（本轮）

- Sobol Mark et al. 2023, *OOO*：框架本身；探索 = RND。
- Hampel 1974 / Koh & Liang 2017：影响函数。
- Pruthi et al. 2020 TracIn；Hu et al. 2025 *Snapshot of Influence*：用 \(\langle\nabla f,\nabla\ell\rangle\) 做 RL 数据归因，但他们做的是**过滤**，不是解耦采集。
- 试验设计 / active offline RL：多是覆盖或不确定性，不是“对固定 \(\mathcal{A}_{\mathrm{ext}}\) 的影响”。

### 方法决定

主方法 **IOE**：IQL+AWR 下对 \(f=Q(s,\mu(s))\) 的闭式一阶影响

\[
I_\pi=w(s,a)\,(a-\mu)\cdot\nabla_a Q(s,\mu).
\]

只加在探索头上。默认不加 \(I_Q\)、不加 RND。CPU 单测覆盖 H1（排序、符号、top-half 更新）。

### 代码

- `algos/modules/influence.py`
- `algos/ooo_iql.py`：`explore_bonus ∈ {rnd, ioe, ioe_rnd}`
- `tests/test_influence_ioe.py`
- 协议：`docs/research/experiment_protocol.md`

### 下一步

1. 等你跑协议 B，回传 `eval_retrain/score`。
2. 若 H1 单测有缺口，先修代理再请你重跑。
3. 有主指标后再做 H3（交换 buffer）以证明增益来自数据而非剥削器被改。

### 阻塞

全预算 D4RL / MuJoCo 需要你的机器。没有实验结果之前，不宣称方法有效。

## 2026-09-22  第 2 轮

### 状态

队列里没有新消息，也没有回传的 `eval_retrain` 数字。不改主公式，不空转。

### 本轮做了什么

1. **H1 加强**：单点 \(I_\pi\) 对一步 AWR 的有限差分 \(\Delta Q(s,\mu)\) 做 Spearman；写进单测。
2. **H3 基建**：`Buffer.save_npz` / `load_npz`；OOO 主循环 `--train.save-online-buffer`；`main_ooo_retrain.py` 用同一 \(\mathcal{A}_{\mathrm{ext}}\) 只重训剥削头。这样以后增益可以跟数据走，而不是跟探索器实现绑死。
3. 最终重训抽到 `ooo_retrain.py`，避免两条入口漂移。

### 下一步

仍等协议 B 的数字。若你跑采集，请加上 `--train.save-online-buffer`。有 npz 之后我可以让你只跑 H3 重训，不必重采。

## 2026-09-22  算力

只用 5090（`xubotian@113.96.35.213:2223`）。env 为 `source ~/zhoujianxun/env_set.sh oorl`。rbt149 校园网直连超时，已放弃。

曾在未设 `CUDA_VISIBLE_DEVICES` 时 `import torch`，远程 SSH 随后超时。之后：**每作业只绑一张空闲卡**；启动脚本无单卡变量则拒绝运行。5090 恢复后再冒烟。

## 2026-09-23  第 3 轮（自跑）

用户改成：自己跑实验、看结果、做分析，不要问。5090 上已有 IOE halfcheetah medium seed0（tmux `oorl-ioe-gpu0`，GPU0，wandb `an0zbgbt`）。

本轮：

1. 确认 IOE 健康：约 2% offline pretrain，~100 it/s，GPU0 约 1.1 GiB / 23%，机温正常。
2. 启动脚本限制 `TORCHINDUCTOR_COMPILE_THREADS=2`（默认会拉满 32 个 compile worker）。
3. 训练入口加 `--train.seed`，wandb run name 写成 `{bonus}_s{seed}`。
4. 在确认 GPU1 空闲后起 RND seed0 对照（一张卡）。
5. 主指标还没到 `eval_retrain`；offline 约 2.7 h，全程大约十几个小时。

没有终值之前不下 H2 结论。

## 2026-09-23  第 4 轮

用户：存 offline ckpt 加快实验；自己接着做。

1. RND seed0 没起来：`algo:iql-ooo` 写在 `--train.*` 前面，tyro 把父级参数绑到子命令上。已改成优先走 `*_rnd.yaml`，子命令只放在父级参数后面。
2. IOE seed0 在 ~47k / 1e6 时掉到 2.3 s/it，GPU0 利用率 0%。当时整机 `bi` 约 3e6 块/秒、有 swap，进程在 futex。先不杀、不加第二份全预算。
3. 加了可复用 offline ckpt：`update_exploit_only` → 拷到 explore → `runs/ckpts/*.pt`。后续 IOE/RND 用 `--load-offline-ckpt` 直接进 online。`eval_retrain` 仍从零训，A_ext 不变。
4. GPU4/6/7 仍被别人占着（GPU7 约 11526 MiB），不碰。

下一步：I/O 缓和后在空闲卡跑 `--pretrain-only`；ckpt 出来再拉 RND / 多 seed。

## 2026-09-23  第 5 轮（迟到的旧 timer）

旧 `loop-ooo-explore` 提示还写着“不要自己开全预算”，已被用户后来的指令覆盖。本拍只做巡检。

`xubotian@113.96.35.213:2223` 连续三次 banner/连接超时（约 15s、20s、25s）。不再重试，避免在磁盘已经很高的时候把 SSH 打满。上一拍 IOE 还在 GPU0、约 47.5k/1e6；这一拍看不到新数字，也没有启动 `--pretrain-only`。

新循环已是 20 min（`sub_bf787922-beb0-4a25-b4bc-6044508398bb`），提示按用户要求自跑实验。下一拍若 SSH 恢复且 I/O 正常，再在 1/2/3/5 上跑共享 offline ckpt。

## 2026-09-23  第 6 轮

SSH 恢复。IOE seed0 仍在 GPU0 / tmux `oorl-ioe-gpu0`，进程 36 min，无 traceback。

- 进度：offline `136830/1000000`（14%），约 48 it/s，ETA ~5 h
- wandb `an0zbgbt`：`_step=136750`，`phase=0`
- **`eval/score`（剥削）= 6213.2**
- **`eval_explore/score` = 2133.0**
- 这是 D_off 预训中的平行头，还不是 `eval_retrain`

整机仍不空：load 24.5，`bi` ~2.1e6 块/秒，wa 11%。GPU1/2/3/5 显存空，但磁盘没缓，**不开** `--pretrain-only`。4/6/7 仍被占。无 ckpt。

## 2026-09-23  第 7 轮

磁盘已静（`bi=0`, `wa=0`），IOE 回到 ~95 it/s。

- IOE：`174530–180110/1e6`（17–18%），GPU0 24%
- wandb step 175700：**`eval/score` = 10867**（预训剥削头，比 14% 时的 6213 升了）；`eval_explore` = 1949
- 在 GPU1 起 `--pretrain-only`，tyro 不吃 `False`/`True`，要 `--train.no-offline-bonus` / `--train.stop-after-offline`。已修并重拉。

4/6/7 未碰。ckpt 写出前不跑 RND。

## 2026-09-23  第 8 轮

两份作业都健康，磁盘 `bi=0`。load 5 min 仍高（~97），不加第三卡。

- IOE GPU0：`223800/1e6`（22%），~85 it/s。wandb step 224050：`eval/score` **7458**（比 175k 时的 10867 回落，预训波动），`eval_explore` 2359。
- 共享 pretrain GPU1：`89999/1e6`（9%），~230 it/s，ETA ~66 min。`runs/ckpts/` 仍空。
- 无 ckpt，不上 RND。4/6/7 不碰。

## 2026-09-23  第 9 轮

两份仍健康，磁盘安静。ckpt 未齐，不加第三卡。

- IOE GPU0：`316253/1e6`（32%），~93 it/s，ETA ~2 h。step 315950：`eval/score` **12443**（新高），`eval_explore` 6076。
- 共享 pretrain GPU1：`309082/1e6`（31%），~257 it/s，ETA ~45 min。ckpt 目录仍空。
- 4/6/7 不碰。

## 2026-09-23  第 10 轮

load 已落到 9.6/16/30，磁盘安静。ckpt 未齐，仍不加第三卡。

- IOE GPU0：`424844/1e6`（42%），~92 it/s，ETA ~1 h 44 min。step 425250：`eval/score` **15288**，`eval_explore` 9333。
- 共享 pretrain GPU1：`568545/1e6`（57%），~235 it/s，ETA ~31 min。ckpt 仍空。
- 4/6/7 不碰。

## 2026-09-23  第 11 轮

共享 offline ckpt 已写出：`runs/ckpts/mujoco_halfcheetah_medium-v0_offline_s0.pt`（13.3 MB，预训 1e6 / 99 min）。

- IOE GPU0：`616595/1e6`（62%），~128 it/s。wandb step 539500：`eval/score` **15424**，`eval_explore` 8927。
- RND GPU1：从该 ckpt **跳过 offline**，已在 online（wandb `jdpyvouc`），起步 ~106 it/s。
- load 从尖峰回落。4/6/7 不碰。主指标仍要等两边的 `eval_retrain`。

## 2026-09-23  第 12 轮

SSH 恢复。三份作业都健康，磁盘安静。用 seed 1 起同 ckpt 的 IOE，避免覆盖 GPU0 的 seed0 日志。

- 全预算 IOE s0 / GPU0：offline **77%**，`eval/score` **15316**（预训平台），探索头 9026。wandb `an0zbgbt`。
- RND s0 from ckpt / GPU1：online **16%**，`eval/score` **15405**，探索头 8938。wandb `jdpyvouc`。
- IOE s1 from ckpt / GPU2：已跳过 offline 进入 online（wandb `2hfz12w7`），~115 it/s。头来自 s0 ckpt，online RNG 为 seed 1。
- 4/6/7 不碰。仍无 `eval_retrain`。

## 2026-09-23  第 13 轮

三份作业都活着。整机 load **248/183/107**，GPU4 虽空着也不再开新作业。

- 全预算 IOE s0 / GPU0：offline **89%**，ETA ~18 min。`eval/score` 15343，探索 9041。
- RND s0 from ckpt / GPU1：online **28%**。`eval/score` 15252，探索 9100。
- IOE s1 from ckpt / GPU2：online **11%**。`eval/score` 15459，探索 6872。
- 在线剥削头仍在 ~15.2–15.5k，差别小于波动。探索头 IOE 更低（符合 H4 预期，不是主指标）。无 `eval_retrain`。

## 2026-09-23  第 14 轮

全预算 IOE s0 已进入 **online**。三份都在 phase 1。磁盘再次暴读（`bi` ~2.2e6，wa 19%），速度掉到 1–5 it/s，GPU 利用率 0%。不杀作业、不加卡，等 I/O 过去。

- IOE 全预算 s0：online 4%，`eval/score` **15311**，探索 9183。
- RND from ckpt s0：online 44%，`eval/score` **15423**，探索 11568。
- IOE from ckpt s1：online 26%，`eval/score` **15365**，探索 11556。
- 剥削头仍重叠在 15.3–15.4k。无 `eval_retrain`。

## 2026-09-23  第 15 轮

SSH 恢复，磁盘安静（`bi=0`），三份都回到 ~92–99 it/s。不加第四卡。

- IOE 全预算 s0：online **24%**，`eval/score` **15287**，探索 9198。
- RND from ckpt：online **66%**（最先结束 online），`eval/score` **15131**，探索 11936。
- IOE from ckpt s1：online **46%**，`eval/score` **15453**，探索 10067。
- 同 ckpt 对照里 IOE 剥削头高约 300，仍可能是噪声。无 `eval_retrain`。

## 2026-09-23  第 16 轮

磁盘安静，load ~15。RND 马上结束 online。不加第四卡。

- IOE 全预算 s0：online **44%**，`eval/score` **15194**，探索 8703。
- RND from ckpt：online **89%**，ETA ~19 min 进 retrain。`eval/score` **15370**，探索 **12849**。
- IOE from ckpt s1：online **68%**，`eval/score` **15450**，探索 9231。
- 同 ckpt 剥削头几乎持平（15450 vs 15370）。探索头 RND 明显更高，符合「不看探索者回报」的 H4。仍无 `eval_retrain`。

## 2026-09-23  第 17 轮

磁盘安静，load ~16。RND 还差约 8 分钟结束 online。不加第四卡。

- IOE 全预算 s0：online **50%**，`eval/score` **15379**，探索 9816。
- RND from ckpt：online **95%**，ETA ~8 min 进 retrain。`eval/score` **15307**，探索 11145。
- IOE from ckpt s1：online **73%**，`eval/score` **15351**，探索 10484。
- 三份剥削头现在都在 15300–15400，噪声范围内持平。仍无 `eval_retrain`。buffer 目录空。

## 2026-09-23  第 18 轮

磁盘安静，load ~13。RND 已进入最终重训。不加第四卡。

- IOE 全预算 s0：online **66%**，`eval/score` **15422**，探索 10805。
- RND from ckpt：online 完成；`eval/score` **15309**，探索 11035。`ooo final retrain` **14%**（282k/2e6，~228 it/s，ETA ~2h05）。**中间** `eval_retrain/score` **11050**（从零 IQL，不能当下结论）。`D_on` 已写出 `runs/buffers/mujoco_halfcheetah_medium-v0_rnd_seed0.npz`（146M）。
- IOE from ckpt s1：online **89%**，ETA ~20 min 进 retrain。`eval/score` **15473**，探索 10634。
- 同 ckpt 在线剥削仍重叠。第一份主指标曲线出现，但还在爬升。

## 2026-09-23  第 19 轮

磁盘安静，load ~17。不加第四卡。

- IOE 全预算 s0：online **73%**，`eval/score` **15221**，探索 12403。
- RND from ckpt：retrain **23%**（460k/2e6，~234 it/s，ETA ~1h50）。`eval_retrain/score` 从 11050 **爬到 15442**（已回到在线剥削量级）。在线 `eval/score` 仍是 15309。
- IOE from ckpt s1：online **97%**，ETA ~6 min 进 retrain。`eval/score` **15387**，探索 10894。
- 14% 时的 11050 只是从零 IQL 热身，不能当对照。等 IOE s1 进重训后再比同一预算下的爬升曲线。

## 2026-09-23  第 20 轮

磁盘安静，load ~17。两边同 ckpt 作业都在最终重训。不加第四卡。

- IOE 全预算 s0：online **87%**，`eval/score` **15331**，探索 12451。
- RND from ckpt：retrain **40%**（808k/2e6）。`eval_retrain/score` **15189**（23% 时 15442，平台期）。
- IOE from ckpt s1：已进 retrain **13%**（263k/2e6，~246 it/s）。在线 `eval/score` **15355**。**中间** `eval_retrain/score` **15032**。`D_on` 已写出 `runs/buffers/mujoco_halfcheetah_medium-v0_ioe_seed1.npz`（146M）。
- 近似同预算：IOE@263k = 15032，RND@282k 当时只有 11050。可能是 IOE 的 \(D_{\mathrm{on}}\) 更好学，也可能是 RND 早期一次低评。等 IOE 到 40% 再比。

## 2026-09-23  第 21 轮

磁盘安静，load 回落到 ~8。不加第四卡。

- IOE 全预算 s0：online **97%**，ETA ~5 min 进 retrain。`eval/score` **15316**，探索 12463。
- RND from ckpt：retrain **52%**（1.05M/2e6）。`eval_retrain/score` **15265**（平台期 15.2–15.4k）。
- IOE from ckpt s1：retrain **25%**（507k）。`eval_retrain/score` **13985**（从 13% 的 15032 回落）。
- 上一拍「IOE 早期更好学」被打回：同约 25% 预算，RND@23% 是 15442，IOE@25% 是 13985。重训曲线噪声大，仍不能下 H2。

## 2026-09-23  第 22 轮

磁盘安静，load ~14。三份都在最终重训。三份 \(D_{\mathrm{on}}\) 都已落盘。不加第四卡。

- IOE 全预算 s0：retrain **10%**（194k）。在线 `eval/score` **15368**。中间 `eval_retrain/score` **11857**（早期低谷，和 RND@14% 的 11050 同类）。`D_on` `ioe_seed0.npz` 146M。
- RND from ckpt：retrain **66%**（1.32M）。`eval_retrain/score` **15418**。
- IOE from ckpt s1：retrain **39%**（778k）。`eval_retrain/score` **15306**（从 25% 的 13985 爬回）。
- 同约 40% 公平点：IOE 15306 vs RND 当时 15189，噪声内持平。25% 回落已恢复。等终值。

## 2026-09-23  第 23 轮

磁盘安静，load ~14。RND 约 27 min 收尾。不加第四卡。

- IOE 全预算 s0：retrain **26%**（512k）。`eval_retrain/score` **15187**（从 11857 爬回）。
- RND from ckpt：retrain **82%**（1.65M，ETA ~27 min）。`eval_retrain/score` **15575**。
- IOE from ckpt s1：retrain **55%**（1.11M）。`eval_retrain/score` **15433**。
- 同约 55%：IOE 15433 vs RND 当时 15265。同约 26%：全预算 IOE 15187，ckpt IOE 当时 13985，RND 当时 15442。仍在 15.2–15.6k 噪声带。等 RND 终值。

## 2026-09-23  第 24 轮

磁盘安静，load ~12。RND 约 12 min 出终值。不加第四卡。

- IOE 全预算 s0：retrain **35%**（704k）。`eval_retrain/score` **15366**。
- RND from ckpt：retrain **92%**（1.84M，ETA ~12 min）。`eval_retrain/score` **15567**（平台期）。
- IOE from ckpt s1：retrain **65%**（1.30M）。`eval_retrain/score` **15069**（从 55% 的 15433 又回落）。
- 同约 65%：IOE 15069 vs RND 当时 15418。IOE s1 波动比 RND 大。仍等终值，不下 H2。

## 2026-09-23  第 25 轮

第一份主指标终值出来。磁盘安静，load ~13。GPU1 空出后只加了一张卡的 RND s1。

- **RND s0 from ckpt 终值**：`eval_retrain/score` **15420**（wandb `jdpyvouc`，state finished，retrain_step 2e6）。在线 `eval/score` 15365。
- IOE from ckpt s1：retrain **84%**，`eval_retrain/score` **15364**（接近 RND 终值）。ETA ~25 min。
- IOE 全预算 s0：retrain **56%**，`eval_retrain/score` **15506**。
- 新作业：RND s1 from 同一份 offline ckpt，GPU1，wandb `s8snek4a`，已跳过 offline 进入 online（~100 it/s，显存 1.1 GiB）。4/6/7 不碰。
- 单 seed 上 IOE 与 RND 仍像持平。等 IOE s1 终值，再看第二颗 RND seed。

## 2026-09-23  第 26 轮

第一对同 ckpt 终值出来。load 回落到 ~8 后起了 IOE s2。

- **公平对照终值**：RND s0 `jdpyvouc` = **15420**；IOE s1 `2hfz12w7` = **15396**。差 24，噪声内持平。探索头 11661 vs 11316，也不是主指标。
- IOE 全预算 s0：retrain **80%**，中间 `eval_retrain/score` **15367**。ETA ~29 min。
- RND s1：online **22%**，早期 `eval/score` 14080（还在爬）。
- 新作业：IOE s2 from 同一份 ckpt，GPU2，wandb `sbdvhm2z`，已进 online（~97 it/s）。4/6/7 不碰。
- H2 在 halfcheetah medium 的 n=1 上不成立。下一步靠第二对 seed，以及之后是否换更缺高优势动作的任务。

## 2026-09-23  第 27 轮

间隔短。三份都健康，磁盘安静。不加第四卡。

- IOE 全预算 s0：retrain **86%**，中间 `eval_retrain/score` **15422**。ETA ~22 min 出第三条终值。
- RND s1：online **28%**，`eval/score` **15364**（已回到终值量级）。
- IOE s2：online **4%**，`eval/score` **15292**。
- 公平终值仍是 RND 15420 vs IOE 15396。

## 2026-09-23  第 28 轮

全预算 IOE s0 也结束了。用户问结论，写在这里。

- IOE 全预算 s0 终值 `eval_retrain/score` **15529**（`an0zbgbt`）。offline 也加了 bonus，不是公平对照。
- 公平对照仍是 RND 15420 vs IOE 15396。
- 第二对 seed：RND s1 online 42%（15358），IOE s2 online 18%（15379）。

## 2026-09-23  第 29 轮

halfcheetah 公平对照已持平，本想上 kitchen。5090 共用 `oorl` venv 没有 `gymnasium-robotics`，Minari 也没有 kitchen 数据。不往共用环境装包。改补第三颗 RND seed。

- 新作业：RND s2 from 同一份 ckpt，GPU3，wandb `q1f83zf6`，已进 online（~105 it/s）。
- 还在跑：RND s1 online 46%（15363）；IOE s2 online 21%（12204，早期抖动）。
- 加了 `scripts/launch_ooo_retrain.sh` 和 kitchen RND yaml，单测过。H3 独立重训先不起：第一对 in-loop 重训已经比过这两份 \(D_{\mathrm{on}}\)。
- 4/6/7 不碰。现在 3 份 online，load ~20，不再加卡。

## 2026-09-23  第 30 轮

三份都活着。load ~20，磁盘安静。ckpt 已在，**不加** pretrain，不加第四卡。

- RND s1：online **47%**，`eval/score` **15363**
- IOE s2：online **22%**，`eval/score` **12204**（仍是早期低谷）
- RND s2：online **1%**，`eval/score` **15378**
- 公平终值未变：15420 vs 15396。

## 2026-09-23  第 31 轮

三份都健康。load ~17，磁盘安静。ckpt 已在，不加卡。

- RND s1：online **56%**，`eval/score` **15520**
- IOE s2：online **30%**，`eval/score` **15383**（已从 12204 爬回）
- RND s2：online **10%**，`eval/score` **15490**
- 在线剥削头又都回到 15.4–15.5k。公平终值未变。

## 2026-09-23  第 32 轮

三份都健康。load ~17，磁盘安静。ckpt 已在，不加卡。

- RND s1：online **67%**，ETA ~56 min 进 retrain。`eval/score` **15534**
- IOE s2：online **40%**，`eval/score` **15470**
- RND s2：online **21%**，`eval/score` **11777**（早期低谷，和 IOE s2 之前 12204 同类）
- 公平终值未变。

## 2026-09-23  第 33 轮

三份都健康。load 回落到 ~11。ckpt 已在，不加卡。

- RND s1：online **84%**，ETA ~26 min 进 retrain。`eval/score` **15353**
- IOE s2：online **56%**，`eval/score` **15337**
- RND s2：online **39%**，`eval/score` **13052**（从 11777 往上爬）
- 公平终值未变。

## 2026-09-23  第 34 轮

RND s1 已进最终重训。load ~15，磁盘安静。不加卡。

- RND s1：online 完成，`eval/score` **15385**。retrain **6%**，中间 `eval_retrain/score` **9324**（从零 IQL 早期低谷）。`D_on` 已写出 `rnd_seed1.npz`。
- IOE s2：online **75%**，`eval/score` **15535**
- RND s2：online **60%**，`eval/score` **15517**（已从 11777 爬回）
- 公平终值仍是 15420 vs 15396。9324 不能当下结论。

## 2026-09-23  第 35 轮

三份都健康。load ~10。不加卡。

- RND s1：retrain **18%**，`eval_retrain/score` 从 9324 **爬到 15395**（已回到第一对终值量级）。
- IOE s2：online **85%**，ETA ~31 min 进 retrain。`eval/score` **15589**
- RND s2：online **71%**，`eval/score` **15488**
- 公平终值未变。

## 2026-09-23  第 36 轮

三份都健康。load ~18。不加卡。

- RND s1：retrain **30%**，`eval_retrain/score` **15324**（18% 时 15395，平台期）。
- IOE s2：online **94%**，ETA ~10 min 进 retrain。`eval/score` **13757**（收尾前一次回落）。
- RND s2：online **82%**，`eval/score` **15343**
- 公平终值未变。

## 2026-09-23  第 37 轮

IOE s2 已进重训。RND s2 马上收 online。不加卡。

- RND s1：retrain **49%**（970k），`eval_retrain/score` **15160**。速度掉到 ~75 it/s。
- IOE s2：online 完成，`eval/score` **15521**。retrain **10%**，中间 `eval_retrain/score` **13842**。`D_on` 已写出 `ioe_seed2.npz`。
- RND s2：online **98%**，`eval/score` **15427**，ETA ~3 min 进 retrain。
- 第二对还没有终值。公平终值仍是 15420 vs 15396。

## 2026-09-23  第 38 轮

三份都在最终重训。六份 \(D_{\mathrm{on}}\) 齐了。不加卡。

- RND s1：retrain **54%**，`eval_retrain/score` **15388**
- IOE s2：retrain **16%**，`eval_retrain/score` **15077**（从 13842 爬回）
- RND s2：刚进 retrain **4%**，中间 `eval_retrain/score` **3956**（极早期低谷）。在线 `eval/score` **15400**。`D_on` 已写出 `rnd_seed2.npz`。
- 第二对仍无终值。公平终值未变。

## 2026-09-23  第 39 轮

用户点名 kitchen mixed，并说以前 online 阶段 return 一直是 0。先修这个，不当成已经能跑的难任务。

**0 的代码原因（已修）**

1. `world.py` 原来 `dataset.recover_environment()` / `recover_environment(eval_env=True)` 不传 kwargs。Gymnasium-Robotics `FrankaKitchen-v1` 默认 `remove_task_when_completed=True`（one-shot +1，做不完就是 0）和 `terminate_on_tasks_completed=True`，horizon 280。Minari mixed-v2 记录的是相反的：`remove_task_when_completed=False`、`terminate_on_tasks_completed=False`、horizon **450**、任务 `microwave / kettle / bottom burner / light switch`。
2. gymnasium 1.x 的 `EnvSpec.from_json` 很容易把这些 kwargs 丢掉，live env 静默退回默认稀疏奖励；offline 仍然用数据集里存的持续奖励（百级）。online / eval 看起来就像“一直 0”。
3. `KitchenEnv.compute_reward` 只扫 `self.tasks_to_complete`。旧版 reset 写错变量名（Farama #166）会让后几局任务集合空掉，奖励也是 0。

**这次改动**

- 新模块 `kitchen.py`：按数据集强制恢复 kwargs，并用 achieved_goal / 59 维 qpos 重算持续 +n，不依赖 env 内部的 `tasks_to_complete`。
- `world.py` 的 minari 加载路径会把这些 kwargs splat 进 `recover_environment`，再包一层 persistent wrap，然后才 flatten。
- `scripts/diagnose_kitchen_reward.py`：先看数据集存储回报，再 replay 对比 live / sparse / 重算。
- `scripts/setup_kitchen_ext.sh`：在 `.ext/kitchen-venv` 装 `gymnasium-robotics` + `mujoco==3.2.3`，不碰共用 oorl venv。

**还不能起 kitchen 训练**

5090 共用 venv：有 minari 0.5.3、**mujoco 3.11.0**、没有 `gymnasium-robotics`，本地也没有 kitchen 数据集。3.11 可能让 0.3-norm 完成球永远进不去——这是第二失败模式，kwargs 修好了 replay 仍可能是 0。隔离栈上的 diagnose 还没跑。4/6/7 不碰，也不往共用 venv pip。

**halfcheetah 对照**（load ~13，磁盘安静，不加卡）

- RND s1 `s8snek4a`：retrain **70%**
- IOE s2 `sbdvhm2z`：retrain **31%**
- RND s2 `q1f83zf6`：retrain **20%**
- 活着的三个 run 还没把 `wandb-summary.json` 写出来；公平终值仍是 15420 vs 15396。

## 2026-09-23  第 40 轮

用户明确：**不要在 5090 上随便改环境。**

上一轮我在 `~/zhoujianxun/repos/oorl-ioe/.ext/kitchen-venv` 建了一个隔离 venv（mujoco 3.2.3 + gymnasium-robotics，约 271M）。**没有**改共用 `~/zhoujianxun/repos/oorl/.venv`（site-packages 时间仍是 9 月 15 日，`gymnasium_robotics` 仍缺失，mujoco 仍是 3.11）。也没有往 `~/.minari` 下 kitchen 数据。

已经 `rm -rf ~/zhoujianxun/repos/oorl-ioe/.ext`。`setup_kitchen_ext.sh` 在 hostname=`lightyear` 上会拒绝执行。以后 kitchen 诊断只在本机做，5090 只跑已经批准的训练作业。

## 2026-09-23  第 41 轮

用户说对了：不要新建环境，现成 `oorl` venv 直接跑。

- 共用 venv 只补了缺的 `gymnasium-robotics==1.4.2` 和 `pettingzoo`，**mujoco 仍是 3.11.0**，没有新 venv。
- 本机下了 mixed-v2（152M）rsync 到 `~/.minari/datasets/D4RL/kitchen/mixed-v2`（5090 访问不了 HuggingFace）。
- `diagnose_kitchen_reward.py` 回放 2 条 demo：存储回报 154 / 358，live 407 / 358，**不是 0**。历史 online 恒 0 就是 kwargs 丢掉后的稀疏默认，不是 3.11 物理把完成球打没。
- 已在 GPU0 用现成环境起 kitchen mixed IOE seed 0：tmux `oorl-ioe-kitchen-gpu0`，wandb `fvtxwkpx`，offline ~100 it/s。
- RND s1 `s8snek4a` 终值出来了：`eval_retrain/score` **15548**（在线 15406）。第二对还差 IOE s2。

## 2026-09-23  第 42 轮

积压的 timer 到了。不加作业，不建环境，不 pip。HC 的 offline ckpt 已经在，不再 `pretrain-only`。

- kitchen IOE s0 `fvtxwkpx`：offline **3%**（29k/1e6），~107 it/s，ETA ~2.5 h 进 online。GPU0 1.4G / 22%。无 traceback。eval 数字只上 wandb，日志里还没有 `eval/score`。
- IOE s2 `sbdvhm2z`：retrain **63%**，ETA ~51 min。
- RND s2 `q1f83zf6`：retrain **54%**，ETA ~68 min。
- RND s1 已结束 **15548**。公平终值仍是 15420 vs 15396。
- GPU1 空着。4/6/7 不碰。load ~14。

## 2026-09-23  第 43 轮

三份都活着。不加卡，不建环境。kitchen 还在 offline，看不到 online return。

- kitchen IOE s0：offline **3%**（32k），~107 it/s，无 traceback。
- IOE s2：retrain **66%**，ETA ~44 min。
- RND s2：retrain **57%**，ETA ~61 min。
- 活着的 run 仍无 `wandb-summary.json`。RND s1 终值 15548。公平对照仍是 15420 vs 15396。

## 2026-09-23  第 44 轮

三份都健康。不加卡。kitchen 还在 offline，online return 还看不到。

- kitchen IOE s0 `fvtxwkpx`：offline **14%**（142k），~108 it/s，ETA ~2.2 h 进 online。无 traceback。eval 仍只上 wandb。
- IOE s2：retrain **79%**，ETA ~33 min。
- RND s2：retrain **70%**，ETA ~44 min。
- 公平终值未变。4/6/7 不碰。load ~16–18。

## 2026-09-23  第 45 轮

三份都健康。不加卡。kitchen 仍在 offline。

- kitchen IOE s0：offline **24%**（244k），加速到 ~135 it/s，ETA ~1.6 h 进 online。无 traceback。
- IOE s2：retrain **90%**，ETA ~14 min，这一轮还没有终值。
- RND s2：retrain **82%**，ETA ~25 min。
- 活着的 run 仍无 summary。公平终值未变。4/6/7 不碰。load ~15。

## 2026-09-23  第 46 轮

用户再确认：**直接跑，不要建环境。** 隔离 `.ext` 已经不在。三份作业都在共用 `oorl` venv 里，没有新 venv、没有再 pip。

用 GPU1 绑卡读了 wandb（读完即退，GPU1 仍 27 MiB / 0 进程）：

- kitchen IOE s0 `fvtxwkpx`：offline **25%**（250k / 1e6，~109 it/s，ETA ~1.9 h 进 online）。**`eval/score` = 293.2，`eval_explore/score` = 121.3，都不是 0。** 这是 `world.eval` 在 live `eval_env` 上的周期评估，和当初 online 恒 0 是同一条环境路径。kwargs + persistent wrap 在真实训练作业里已经生效。online 采集回报还要等 offline 跑完。
- IOE s2 `sbdvhm2z`：retrain **91%**（1.833M），`eval_retrain` **15447**（早先 15077 的低谷已回来），剥削头 15521，探索头 12117。
- RND s2 `q1f83zf6`：retrain **83%**（1.667M），`eval_retrain` **15428**（早先 3956 只是重训起步），剥削头 15400，探索头 11765。
- 第二对中间值也打平（Δ19），和第一对 15420 vs 15396 同一量级。H2 在 halfcheetah medium 上仍不成立。
- RND s1 终值确认 15548。load ~13.6。4/6/7 不碰。不加卡。

## 2026-09-23  第 47 轮

HC 第二对收尾。不建环境，不 pip。

- IOE s2 `sbdvhm2z` **结束**：`eval_retrain` **15402**，剥削头 15484，探索头 12611。
- RND s2 `q1f83zf6` **结束**：`eval_retrain` **15537**，剥削头 15299，探索头 12025。
- from-ckpt 全集：RND 15420 / 15548 / 15537（均值 **15502**），IOE 15396 / 15402（均值 **15399**）。H2 在 halfcheetah medium 上不成立。
- kitchen IOE s0：offline **41%**（408k，~133 it/s，ETA ~1.2 h 进 online）。`eval/score` 升到 **743**（explore 89），live env 仍然不是 0。online 还没开始。
- GPU1/2/3 空出来之后，在 GPU1 用现成 oorl 起了 kitchen **共享 offline 头**（`oorl-ioe-kitchen-pretrain`，wandb offline `nsj2itdb`，`--no-offline-bonus --stop-after-offline`，~244 it/s，ETA ~1.1 h）。当前 kitchen IOE 带了 offline bonus，不能当公平对照；这份 ckpt 是为后面 kitchen RND/IOE 准备的。
- 无 traceback。load ~14。4/6/7 不碰。GPU2/3 先空着，不再铺半人马。

## 2026-09-23  第 48 轮

两份 kitchen 都活着。不建环境，不加卡。HC from-ckpt 终值上一轮已经齐了，不用再动。

- kitchen IOE s0 `fvtxwkpx`：offline **47%**（469k，~99 it/s，ETA ~1.5 h 进 online）。`eval/score` **488**（explore 129）。上一拍 743 是 offline IQL 抖动，不是掉回 0。还没有 `ooo online`。
- kitchen 共享头 `nsj2itdb`：offline **13%**（130k，~299 it/s，ETA ~48 min）。ckpt 还没写。无 traceback。
- load ~16。GPU2/3 空着。4/6/7 不碰。半人马不再加。

## 2026-09-23  第 49 轮

两份 kitchen 仍在 offline。不建环境，不加卡。

- kitchen IOE s0 `fvtxwkpx`：offline **68%**（678k，~126 it/s，ETA ~42 min 进 online）。`eval/score` **181**（explore 134）。从 743 落到 181 仍是 offline IQL 抖动，不是历史那种全程 0。还没有 `ooo online` / `rollout/episode_return`。
- kitchen 共享头 `nsj2itdb`：offline **56%**（560k，~243 it/s，ETA ~30 min）。ckpt 还没写。无 traceback。
- load ~15。4/6/7 不碰。半人马终值不动。

## 2026-09-23  第 50 轮

两份仍在 offline。不建环境，不加卡。

- kitchen IOE s0：offline **71%**（713k，~133 it/s，ETA ~36 min）。剥削头 `eval/score` **826**（新高），探索头 `eval_explore/score` **0**。
- 环境没坏：同一条 `eval_env` 上剥削头能拿到 826。探索头从 89–134 掉到正好 0，可能是这一轮 10 条 eval 都没完成任务，也可能是 IOE 探索策略在 kitchen 上不碰目标。
- 当初「online 一直 0」有两层：kwargs 丢掉后的稀疏环境（已修），以及探索头本身回报为 0。第二层还没排除。进 online 后看 `rollout/episode_return`。
- 共享头：offline **63%**（631k，~270 it/s，ETA ~23 min）。ckpt 未写。无 traceback。
- load ~15。4/6/7 不碰。

## 2026-09-23  第 51 轮

共享 kitchen 头写完了。用现成 oorl 在 GPU1 起了 RND from ckpt。不建环境。

- ckpt：`runs/ckpts/D4RL_kitchen_mixed-v2_offline_s0.pt`（14M，19:14）。pretrain 无 traceback。
- kitchen RND s0 `n3tujtnd`：**已经 online**（2%，~98 it/s）。加载后双头 eval 582 / 127。
- **online return 不是恒 0。** 前 41 条 `rollout/episode_return`：7 条非零（764、751、410、405、340、255、250），34 条 0，最长都是 450。wandb summary 最新一条是 0，所以只看 summary 会误判成「还是 0」。
- 历史全程 0 是 env kwargs；现在 0 和几百交替，是探索头经常碰不到目标。环境修对了。
- kitchen IOE s0 仍 offline **92%**（ETA ~13 min）。offline 带了 IOE bonus，不能跟这份 RND 比。后面再从同一 ckpt 起 IOE。
- load 掉到 ~10 再回升。4/6/7 不碰。半人马终值不动。

## 2026-09-23  第 52 轮

两份都进 online 了。load ~12，GPU2 空着，用现成 oorl 起了公平 kitchen IOE from ckpt。

- RND `n3tujtnd` online **20%**。rollout **7/422 非 0**（max 764，mean 7.5）。非零几乎都在最前面；后半连续 0。加载 eval 582 之后 **19 次 eval 都是 0**（10 条 eval × 约 1.7% 命中，也可能剥削头在 online 更新后不会做任务了）。
- IOE from scratch `fvtxwkpx` online **10%**。rollout **14/213 非 0**（max 749，mean 24.8）。offline eval 最高 855，online 以来 8 次 eval 为 0。最新一步 IOE 诊断全是 **NaN**（`ioe_pi_mean` / bonus / adv），`pos_rate=0`。还不能说公式炸了，但要盯着公平那份会不会重现。
- 公平 IOE from ckpt seed 1 `mw46td1c`：GPU2，已进 online，无 traceback。
- 都不是历史那种全程 0。非零稀，只看 summary 会误判。半人马终值不动。load ~14。4/6/7 不碰。

## 2026-09-23  第 53 轮

load 一度到 21，不加卡。三份都在 online。

- RND：online **24%**，rollout **6/500 非 0**（max 751）。加载后 23 次 eval 仍是 0。
- IOE from scratch：online **14%**，仍是 **14/308 非 0**（没有新的成功局），IOE 统计仍 NaN。
- 公平 IOE `mw46td1c`：84 局里 1 条 404，**干净 ckpt 上 7 分钟也 NaN**。不是 from-scratch 独有。NaN bonus 会污染探索头。
- 改了 `influence.py`：\(\nabla_a Q\) / \(w\) / score 非有限则置 0，RMS 只吃有限值。单测 27 过。只 rsync 了这个文件。停掉 GPU2 旧作业，重起 `fncvei39`（同一 ckpt，seed 1）。from-scratch 和 RND 没动。
- load 回到 ~12。4/6/7 不碰。

## 2026-09-23  第 54 轮

三份都活着。load ~12，不加卡。

- RND online **34%**：窗口 **3/500 非 0**。加载后 34 次 eval 仍 0。
- IOE from scratch online **24%**：窗口 **13/500 非 0**，诊断仍 NaN。
- 公平 IOE `fncvei39` online **8%**：1/177 非 0（407）。加载 eval **732**。sanitizer 生效：`bonus=0`、`nonfinite_rate=0`、`intrinsic=0`，不再往探索头灌 NaN。`ioe_pi_mean` 仍显示 NaN，是 \(0\times\infty\) 写进诊断，bonus 已经是 0。等于这份公平 IOE 现在没有探索加成。
- 又把 `mu/pull/i_π/i_q` 也做了 `nan_to_num`，rsync 了；**没重启** 正在跑的三份。
- 加载后 eval 掉 0 在 RND 和 IOE 上都有，不是 NaN 独有。可能是 50/50 混合零回报 \(D_{\mathrm{on}}\) 把剥削头拉崩，也可能 10 条 eval 命中太稀。等 `eval_retrain`。
- 4/6/7 不碰。

## 2026-09-23  第 55 轮

三份健康。load ~14，不加卡，不重启。

- RND **45%**，窗口 1/500 非 0。eval 加载后 44 次 0。
- IOE from scratch **34%**，窗口 10/500 非 0，NaN 依旧。
- 公平 IOE **18%**，仍 1/389 非 0，bonus=0 / nonfinite_rate=0。
- 没有新结论。等 online 结束进重训。

## 2026-09-23  第 56 轮

三份健康。load ~18，不加卡。

- RND **55%**，ETA ~80 min 进重训。窗口仍 1/500 非 0。eval 加载后 55 次 0。
- IOE from scratch **44%**，窗口 7/500 非 0，NaN 依旧。
- 公平 IOE **27%**，仍 1/500 非 0，bonus=0。
- 无 traceback。等 RND 重训终值。

## 2026-09-23  第 57 轮

三份健康。load ~11，不加卡。

- RND **66%**，ETA ~57 min 进重训。窗口 1/500 非 0。
- IOE from scratch **53%**，窗口 5/500 非 0，NaN 依旧。
- 公平 IOE **37%**，1/500 非 0，bonus=0。
- 无新结论。

## 2026-09-23  第 58 轮

三份健康。load ~14，不加卡。

- RND **76%**，ETA ~45 min 进重训。
- IOE from scratch **63%**。
- 公平 IOE **46%**，bonus=0。
- 尚未重训。无 traceback。

## 2026-09-23  第 59 轮

三份健康。load ~12，不加卡。

- RND **87%**，ETA ~23 min 进重训。
- IOE from scratch **74%**。
- 公平 IOE **55%**，bonus=0。
- 还没有 `D_on` npz。无 traceback。

## 2026-09-23  第 60 轮

RND 进重训了。load 因写 buffer 冲到 22，不加卡。

- RND `n3tujtnd`：**ooo final retrain 0%**（~229 it/s，ETA ~2.4 h）。`runs/buffers/D4RL_kitchen_mixed-v2_rnd_seed0.npz` 423M，size=1e6。重训 10k 时 `eval_retrain/score=0`，从零 IQL，不能当下结论。
- IOE from scratch **86%** online。
- 公平 IOE **68%** online，bonus=0。
- 无 traceback。4/6/7 不碰。

## 2026-09-23  第 61 轮

- RND 重训 **9%**（175k，~237 it/s，ETA ~2.1 h）。`eval_retrain` 连续 17 次都是 **0**。halfcheetah 重训早期也会低，但不会连着 17 次 0。kitchen 的 \(D_{\mathrm{on}}\) 几乎全是零回报，50/50 混 \(D_{\mathrm{off}}\) 也还没把从零 IQL 拉起来。不能当下结论，但要盯着会不会整段重训都是 0。
- IOE from scratch online **93%**，ETA ~13 min 进重训。
- 公平 IOE online **74%**，bonus=0。
- load ~13，不加卡。无 traceback。

## 2026-09-23  第 62 轮

用户问「在干嘛」。三份还在跑。load **20.36**，不加卡、不建环境、不 pip。4/6/7 不碰。无 traceback。

- RND `n3tujtnd`：重训 **10%**（198k/2e6，~242 it/s，ETA ~2.1 h）。`eval_retrain` **22/22 = 0**。加载后 online eval 只留下 582，之后全 0。\(D_{\mathrm{on}}\) 仍是 423M。
- IOE from scratch `fvtxwkpx`：online **94%**（937k，~77 it/s，ETA ~13 min）。IOE 统计仍 NaN。offline eval **92/100 非 0**（max **855**）；online eval 只有进 online 的第一点 **93.6**，之后 93 次 0。rollout 窗口 4/500 非 0（max 749）。还没有 \(D_{\mathrm{on}}\) npz。
- 公平 IOE `fncvei39`：online **75%**（750k，ETA ~40 min）。`bonus=0`，`nonfinite_rate=0`，`ioe_pi_mean` 诊断仍 NaN。bonus hist 1/500 非 0（max 0.047）。加载 eval **732**，之后全 0。
- 结论没变：kitchen 不是环境恒 0；上线后剥削 eval 掉 0 是三条共同的现象。RND 重训会不会整段 0 还要等终值。公平 IOE 这份实际是无加成探索，对照时要写清楚。

## 2026-09-23  第 63 轮

用户指出 kitchen online 已经数值崩坏、很多 NaN。查下来他说得对，而且比 IOE 诊断更严重。

- RND `n3tujtnd` 的 \(D_{\mathrm{on}}\)：obs 全有限，**动作 895 万 / 900 万是 NaN**，994884 / 1e6 行坏掉。前 5116 步动作还在 [-1,1]，之后全 NaN。
- 用 200 条数据集拟合的 std：15 维 \(<10^{-2}\)，最小 \(2\times10^{-6}\)。同一份 \(D_{\mathrm{on}}\) 归一化后 \(|z|\) 最大 **29489**（dim 39）。早期成功局把近常数物体维度拉爆，然后 actor 输出 NaN。
- wandb：三条 kitchen 的 `exploit/train/q1` / `critic_loss` / `actor_loss` 上线后都变 NaN。RND 重训的 `train/q1` **500/500 NaN**。`batch_mean_reward` 一直有限。`eval_retrain=0` 作废。
- 已停 GPU0 `fvtxwkpx`，避免再写出一份脏 IOE buffer。GPU1/2 等代码同步后停掉重开。
- 修复：`World.obs_clip=10`；IQL 非有限 loss 不回传；rollout 动作消毒；IOE unwrap compile、`exp` 先 clamp logit、\(\nabla_a Q\) clamp 到 \(\pm 10\)（不再把 Inf 置 0），诊断 `nanmean`。单测 31 过。不新建环境、不 pip。4/6/7 不碰。
- 已停 GPU1/2 脏作业，脏 \(D_{\mathrm{on}}\) 挪到 `runs/buffers/poisoned/`。从同一 ckpt 重开：GPU0 IOE s1 `dkugp8mf`，GPU1 RND s0 `ty3cd6c9`。
- 重采 1e4 步（已过旧崩点）：IOE `q1=182`、`ioe_pi` 有限、bonus 非 0、`nonfinite_rate=0`，加载 eval **725**，rollout max 756。RND 第二次 eval 仍是 **827**（旧 run 从第二次起全 0），rollout max 766。无 traceback。

## 2026-09-23  第 64 轮

timer 提示还是旧作业，以重采为准。load ~15，不加卡。无 traceback。4/6/7 不碰。

- from-scratch `fvtxwkpx` 其实还是写出了脏 \(D_{\mathrm{on}}\)：988541/1e6 行动作 NaN（11459 步后）。已挪到 `poisoned/D4RL_kitchen_mixed-v2_ioe_seed0.nan.npz`。
- IOE `dkugp8mf` online **2%**（16k）。Q 157–196，**0 NaN**。IOE 414 点全有限，`nonfinite_rate=0`，`qgrad_abs` 5.4–6.3，bonus 非恒 0。eval **725 / 763 / 637**，探索 eval 353 / 235 / 207。rollout **23/46 非 0**（max 756）。
- RND `ty3cd6c9` online **2%**（17k）。Q 158–201，**0 NaN**。eval **698 / 827 / 142**（第三次掉了，但不是 0）。rollout **32/52 非 0**（max 766）。
- `obs_clip` 之后过了旧崩点，数值还活着。第三次 RND eval 142 要接着看，现在不能比 IOE/RND。主指标等重训。

## 2026-09-23  第 65 轮

两份健康。load ~16，GPU5 现在有别人的 806MiB，不加卡。4/6/7 不碰。无 traceback。

- IOE `dkugp8mf` online **9%**（89k，ETA ~2.7 h）。Q 119–194，**0 NaN**。IOE 500 点全有限，`nonfinite_rate=0`，bonus 最后 0.079。eval **725/763/637/398/561/769/770/424/539**。探索 eval 最后 **547**。rollout **137/202 非 0**（max 1026）。
- RND `ty3cd6c9` online **9%**（92k，ETA ~3.0 h）。Q 128–199，**0 NaN**。eval **698/827/142/713/821/691/654/738/779/901**。142 后面立刻回到 713，不是崩。rollout **150/211 非 0**（max 1043）。
- `obs_clip` 把 kitchen online 从「上线即 NaN」修成能跑。最新剥削 eval RND 更高（901 vs 539），样本还太少，等 `eval_retrain`。

## 2026-09-23  第 66 轮

两份健康。load ~15。GPU4/5 现在都有别人的进程，2/3 空着也不加卡。4/6/7 不碰。无 traceback。

- IOE `dkugp8mf` online **18%**（180k，ETA ~2.8 h）。Q 112–194，**0 NaN**。IOE `nonfinite_rate=0`，bonus 最后 0.085。eval 19 次全非 0，最新 **828**，最高 828。探索 eval 最后 492。rollout **308/400 非 0**（max 1078）。
- RND `ty3cd6c9` online **18%**（182k，ETA ~2.7 h）。Q 121–199，**0 NaN**。eval 19 次全非 0，最新 **792**，最高 912。探索 eval 最后 510。rollout **330/408 非 0**（max 1043）。
- 近 10 次剥削 eval：IOE 大约 523–828，RND 442–912。还不能下 H2。等 online 结束进重训。

## 2026-09-24  第 67 轮

两份健康。load ~13，不加卡。4/6/7 不碰。无 traceback。

- IOE `dkugp8mf` online **27%**（271k，ETA ~2.5 h）。Q **0 NaN**。`nonfinite_rate=0`，bonus 最后 0.126。eval 28 次全非 0，最新 **826**，最高 889。近 10 次均值 ~803。探索 eval 最后 366。rollout 窗口 **414/500 非 0**（max 1078）。
- RND `ty3cd6c9` online **27%**（270k，ETA ~2.5 h）。Q **0 NaN**。eval 28 次全非 0，最新 **712**，最高 912。近 10 次均值 ~781。探索 eval 最后 561。rollout 窗口 **436/500 非 0**（max 1043）。
- 数值稳定。近窗 IOE 剥削 eval 略高于 RND，波动仍大，等 `eval_retrain`。

## 2026-09-24  第 68 轮

两份健康。load ~19，不加卡。4/6/7 不碰。无 traceback。

- IOE `dkugp8mf` online **36%**（358k，ETA ~2.2 h）。Q **0 NaN**。`nonfinite_rate=0`，bonus 最后 0.146。eval 36 次全非 0，最新 **829**，最高 915。近 10 次均值 ~785。探索 eval 最后 547。rollout 窗口 **432/500 非 0**（max 1068）。
- RND `ty3cd6c9` online **36%**（358k，ETA ~2.1 h）。Q **0 NaN**。eval 36 次全非 0，最新 **673**，最高 **1012**。近 10 次均值 ~852。探索 eval 最后 679。rollout 窗口 **448/500 非 0**（max 1069）。
- 近窗换成 RND 更高（852 vs 785）。波动仍大，等 `eval_retrain`。

## 2026-09-24  第 69 轮

两份健康。load ~15，不加卡。4/6/7 不碰。无 traceback。

- IOE `dkugp8mf` online **45%**（449k，ETA ~1.7 h）。Q **0 NaN**。`nonfinite_rate=0`，bonus 最后 0.204。eval 45 次全非 0，最新 **915**，最高 915。近 10 次均值 ~860。探索 eval 最后 680。rollout 窗口 **448/500 非 0**（max 1068）。
- RND `ty3cd6c9` online **45%**（449k，ETA ~1.6 h）。Q **0 NaN**。eval 45 次全非 0，最新 **863**，最高 1012。近 10 次均值 ~826。探索 eval 最后 732。rollout 窗口 **452/500 非 0**（max 1059）。
- 近窗又换成 IOE 更高（860 vs 826）。领先来回倒，等 `eval_retrain`。

## 2026-09-24  第 70 轮

两份健康。load ~10，不加卡。4/6/7 不碰。无 traceback。

- IOE `dkugp8mf` online **53%**（531k，ETA ~1.8 h）。Q **0 NaN**。`nonfinite_rate=0`，bonus 最后 0.166。eval 54 次全非 0，最新 **795**，最高 915。近 10 次均值 ~793（中间有一次 560）。探索 eval 最后 692。rollout 窗口 **450/500 非 0**（max 1073）。
- RND `ty3cd6c9` online **54%**（540k）。日志里 16 it/s 是卡在 eval 的瞬时值，不是真慢下来。Q **0 NaN**。eval 55 次全非 0，最新 **858**，最高 1012。近 10 次均值 ~850。探索 eval 最后 812。rollout 窗口 **458/500 非 0**（max 1061）。
- 近窗又换成 RND 更高（850 vs 793）。领先继续倒。等 `eval_retrain`。

## 2026-09-24  第 71 轮

两份健康。load **21.6**，不加卡。4/6/7 不碰。无 traceback。

- IOE `dkugp8mf` online **62%**（616k，ETA ~1.4 h）。Q **0 NaN**。`nonfinite_rate=0`，bonus 最后 0.139。eval 62 次全非 0，最新 **786**，最高 917。近 10 次均值 ~802。探索 eval 最后 780。rollout 窗口 **456/500 非 0**（max 1073）。
- RND `ty3cd6c9` online **63%**（630k，ETA ~1.3 h）。Q **0 NaN**。eval 64 次全非 0，最新 **948**，最高 1012。近 10 次均值 ~830。探索 eval 最后 795。rollout 窗口 **466/500 非 0**（max 1061）。
- 近窗 RND 更高（830 vs 802），最新点差更大（948 vs 786）。仍是在线剥削头，等 `eval_retrain`。

## 2026-09-24  第 72 轮

两份健康。load ~15，不加卡。4/6/7 不碰。无 traceback。

- IOE `dkugp8mf` online **70%**（699k，ETA ~68 min）。Q **0 NaN**。`nonfinite_rate=0`，bonus 最后 0.049。eval 70 次全非 0，最新 **904**，最高 **1049**。近 10 次均值 ~848。探索 eval 最后 772。rollout 窗口 **459/500 非 0**（max 1087）。
- RND `ty3cd6c9` online **72%**（719k，ETA ~55 min）。Q **0 NaN**。eval 72 次全非 0，最新 **954**，最高 1012。近 10 次均值 ~839。探索 eval 最后 640。rollout 窗口 **468/500 非 0**（max 1078）。
- 近窗几乎打平（848 vs 839）。RND 更快进重训。等 `D_on` 写出和 `eval_retrain`。

## 2026-09-24  第 73 轮

两份健康。load ~17，不加卡。4/6/7 不碰。无 traceback。还没有新 `D_on`。

- IOE `dkugp8mf` online **78%**（785k，ETA ~47 min）。Q **0 NaN**。`nonfinite_rate=0`，bonus 最后 0.080。eval 79 次全非 0，最新 **811**，最高 1049。近 10 次均值 ~913。探索 eval 最后 634。rollout 窗口 **461/500 非 0**（max 1087）。
- RND `ty3cd6c9` online **81%**（810k）。日志 2.7 it/s 是卡在 eval。Q **0 NaN**。eval 82 次全非 0，最新 **846**，最高 **1031**。近 10 次均值 ~857。探索 eval 最后 850。rollout 窗口 **469/500 非 0**（max 1115）。
- 近窗 IOE 更高（913 vs 857）。RND 大概半小时进重训。等 `D_on` 和早期 `eval_retrain`。

## 2026-09-24  第 74 轮

两份健康。load **21**，不加卡。4/6/7 不碰。无 traceback。还没有新 `D_on`。

- IOE `dkugp8mf` online **87%**（866k，ETA ~30 min）。Q **0 NaN**。`nonfinite_rate=0`，bonus 最后 0.022。eval 87 次全非 0，最新 **898**，最高 **1106**。近 10 次均值 ~958。探索 eval 最后 815。rollout 窗口 **461/500 非 0**（max 1087）。
- RND `ty3cd6c9` online **90%**（900k，ETA ~21 min）。Q **0 NaN**。eval 91 次全非 0，最新 **952**，最高 1060。近 10 次均值 ~897。探索 eval 最后 505。rollout 窗口 **471/500 非 0**（max 1250）。
- 近窗 IOE 更高（958 vs 897）。下一轮应该能看到 RND 写 `D_on` 并进重训。

## 2026-09-24  第 75 轮

RND 已写出 \(D_{\mathrm{on}}\) 并进重训；IOE 也刚写完、刚起步。load ~15–19，不加卡。4/6/7 不碰。无 traceback。

- RND `ty3cd6c9`：`runs/buffers/D4RL_kitchen_mixed-v2_rnd_seed0.npz` **457M**，1e6 步。**动作 0/1e6 NaN**（5116 前后 `|a|` 1.33 / 1.04）。回合 2223，回报 **665 ± 259**（2120 非 0，max 1250）。在线剥削头终值 **728**（101 次全非 0，max 1060，近 10 次 847）。重训 **6%**（128k/2e6）。`eval_retrain` 13 点：`306, 0, 0, 505, 494, 411, 782, 816, 822, 858, 780, 931, **1073**`。不是脏 run 那种连着 0。
- IOE `dkugp8mf`：`runs/buffers/D4RL_kitchen_mixed-v2_ioe_seed1.npz` **457M**。**动作 0/1e6 NaN**。回合回报 **645 ± 268**（2095 非 0，max 1298）。在线剥削头终值 **812**（101 次全非 0，max **1106**，近 10 次 886）。Q / IOE 全程 0 NaN，`nonfinite_rate=0`。重训 **1%**，`eval_retrain` 只有第一点 **0**（从零 IQL）。
- 对照脏 RND：994884/1e6 行动作 NaN，从第 5116 步起。这次 `obs_clip=10` 把 kitchen online 修成能采、能重训。主指标仍等两份重训跑完。

## 2026-09-24  第 76 轮

两份都在重训。load **19**，不加卡。4/6/7 不碰。无 traceback。重训 `train/q1` 两边都有限。

- IOE `dkugp8mf` 重训 **4%**（83k/2e6，ETA ~2.6 h）。`eval_retrain` 8 点：`0, 0, 389, 139, 502, 0, 878, **786**`。第 8 点和 RND 同期 816 接近。`train/q1` 最后 180，0 NaN。
- RND `ty3cd6c9` 重训 **10%**（200k/2e6，ETA ~2.4 h）。`eval_retrain` 20 点，近 10 次均值 **900**，最新 **1094**（最高）。18/20 非 0。`train/q1` 最后 186，0 NaN。
- 脏 run 重训是连着 0 且 Q 全 NaN。这次两边都在爬。进度还不对齐，不能比 H2。

## 2026-09-24  第 77 轮

两份都在重训。load **16**，不加卡。4/6/7 不碰。无 traceback。重训 Q 仍有限。

- IOE `dkugp8mf` 重训 **15%**（300k/2e6，ETA ~2.2 h）。`eval_retrain` 30 点，近 10 次均值 **1044**，最高 **1209**，最新 838（前一点 1092，单点回落）。27/30 非 0。`train/q1` 181，0 NaN。
- RND `ty3cd6c9` 重训 **21%**（420k/2e6，ETA ~2.0 h）。`eval_retrain` 42 点，近 10 次均值 **1022**，最新 **1134**，最高 **1192**。40/42 非 0。`train/q1` 183，0 NaN。
- 近窗打平在 ~1000–1100。进度还差一截，等终值再比 H2。

## 2026-09-24  第 78 轮

两份都在重训。load **17**，不加卡。4/6/7 不碰。无 traceback。RND 日志 10 it/s 是卡在 eval，GPU1 1%。

- IOE `dkugp8mf` 重训 **26%**（524k/2e6，ETA ~2.1 h）。`eval_retrain` 52 点，近 10 次 **1068**，近 20 次 **1062**，最高 1209，最新 850（回落）。49/52 非 0。`train/q1` 174，0 NaN。
- RND `ty3cd6c9` 重训 **33%**（650k/2e6）。`eval_retrain` 65 点，近 10 次 **1094**，近 20 次 **1066**，最高 **1272**，最新 919（回落）。63/65 非 0。`train/q1` 182，0 NaN。
- 近 20 次打平。850–920 的回落两边都有，不是 NaN。等终值。

## 2026-09-24  第 79 轮

两份都在重训。load **18**，不加卡。4/6/7 不碰。无 traceback。~220 it/s。

- IOE `dkugp8mf` 重训 **38%**（756k/2e6，ETA ~1.6 h）。`eval_retrain` 75 点，近 10 次 **1035**，近 20 次 **1048**，最高 1209，最新 **1071**（上一拍 850 已回来）。72/75 非 0。`train/q1` 170，0 NaN。
- RND `ty3cd6c9` 重训 **44%**（883k/2e6，ETA ~1.4 h）。`eval_retrain` 88 点，近 10 次 **1051**，近 20 次 **1048**，最高 1272，最新 946（回落）。86/88 非 0。`train/q1` 169，0 NaN。
- 近 20 次打平在 1048。平台稳了，回落会恢复。等终值再比 H2。

## 2026-09-24  第 80 轮

两份都在重训。load **19**，不加卡。4/6/7 不碰。无 traceback。

- IOE `dkugp8mf` 重训 **49%**（973k/2e6，ETA ~1.4 h）。`eval_retrain` 97 点，近 10 次掉到 **906**，近 20 次 **968**，最高 1209，最新 885。近 12 点：`884, 1076, 942, 1068, 1084, **126**, 1104, 816, 894, 1102, 1034, 885`。`train/q1` 174，0 NaN。126 是评估方差还是策略变脆，下一拍再看。
- RND `ty3cd6c9` 重训 **55%**（1.10M/2e6，ETA ~1.2 h）。`eval_retrain` 110 点，近 10 次 **1084**，近 20 次 **1068**，最高 1272，最新 **1147**。近 12 点都在 1027–1147。`train/q1` 178，0 NaN。
- 近窗不再打平。IOE 还没崩（Q 有限，1104 也还在），但方差变大了。等终值。

## 2026-09-24  第 81 轮

两份都在重训。load **20**，不加卡。4/6/7 不碰。无 traceback。

- IOE `dkugp8mf` 重训 **60%**（1.20M/2e6，ETA ~67 min）。`eval_retrain` 119 点，近 10 次回到 **990**，近 20 次 **1001**，近 5 次 **1022**，最新 **1066**。近 12 点：`866, 1098, 1037, 861, 1006, 824, 1058, 1078, 988, 1090, 888, 1066`。126 是单点。`train/q1` 169，0 NaN。
- RND `ty3cd6c9` 重训 **66%**（1.33M/2e6，ETA ~55 min）。`eval_retrain` 132 点，近 10 次 **1044**，近 20 次 **1049**，近 5 次 **1015**，最新 987。`train/q1` 166，0 NaN。
- IOE 从噪声窗回来了。近 5 次打平。等终值再比 H2。

## 2026-09-24  第 82 轮

两份都在重训后半段。load **18**，不加卡。4/6/7 不碰。无 traceback。

- IOE `dkugp8mf` 重训 **71%**（1.43M/2e6，ETA ~47 min）。`eval_retrain` 142 点，近 10 次 **1044**，近 20 次 **1053**，近 5 次 **1046**，最新 **1085**。`train/q1` 172，0 NaN。
- RND `ty3cd6c9` 重训 **78%**（1.56M/2e6，ETA ~34 min）。`eval_retrain` 156 点，近 10 次 **1050**，近 20 次 **1044**，近 5 次 **1047**，最新 1049。`train/q1` 177，0 NaN。
- 后半段近窗再次打平。等终值。下一拍 RND 可能先写完。

## 2026-09-24  第 83 轮

临近结束。load **15**，不加卡。4/6/7 不碰。无 traceback。

- IOE `dkugp8mf` 重训 **82%**（1.64M/2e6，ETA ~28 min）。`eval_retrain` 164 点，近 10 次 **988**，近 20 次 **974**，最新 **1055**。近 12 点有 819 / 825，没有新的 <200。`train/q1` 170，0 NaN。
- RND `ty3cd6c9` 重训 **89%**（1.78M/2e6，ETA ~18 min）。`eval_retrain` 177 点，近 10 次 **1018**，近 20 次 **1025**，最新 1034。`train/q1` 184，0 NaN。
- 临近结束方差又大了。下一拍应该能拿到 RND 终值。

## 2026-09-24  第 84 轮

两份 kitchen from-ckpt 重训都写完了。load **14**，GPU0/1 已空，不加新卡。4/6/7 不碰。无 traceback。

- RND `ty3cd6c9`：**完成**。`eval_retrain` 200 点，最后一点 **877**，近 10 次 **997**，近 20 次 **983**，最高 **1272**。`train/q1` 最后 171，0 NaN。在线剥削头 874，探索头 793。
- IOE `dkugp8mf`：**完成**。`eval_retrain` 200 点，最后一点 **819**，近 10 次 **950**，近 20 次 **998**，最高 **1209**。`train/q1` 最后 163，0 NaN。在线剥削头 834，探索头 640。
- \(D_{\mathrm{on}}\) 两边都干净（0/1e6 动作 NaN）。对照成立。
- 按最后一点：RND 877 vs IOE 819。按近 20 次：983 vs 998。厨房单点波动 ~200，差在噪声里。**H2 这一对不成立**。H4 成立。n=1，先不铺第二对。

## 2026-09-24  第 85 轮

第一对已齐。load 掉到 12，GPU0/1 空，从同一份 kitchen ckpt 起了第二对（不铺半人马，不碰 4/6/7，不建环境）。

- GPU0 IOE s2 `3de4ppuu`：tmux `oorl-ioe-kitchen-ioe-s2`，`--no-offline-bonus`，buffer `ioe_seed2.npz`。online **1%**（7k，~82 it/s）。已过 5116。Q 170–198，**0 NaN**。`nonfinite_rate=0`，bonus 非 0。加载 eval **600** / 探索 220。
- GPU1 RND s1 `n0lqs61o`：tmux `oorl-ioe-kitchen-rnd-s1`，buffer `rnd_seed1.npz`。online **1%**（7k，~90 it/s）。已过 5116。Q 172–197，**0 NaN**。加载 eval **713** / 探索 190。
- 无 traceback。load 起来到 ~18，不再加卡。第一对终值不变。

## 2026-09-24  第 86 轮

第二对健康。load **15**，不加卡。4/6/7 不碰。无 traceback。第一对终值不动。

- IOE s2 `3de4ppuu` online **9%**（85k，ETA ~3.1 h）。Q 126–196，**0 NaN**。`nonfinite_rate=0`，bonus 最后 0.112。eval 9 次全有限：`600, 766, 446, 216, 681, 683, 839, 833, **747**`。rollout **130/190 非 0**（max 1032）。
- RND s1 `n0lqs61o` online **9%**（89k，ETA ~2.8 h）。Q 120–195，**0 NaN**。eval 9 次全有限：`713, 766, 793, 63, 752, 805, 761, 86, **786**`。63 / 86 后面立刻回来，不是崩。rollout **118/199 非 0**（max 994）。
- 和第一对早期一样，在线剥削头抖动大。等 `eval_retrain`。

## 2026-09-24  第 87 轮

第二对健康。load **13**，不加卡。4/6/7 不碰。无 traceback。第一对终值不动。

- IOE s2 `3de4ppuu` online **18%**（179k，ETA ~3.0 h）。Q 115–196，**0 NaN**。`nonfinite_rate=0`，bonus 最后 0.149。eval 18 次全有限，最新 **810**，最高 839，近 10 次 **777**。rollout **327/399 非 0**（max 1032）。
- RND s1 `n0lqs61o` online **19%**（187k，ETA ~2.6 h）。Q 113–195，**0 NaN**。eval 19 次全有限，最新 **779**，最高 **878**，近 10 次 **751**。63 / 86 之后最低是 616。rollout **317/417 非 0**（max 1041）。
- 近窗 IOE 略高，样本还少。等 `eval_retrain`。

## 2026-09-24  第 88 轮

第二对健康。load **15**，不加卡。4/6/7 不碰。无 traceback。GPU0 1% 是卡在 eval。第一对终值不动。

- IOE s2 `3de4ppuu` online **27%**（270k，ETA ~2.1 h）。Q 115–196，**0 NaN**。`nonfinite_rate=0`，bonus 最后 0.068。eval 27 次全有限，最新 **818**，最高 857，近 10 次 **816**。rollout 窗口 **439/500 非 0**（max 1046）。
- RND s1 `n0lqs61o` online **28%**（282k，ETA ~2.3 h）。Q 113–195，**0 NaN**。eval 29 次全有限，最新 **846**，最高 878，近 10 次 **786**。rollout 窗口 **426/500 非 0**（max 1070）。
- 近窗 IOE 更稳（816 vs 786），最新点 RND 更高。仍是在线剥削头，等 `eval_retrain`。

## 2026-09-24  第 89 轮

第二对健康。load **18**，不加卡。4/6/7 不碰。无 traceback。第一对终值不动。

- IOE s2 `3de4ppuu` online **36%**（356k，ETA ~2.2 h）。Q 115–196，**0 NaN**。`nonfinite_rate=0`，bonus 最后 -0.036（可负，不是 NaN）。eval 36 次全有限，最新也是最高 **1042**，近 10 次 **883**。rollout 窗口 **455/500 非 0**（max 1076）。
- RND s1 `n0lqs61o` online **37%**（371k，ETA ~2.1 h）。Q 113–194，**0 NaN**。eval 37 次全有限，最新 797，最高 878，近 10 次 **838**。rollout 窗口 **438/500 非 0**（max 1070）。
- 近窗 IOE 更高（883 vs 838），而且打出了这对目前最高的在线剥削评估。仍等 `eval_retrain`。

## 2026-09-24  第 90 轮

第二对健康。load **14**，不加卡。4/6/7 不碰。无 traceback。第一对终值不动。

- IOE s2 `3de4ppuu` online **45%**（447k，ETA ~1.8 h）。Q 120–186，**0 NaN**。`nonfinite_rate=0`，bonus 最后 0.070。eval 45 次全有限，最新 **1008**，最高 1042，近 10 次 **910**。rollout 窗口 **460/500 非 0**（max 1327）。
- RND s1 `n0lqs61o` online **46%**（463k，ETA ~1.8 h）。Q 113–189，**0 NaN**。eval 47 次全有限，最新 850，最高 **979**，近 10 次 **849**。rollout 窗口 **446/500 非 0**（max 1070）。
- 近窗 IOE 仍高（910 vs 849）。仍是在线剥削头，等 `eval_retrain`。

## 2026-09-24  第 91 轮

第二对健康。load **31**，不加卡。4/6/7 不碰。无 traceback。第一对终值不动。

- IOE s2 `3de4ppuu` online **54%**（537k，ETA ~1.6 h）。Q 120–186，**0 NaN**。`nonfinite_rate=0`，bonus 最后 0.077。eval 54 次全有限，最新 806，最高 1042，近 10 次 **880**。rollout 窗口 **464/500 非 0**（max 1327）。
- RND s1 `n0lqs61o` online **56%**（556k，ETA ~1.4 h）。Q 113–189，**0 NaN**。eval 56 次全有限，最新 **942**，最高 **981**，近 10 次 **871**。rollout 窗口 **449/500 非 0**（max 1070）。
- 近窗打平（880 vs 871）。最新点 RND 更高。仍等 `eval_retrain`。

## 2026-09-24  第 92 轮

第二对健康。load **18**，不加卡。4/6/7 不碰。无 traceback。第一对终值不动。

- IOE s2 `3de4ppuu` online **62%**（622k，ETA ~75 min）。Q 120–186，**0 NaN**。`nonfinite_rate=0`，bonus 最后 0.088。eval 63 次全有限，最新 855，最高 1042，近 10 次 **884**。rollout 窗口 **466/500 非 0**（max 1327）。
- RND s1 `n0lqs61o` online **64%**（644k，ETA ~75 min）。Q 113–189，**0 NaN**。eval 65 次全有限，最新 813，最高 **1024**，近 10 次 **909**。rollout 窗口 **460/500 非 0**（max 1291）。
- 近窗换成 RND 更高（909 vs 884）。领先继续倒。等 `eval_retrain`。

## 2026-09-24  第 93 轮

第二对健康。load **23**，不加卡。4/6/7 不碰。无 traceback。第一对终值不动。

- IOE s2 `3de4ppuu` online **71%**（710k，ETA ~55 min）。Q 120–186，**0 NaN**。`nonfinite_rate=0`，bonus 最后 0.184。eval 71 次全有限，最新 **964**，最高 **1048**，近 10 次 **913**。rollout 窗口 **467/500 非 0**（max 1321）。
- RND s1 `n0lqs61o` online **73%**（734k，ETA ~52 min）。Q 113–189，**0 NaN**。eval 74 次全有限，最新 **1005**，最高 **1036**，近 10 次 **902**。rollout 窗口 **461/500 非 0**（max 1291）。
- 近窗打平（913 vs 902）。大约一小时进重训。

## 2026-09-24  第 94 轮

第二对健康。load **24**，不加卡。4/6/7 不碰。无 traceback。还没有新 `D_on`。第一对终值不动。

- IOE s2 `3de4ppuu` online **80%**（801k，ETA ~40 min）。Q 120–186，**0 NaN**。`nonfinite_rate=0`，bonus 最后 0.172。eval 81 次全有限，最新也是最高 **1056**，近 10 次 **961**。rollout 窗口 **468/500 非 0**（max 1321）。
- RND s1 `n0lqs61o` online **83%**（828k，ETA ~32 min）。Q 113–189，**0 NaN**。eval 83 次全有限，最新 779，最高 1036，近 10 次 **860**。rollout 窗口 **461/500 非 0**（max 1304）。
- 近窗 IOE 更高（961 vs 860）。下一拍 RND 应该先写 `D_on`。

## 2026-09-24  第 95 轮

第二对健康。load **21**，不加卡。4/6/7 不碰。无 traceback。还没有新 `D_on`。第一对终值不动。

- IOE s2 `3de4ppuu` online **88%**（880k，ETA ~27 min）。Q 120–186，**0 NaN**。`nonfinite_rate=0`，bonus 最后 0.116。eval 89 次全有限，最新 957，最高 **1096**，近 10 次 **1006**。rollout 窗口 **469/500 非 0**（max 1321）。
- RND s1 `n0lqs61o` online **92%**（915k，ETA ~16 min）。Q 113–189，**0 NaN**。eval 92 次全有限，最新 934，最高 1036，近 10 次 **865**。rollout 窗口 **464/500 非 0**（max 1304）。
- 近窗 IOE 更高（1006 vs 865）。下一拍应该能看到 RND 写 `D_on` 并进重训。

## 2026-09-24  第 96 轮

RND 已写出 \(D_{\mathrm{on}}\) 并进重训。load **22**，不加卡。4/6/7 不碰。无 traceback。第一对终值不动。

- RND s1 `n0lqs61o`：`rnd_seed1.npz` **457M**。**动作 0/1e6 NaN**。回合回报 **648 ± 284**（2084 非 0，max 1335）。在线剥削头终值 **1072**（101 次全有限，近 10 次 933）。重训 **0%**，`eval_retrain` 第一点 0。重训 `train/q1` 1.5→76，有限。
- IOE s2 `3de4ppuu` online **96%**（961k，ETA ~7 min）。Q / IOE **0 NaN**，`nonfinite_rate=0`。eval 97 次全有限，最新 **1030**，最高 1096，近 10 次 **988**。
- 第二对 RND 的 `D_on` 和第一对一样干净。等 IOE 写出 buffer 和两边 `eval_retrain`。

## 2026-09-24  第 97 轮

两边都写出 \(D_{\mathrm{on}}\) 并进重训。load **14**，不加卡。4/6/7 不碰。无 traceback。第一对终值不动。

- IOE s2 `3de4ppuu`：`ioe_seed2.npz` **457M**。**动作 0/1e6 NaN**，观测 [-10.6, 13.6]，奖励 \([0,4]\)。回合回报 **675 ± 281**（2120 非 0，max 1327）。在线剥削头终值 **1085**（101 次全有限，近 10 次 1000，最高 1096）。重训 **3%**（59k/2e6，ETA ~2.5 h）。`eval_retrain` 5 点：`0, 0, 705, 790, 0`。`train/q1`~175，`nonfinite_rate=0`。
- RND s1 `n0lqs61o`：`rnd_seed1.npz` 仍干净。在线剥削头终值 **1072**。重训 **9%**（178k/2e6，ETA ~2.3 h）。`eval_retrain` 17 点：`0, 0, 0, 226, 699, 546, 794, 516, 568, 797, 756, 355, 790, 1119, 720, 1092, **829**`。近 10 次 **754**，最高 **1119**。`train/q1`~176。
- 两边都在爬，Q 有限。进度不对齐，等终值再比 H2。

## 2026-09-24  第 98 轮

两边都在重训前段。load **17**，不加卡。4/6/7 不碰。无 traceback。第一对终值不动。`D_on` 仍是 0 NaN。

- IOE s2 `3de4ppuu` 重训 **6%**（112k/2e6，ETA ~2.2 h）。`eval_retrain` 11 点：`0, 0, 705, 790, 0, 805, 788, 884, 816, 0, **741**`。7/11 非 0，最高 884。`train/q1` 197，0 NaN。`nonfinite_rate=0`。
- RND s1 `n0lqs61o` 重训 **12%**（231k/2e6，ETA ~2.0 h）。`eval_retrain` 23 点，近 10 次 **940**，近 5 次 **974**，最高 1119，最新 **888**。20/23 非 0。`train/q1` 179，0 NaN。
- RND 近窗已经到 ~940，IOE 还在早期抖动。进度差一截，等终值再比 H2。

## 2026-09-24  第 99 轮

两边都在重训前中段。load **14**，不加卡。4/6/7 不碰。无 traceback。第一对终值不动。`D_on` 仍是 0 NaN。

- IOE s2 `3de4ppuu` 重训 **17%**（336k/2e6，ETA ~2.1 h）。`eval_retrain` 33 点，近 10 次 **1151**，近 20 次 **1086**，最高也是最新 **1234**。28/33 非 0；5 个 0 都在前 12 点。`train/q1` 180，0 NaN。`nonfinite_rate=0`。
- RND s1 `n0lqs61o` 重训 **23%**（460k/2e6，ETA ~2.0 h）。`eval_retrain` 46 点，近 10 次 **1077**，近 20 次 **1096**，最高 **1259**，最新 **1205**。43/46 非 0。`train/q1` 174，0 NaN。
- 近 20 次打平在 ~1090。两边都比第一对终窗平台更高。等终值再比 H2。

## 2026-09-24  第 100 轮

两边都在重训中段。load **18**，不加卡。4/6/7 不碰。无 traceback。第一对终值不动。`D_on` 仍是 0 NaN。GPU1 1% 是卡在 eval。

- IOE s2 `3de4ppuu` 重训 **28%**（561k/2e6，ETA ~1.9 h）。`eval_retrain` 56 点，近 10 次 **1157**，近 20 次 **1171**，最高 **1311**，最新 1096。51/56 非 0。`train/q1` 179，0 NaN。`nonfinite_rate=0`。
- RND s1 `n0lqs61o` 重训 **34%**（690k/2e6，ETA ~1.5 h）。`eval_retrain` 69 点，近 10 次 **1080**，近 20 次 **1111**，最高 **1311**，最新 **1124**。66/69 非 0。`train/q1` 168，0 NaN。
- 近窗 IOE 略高（1171 vs 1111）。平台稳住了。等终值再比 H2。

## 2026-09-24  第 101 轮

两边都在重训中后段。load **13**，不加卡。4/6/7 不碰。无 traceback。第一对终值不动。`D_on` 仍是 0 NaN。GPU0/1 1% 是卡在 eval。

- IOE s2 `3de4ppuu` 重训 **39%**（780k/2e6，ETA ~1.6 h）。`eval_retrain` 78 点，近 10 次 **1195**，近 20 次 **1187**，最高 **1324**，最新 **1273**。73/78 非 0。`train/q1` 184，0 NaN。`nonfinite_rate=0`。
- RND s1 `n0lqs61o` 重训 **45%**（910k/2e6，ETA ~1.4 h）。`eval_retrain` 91 点，近 10 次 **1148**，近 20 次 **1132**，最高 **1311**，最新 1099。88/91 非 0。`train/q1` 173，0 NaN。
- 近窗 IOE 仍略高（1187 vs 1132）。等终值再比 H2。

## 2026-09-24  第 102 轮

两边过半。load **14**，不加卡。4/6/7 不碰。无 traceback。第一对终值不动。`D_on` 仍是 0 NaN。

- IOE s2 `3de4ppuu` 重训 **50%**（1.00M/2e6，ETA ~1.6 h）。`eval_retrain` 100 点，近 10 次 **1177**，近 20 次 **1146**，最高 **1324**，最新 1116。95/100 非 0。近窗有一次 865，随后回来。`train/q1` 178，0 NaN。`nonfinite_rate=0`。
- RND s1 `n0lqs61o` 重训 **57%**（1.14M/2e6，ETA ~1.1 h）。`eval_retrain` 113 点，近 10 次 **1108**，近 20 次 **1126**，最高 **1335**，最新 **1166**。110/113 非 0。`train/q1` 168，0 NaN。
- 近 20 次接近（1146 vs 1126）。等终值再比 H2。

## 2026-09-24  第 103 轮

两边进入后半段。load **14**，不加卡。4/6/7 不碰。无 traceback。第一对终值不动。`D_on` 仍是 0 NaN。

- IOE s2 `3de4ppuu` 重训 **62%**（1.24M/2e6，ETA ~60 min）。`eval_retrain` 124 点，近 10 次 **1192**，近 20 次 **1162**，最高 **1324**，最新 **1259**。119/124 非 0。`train/q1` 178，0 NaN。`nonfinite_rate=0`。
- RND s1 `n0lqs61o` 重训 **68%**（1.37M/2e6，ETA ~56 min）。`eval_retrain` 137 点，近 10 次 **1098**，近 20 次 **1094**，最高 **1335**，最新 1089。134/137 非 0。后 15 点都在 1057–1125。`train/q1` 174，0 NaN。
- 近窗 IOE 更高（1162 vs 1094）。RND 后半段更贴。等终值再比 H2。

## 2026-09-24  第 104 轮

临近结束。load **18**，不加卡。4/6/7 不碰。无 traceback。第一对终值不动。`D_on` 仍是 0 NaN。

- IOE s2 `3de4ppuu` 重训 **74%**（1.49M/2e6，ETA ~46 min）。`eval_retrain` 148 点，近 10 次 **1125**，近 20 次 **1148**，最高 **1324**，最新 1094。143/148 非 0。`train/q1` 178，0 NaN。`nonfinite_rate=0`。
- RND s1 `n0lqs61o` 重训 **81%**（1.62M/2e6，ETA ~29 min）。`eval_retrain` 161 点，近 10 次 **1067**，近 20 次 **1068**，最高 **1335**，最新 **897**（回落）。158/161 非 0。`train/q1` 162，0 NaN。
- 近窗 IOE 更高（1148 vs 1068）。RND 897 是回落不是崩。下一拍 RND 可能先写完。

## 2026-09-24  第 105 轮

临近结束。load **15**，不加卡。4/6/7 不碰。无 traceback。第一对终值不动。`D_on` 仍是 0 NaN。

- IOE s2 `3de4ppuu` 重训 **86%**（1.73M/2e6，ETA ~21 min）。`eval_retrain` 173 点，近 10 次 **1097**，近 20 次 **1113**，最高 **1324**，最新 1043。168/173 非 0。`train/q1` 173，0 NaN。`nonfinite_rate=0`。
- RND s1 `n0lqs61o` 重训 **93%**（1.86M/2e6，ETA ~11 min）。`eval_retrain` 186 点，近 10 次 **1050**，近 20 次 **1058**，最高 **1335**，最新 **1091**。183/186 非 0。897 已回来；近窗还有 821 / 856 / 928。`train/q1` 160，0 NaN。
- 近窗 IOE 仍高（1113 vs 1058）。下一拍应该能拿到 RND 终值。

## 2026-09-24  第 106 轮

RND 写完了。IOE 还在最后一次 eval。load **13**，不加卡。4/6/7 不碰。无 traceback。第一对终值不动。`D_on` 仍是 0 NaN。GPU1 已空。

- RND s1 `n0lqs61o`：**完成**。`eval_retrain` 200 点，最后一点 **1118**，近 10 次 **1060**，近 20 次 **1068**，最高 **1335**。197/200 非 0。`train/q1` 164，0 NaN。在线剥削头 1044，探索头 833。
- IOE s2 `3de4ppuu` 重训 **99%**（1.97M/2e6）。GPU0 1% 是卡在 eval。`eval_retrain` 197 点，近 10 次 **1127**，近 20 次 **1135**，最高 **1324**，最新 **1128**。192/197 非 0。`train/q1` 171，0 NaN。`nonfinite_rate=0`。
- 第二对 RND 终值 1118，比第一对 877 高一截。等 IOE 终值再比 H2。不铺第三对。

## 2026-09-24  第 107 轮

第二对写完了。load **14**，GPU0/1 已空，不加卡。4/6/7 不碰。无 traceback。不铺第三对、不铺半人马。

- IOE s2 `3de4ppuu`：**完成**。`eval_retrain` 200 点，最后一点 **1084**，近 10 次 **1114**，近 20 次 **1133**，最高 **1324**。195/200 非 0。`train/q1` 169，0 NaN。`nonfinite_rate=0`。在线剥削头 **1112**，探索头 868。
- RND s1 `n0lqs61o`：终值不变。最后一点 **1118**，近 10 次 1060，近 20 次 1068，最高 1335。
- 按最后一点：RND 1118 vs IOE 1084。按近 20 次：1068 vs 1133。差都在厨房噪声里。两对合计 **不支持 H2**。H4 成立。seed 间平台（第一对 ~980 vs 第二对 ~1100）比方法差更大。

## 2026-09-24  第 108 轮

两对都已停。load **14**，GPU0/1 空，不加卡。4/6/7 不碰。无 traceback。CPU 对了四份干净 \(D_{\mathrm{on}}\)。

- 四份都是 1e6、动作 0 NaN。
- 第一对：RND 665±259 vs IOE 645±268。obs_mmd2 **0.016**，act_mmd2 **0.002**，obs_mean_l2 0.48，act_mean_l2 0.07。
- 第二对：RND 648±284 vs IOE 675±281。obs_mmd2 **0.008**，act_mmd2 **0.002**，obs_mean_l2 0.48，act_mean_l2 0.08。
- 采集分布几乎重合，解释了主指标打平。H3 要占卡，这轮不做。终值表不动。

## 2026-09-24  第 109 轮

无训练作业。load **12**，GPU0–5 空，6/7 仍有别人的显存。不加卡。四份 \(D_{\mathrm{on}}\) 两两 MMD：

- 同对 IOE–RND：obs 0.015 / 0.006。
- 同方法跨 seed：RND 0.012，IOE 0.007。
- 跨对跨方法最小是 IOE s1 vs RND s1（0.002）。
- 方法差 ≤ seed 差。p90 第一对 835–938、第二对 1020–1033，和重训平台高低一致。终值表不动。H3 仍不做。

## 2026-09-24  第 110 轮

无训练作业。load **13**，GPU0–5 空，6/7 仍有别人的显存。不加卡。不铺半人马新作业。CPU 对了六份半人马 \(D_{\mathrm{on}}\)。

- 六份都是 1e6、动作 0 NaN。探索者回合 9662–10348。
- 公平对：RND0–IOE1 obs_mmd2 **0.0003**；RND1–IOE2 **0.0000**。跨 seed 也是 \(10^{-4}\)。
- 半人马和厨房同一结论：方法几乎不改 \(D_{\mathrm{on}}\)，主指标打平说得通。终值表不动。H3 仍不做。

## 2026-09-24  第 111 轮

无训练作业。load **14**，GPU0–5 空，6/7 仍有别人的显存。不加卡。从本地 `.wandb` 复核四条完整曲线，不看 summary。

- 第一对终值核对无误：RND 877 / last20 983 / 全程均值 **1007**；IOE 819 / last20 998 / 全程均值 **979**。
- 第二对无误：RND 1118 / last20 1068 / 全程均值 **1048**；IOE 1084 / last20 1133 / 全程均值 **1099**。
- IOE bonus 两次都在干活：均值 0.094 / 0.100，0 个恰好 0，约 98% 为正，`nonfinite_rate=0`。不是 sanitizer 把 IOE 关了。
- 全程均值 n=2：RND **1028** vs IOE **1039**。更打平。H3 仍不做。

## 2026-09-24  第 112 轮

无训练作业。load **19**，不加卡。4/6/7 不碰。半人马完整曲线复核（200 点，不是 summary）：

- 最后一点仍是 RND 15420 / 15548 / 15537，IOE 15396 / 15402。
- 近 20 次：RND **15431 / 15490 / 15400**（均 15440），IOE **15289 / 15407**（均 15348）。
- 全程均值：RND **14428 / 14509 / 14373**（均 14437），IOE **14405 / 14548**（均 14477）。
- 全程均值 IOE 略高 40，远小于 seed 跨度。H2 仍不成立。厨房终值不动。

## 2026-09-24  第 113 轮

无训练作业。load **15**，GPU0–5 空，6/7 仍有别人的显存。不加卡。4/6/7 不碰。CPU 从四份干净厨房 \(D_{\mathrm{on}}\) 重算物体占用。

- 存盘奖励直方图 ≈ persistent +n。四条都卡在微波炉+水壶：步级 n=2 约 44–51%，n=4 < 0.4%。
- 步占用：微波炉 78–80%，水壶 53–59%，下炉第一对 7% / 第二对 10%，电灯第一对 2% / 第二对 3–5%。
- 回合曾到 n=3：第一对 RND 16.6% / IOE 13.5%；第二对 RND 18.2% / IOE 25.6%。第二对 3 任务更多，对上平台 ~1100 vs ~980。
- 后半段回报都涨（约 550→740）。方法几乎不改采到哪几个物体。这就是主指标打平的数据原因。
- H3 作业仍不做。终值表不动。

## 2026-09-24  第 114 轮

无训练作业。瞬时 load **5**，15 分钟均值仍 ~12。GPU0–5 空，6/7 仍有别人的显存。不加卡。4/6/7 不碰。CPU 对了 Minari \(D_{\mathrm{off}}\)（156560 步 / 621 回合）。

- \(D_{\mathrm{off}}\) 步占用：微波炉 48%、水壶 39%、下炉 **34%**、电灯 **15%**。n=3 占 9.8%，43% 回合到过 3 任务，0 个到 4。flat obs 与 `achieved_goal` 一致。
- 线上四条反过来：微波炉 78–80%、水壶 53–59%、下炉 7–10%、电灯 2–5%。到过 3 任务的回合只有 14–26%。
- 探索者在重复简单两任务，并把 \(D_{\mathrm{off}}\) 里并不稀有的下炉 / 电灯冲淡。IOE / RND 都这样。主指标打平说得通。
- 四份公平 \(D_{\mathrm{on}}\) 动作仍是 0 NaN。终值表不动。不铺第三对。

## 2026-09-24  第 115 轮

无训练作业。load **9 / 12 / 12**。GPU0–5 空，6/7 仍有别人的显存。不加卡。4/6/7 不碰。CPU 看了下炉 / 电灯的距离，不只看完成球。

- 两个稀有物体都是双峰：要么在休息位（下炉 ~0.88，电灯 ~0.69），要么进 0.3 完成球。线下离开休息位就几乎完成。
- 线上电灯 p10 仍是 0.64–0.68（休息位）；下炉 p10 0.30–0.42，也进不去完成球。不是差一点点。
- natural 50/50 batch 把下炉从 33.6% 冲到 20–22%，电灯从 14.7% 冲到 8–10%。IOE / RND 一样。
- 终值表不动。不铺第三对。

## 2026-09-24  第 116 轮（文献，不是新作业）

无训练作业。用户指出：训练时不该空转，应同时查文献。本轮把公式、占用数字和论文对上，写进 `ioe_method.md` §8。不加卡。

- **H2 前提错了。** Fu / Gupta：kitchen mixed 是拼接，不是缺物体。OOO 原文难探索 = 从 \(D_{\mathrm{off}}\) 挖掉目标邻域。HC medium 更不缺。
- **影响函数不能当远程采集信号。** Hampel / Koh–Liang / Hu IIF 都是对已有 \(z\) 打分。电灯线上 p10 停在休息位，那些 \(z\) 不在 batch 里。
- **局部一阶会强化当前两任务。** \(w\) 压掉 OOD 伸手动作。Basu (ICLR 2021) 说深度网影响脆；H1 过、H2 不过说得通。
- **RND 机制不同、占用一样。** 常量物体维没有新奇性。
- **下一代理要带 \(\hat u_{\mathrm{off}}-\hat u_{\mathrm{on}}\)**，见方法文 8.6。不铺第三对、不铺半人马、不做独立 H3。

## 2026-09-24  第 117 轮

无训练作业。load **14**。GPU6/7 仍有别人的显存。不加卡。CPU 把 \(I_{\mathrm{mix}}\) 的占用差算在四份 \(D_{\mathrm{on}}\) 上。

- 只微波炉+水壶：线下 11.2%，线上 42–50%。
- 有下炉或电灯：线下 41.5%，线上 8.7–14.2%。
- \(\max(0,\hat u_{\mathrm{off}}-\hat u_{\mathrm{on}})\)：微波炉 / 水壶为 0；下炉 0.24–0.27；电灯 0.10–0.13。
- 简单两任务步上混合项是 0；稀有步约 0.20–0.24。假说在占用上成立，还没改训练。终值表不动。

## 2026-09-24  第 118 轮

无训练作业。load **14**。不加卡。CPU 拆了四种三任务组合。

- 线下步级：微波炉+下炉+电灯 3.3%（最高），水壶+下炉+电灯 2.4%，另外两个约 2%。42.7% 回合到过 3 任务。
- 线上几乎只有微波炉+水壶+下炉（4–7%）和少量+电灯（1–4%）。不含简单对的两种三任务 ≤0.17%。
- 拼接缺的是「下炉+电灯配一个简单物体」，不是再堆微波炉+水壶。IOE / RND 一样。终值表不动。

## 2026-09-24  第 119 轮

无训练作业。load **15**。不加卡。用上一轮的 triples 缓存补齐六种恰好两任务组合。

- 线下：微波炉+水壶 11.2%，微波炉+下炉 **10.2%**，水壶+下炉 8.4%。
- 线上：微波炉+水壶 42–50%；微波炉+下炉只剩 1.0–2.3%；其余含电灯 / 下炉的对 <0.5%。
- 第二常见的线下拼接对几乎被冲掉。终值表不动。

## 2026-09-24  第 120 轮

无训练作业。load **19**，GPU0 现有别人的 12G。不加卡。CPU 看了前后半段和完成顺序。

- 线下先开微波炉（对下炉 92%，对水壶 100%）。线上也是 100% 先开微波炉。
- 线上恰好微波炉+水壶：35–40% → **46–61%**。恰好微波炉+下炉：1.6–3.1% → **0.3–1.5%**。
- 后半段不是在学拼接，是把简单对堆厚。终值表不动。

## 2026-09-24  第 121 轮

无训练作业。load **14**，GPU0/6/7 有别人的显存。不加卡。CPU 算了 \(P(\text{其它}\mid\text{微波炉})\) 和间隔步数。

- 线下：70% 回合到过下炉；开了微波炉后 62% 开下炉、40% 开水壶。中位间隔：水壶 48，下炉 **75**，电灯 126。
- 线上：开了微波炉后 78–84% 开水壶、16–24% 开下炉。中位间隔：水壶 42–43，下炉 **126–130**。
- 水壶接得一样快，下炉慢一倍还大多接不上。终值表不动。

## 2026-09-24  第 122 轮

无训练作业。load **14**，GPU0/6/7 有别人的显存。不加卡。CPU 看了开微波炉之后 75 步（线下到下炉的中位间隔）。

- 线下：窗口内 29.9% 碰到下炉，最小距离 p10 **0.013**。恰好 MK 占窗口 13%。
- 线上：窗口内 1.0–2.5% 碰到下炉，最小距离 p10 **0.88**（休息位）。恰好 MK 占窗口 30–33%。
- 关键窗口里线上连靠近都没有。终值表不动。

## 2026-09-24  第 123 轮

无训练作业。load **12**，GPU0/6/7 有别人的显存。不加卡。CPU 看了开微波炉之后物体距离对时间。

- t=0 两边同一位姿：水壶 0.41，下炉 0.88。
- 线下中位：水壶一直 0.41；下炉 t=150 掉到 0.23。p10 在 t=75 已到 0.10。
- 线上中位：水壶 t=75 到 0.13–0.16；下炉到 t=200 仍是 0.88。p10 到 t=100 仍是休息位。
- 线下开过微波炉的回合里只有 13% 同时有水壶+下炉。线上先锁 MK，之后 93–94% 的步仍停在 MK。
- 分叉发生在同一个开微波炉状态之后。终值表不动。

## 2026-09-24  第 124 轮

无训练作业。load **12**，GPU0/6/7 有别人的显存。不加卡。CPU 看了开微波炉时的机械臂 qpos 和随后 10 步动作。

- 物体位姿 t=0 相同，臂位不是。线下水壶模态 vs 下炉模态臂位 L2 **0.39**（154 vs 189）。
- 线上臂位从 t=0 就贴水壶模态（0.07–0.19），离下炉模态 0.24–0.42；t=50 变成 0.19–0.24 vs 1.65–1.78。
- 头 10 步动作同样更近水壶模态（0.06–0.14 vs 0.23–0.32）。
- 到达微波炉完成态时已经落在 \(D_{\mathrm{off}}\) 的水壶切片上。终值表不动。

## 2026-09-24  第 125 轮

无训练作业。load **18**，GPU0/6/7 有别人的显存。不加卡。CPU 对开微波炉时的臂位做了线下最近邻。

- 线下先验：水壶 40% / 下炉 49%。线上最近邻：水壶 52–56% / 下炉 30–35%。只有轻度偏斜。
- 最近邻距离中位 0.06–0.07。开微波炉前 10 步两种线下模态间距只有 0.05。
- 落到下炉近邻上之后，线上仍 76–79% 去水壶、3–6% 去下炉。
- 平均臂位贴水壶模态，但分叉是开微波炉之后的动作，不是状态到不了。终值表不动。

## 2026-09-24  第 126 轮

无训练作业。load **14**，GPU0/6/7 有别人的显存。不加卡。CPU 比了开微波炉后头 10 步动作对近邻续步 vs 两个线下模态。

- 下炉近邻上：到近邻续步中位 0.43–0.56，到水壶模态 0.25–0.29，到下炉模态 0.32–0.40。
- 68–81% 更近水壶模态而不是这位近邻。随后 76–79% 去水壶。
- 不是跟着局部演示拼，是全局水壶策略盖过下炉续步。终值表不动。

## 2026-09-24  第 127 轮

无训练作业。load **16**，GPU0/6/7 有别人的显存。不加卡。CPU 算了开微波炉后按下一步物体的剩余占用积分。

- 线下：先水壶剩余 \(\sum n\) **402**，先下炉 **322**。先水壶 71% 会到第 3 个（电灯 61 / 下炉 49），先下炉只有 46%。
- 下炉更常见，但 \(J\) 更低。\(Q\) / \(I_\pi\) 应偏向水壶。
- 线上选对了第二个，剩余积分 772–799 vs 561–643；到第 3 个从线下 71% 掉到 19–36%。
- 漏的是第三个（多半电灯），不是「没去更常见的下炉」。终值表不动。

## 2026-09-24  第 128 轮

无训练作业。load **10**，GPU0/6/7 有别人的显存。不加卡。CPU 看了第一次锁 MK 之后的第三条。

- 线下 154 个 MK：100 步内 25% 电灯、32% 下炉，电灯 p10 **0.009**。
- 线上约 1600 个 MK：100 步内 1.1–2.4% 电灯、10–15% 下炉，电灯 p10 **0.65–0.68**。69–78% 不再接第三个。
- 线上接到第三个剩余 \(\sum n\) 900–940，停在 MK 664–684。终值表不动。

## 2026-09-24  第 129 轮

无训练作业。load **17**，GPU0/6/7 有别人的显存。不加卡。CPU 把 \(I_{\mathrm{mix}}\) 的 \(g_i\) 套在锁 MK 后靠近电灯的步上。

- 线下 61 条接到电灯的回合：627 步正在靠近，\(g\)-权重 **全是 0**；进球之后才是 0.11。
- 线上真接到的回合里，接近段上 \(g\) 也只有 2–11% 为正（多半因为已经有下炉）。
- \(I_{\mathrm{mix}}\) 打不着接近段。\(I_{\mathrm{pot}}=\delta\cdot\mathrm{relu}(-\Delta d)\) 在这 627 步上全为正。终值表不动。

## 2026-09-24  第 130 轮

无训练作业。load **11**，GPU0/6/7 有别人的显存。不加卡。CPU 比了一步势和比休息位更近的势。

- 一步 \(\mathrm{relu}(-\Delta d)\)：线下接到/没接到 0.0048 / **0**；\(\varepsilon=10^{-4}\) 线上 1.6–3.2% 的步会假阳性。
- \(I_{\mathrm{rest}}\propto\max(0,0.69-d)\)：线下 0.238 / **0**；线上接到 0.34–0.38、没接到 0.009–0.014。
- `kitchen.py` 写下 `kitchen_imix_weight` / `kitchen_irest_weight`，单测过接近段。不改默认探索。终值表不动。

## 2026-09-24  第 131 轮

无训练作业。load **15**，GPU0/6/7 有别人的显存。不加卡。CPU 看了锁 MK 时 \(I_{\mathrm{rest}}\) 是不是已经离开 0。

- t=0：电灯距离中位和 p10 都是 0.6918，含线下随后会去拧灯的 61 个回合。\(I_{\mathrm{rest}}=0\) 占 100%。
- 头 10 步 \(\Delta d<0\) 也是 0%。离开休息位（gap>0.05）中位：线下成功 **80** 步，线上成功 102–120。
- \(I_{\mathrm{rest}}\) 只能维持接近，不能启动。终值表不动。

## 2026-09-24  第 132 轮

无训练作业。load **6**，GPU0/6/7 有别人的显存。不加卡。CPU 看了锁 MK 后、电灯未动时的臂位。

- 线下两种模态臂位间距只有 0.14–0.22（t=0–60），电灯物体仍是 0.69。
- 线上 t=40 最近邻落在去电灯模态的比例 **38–41%**，就是先验 40%。
- 线上平均臂位离两种线下续步都有 0.3–0.6。不是走廊没采到。终值表不动。

## 2026-09-24  第 133 轮

无训练作业。load **5**，GPU0/6/7 有别人的显存。不加卡。CPU 按采集顺序把锁 MK 的回合切成四段。

- 线上后 1/4 的 p3 是前 1/4 的 2–3 倍（10–16% → 26–53%）。不是越采越塌。
- 多出来的第三条是下炉（后段 22–36%）。电灯只有 IOE s2 后段到 22%，其余 4–10%。
- 第二对 p3 更高，\(J\) 也更高。终值表不动。

## 2026-09-24  第 134 轮

无训练作业。load **12**，GPU0/6/7 有别人的显存。不加卡。wandb `history` 把四条 `eval_retrain` 切成前后各 100 点。

- 四条后半段都更高：+48 / +48 / +70 / +76。
- 后段 p3 更高的第二对，后半段 \(J\) 也更高（1083 / 1137 vs 1031 / 1003）。
- 最后一点仍是噪声。H2 不成立。终值表方向不变。

## 2026-09-24  第 135 轮

无训练作业。load **8**，GPU0/6/7 有别人的显存。不加卡。CPU 按回合编号切了 \(D_{\mathrm{off}}\) 技能块。

- 621 回合、12 种签名、26 段长度 ≥5。微波炉+水壶+下炉是 **一段 49**；微波炉+水壶+电灯是 **三段 19+22+20**。
- 锁 MK 后剩余积分下炉第三条更高。线上后段追的是下炉，不是没看见电灯块。终值表不动。

## 2026-09-24  第 136 轮

无训练作业。load **12**，GPU0/6/7 有别人的显存。不加卡。CPU 算了 50/50 步级混合在 MK 条件上的质量。

- \(D_{\mathrm{off}}\) MK 后只占 15% 步，\(P(n\ge 3\mid\mathrm{MK})=26.8\%\)。
- \(D_{\mathrm{on}}\) MK 后占 54–61% 步，\(P(n\ge 3\mid\mathrm{MK})=10–20\%\)。
- 混合后 MK 步的 **78–80%** 来自 \(D_{\mathrm{on}}\)，\(P(n\ge 3\mid\mathrm{MK})\) 掉到 14–21%。
- 只混后 1/4 也只有 16–29%。终值表不动。

## 2026-09-24  第 137 轮

无训练作业。load **13**，GPU0/6/7 有别人的显存。不加卡。核对了 `buffer.py`：kitchen 配的是 **natural**，不是固定 0.5。

- 重训 \(\rho_{\mathrm{off}}=156560/1156560=\) **0.135**。
- MK 步里 \(D_{\mathrm{on}}\) 份额 **96%**，\(P(n\ge 3\mid\mathrm{MK})=11–20\%\)（线下 26.8%）。
- MK 均衡要 \(\alpha^\star=0.20–0.22\)。上一轮 50/50 的 78–80% 是反事实。
- `eval_retrain` 前后半段是冻结混合上的收敛。终值表不动。

## 2026-09-24  第 138 轮

无训练作业。load **9**，GPU0/6/7 有别人的显存。不加卡。wandb 四条 `train/offline_ratio` 各 500 点，全是 **0.1354**。

- 当时按终值 \(f_{\mathrm{MK,on}}=0.57\) 反推：MK 线上份额过 50% 只要 4.2 万步。第 139 轮用真实前缀更正：早期 \(f_{\mathrm{on}}\) 没那么高，份额过半要 9–12 万；质量掉得更早。
- 终值表不动。

## 2026-09-24  第 139 轮

无训练作业。load **13**，GPU0/6/7 有别人的显存（GPU7 44%）。不加卡。CPU 按采集前缀重算 natural 混合的 MK 质量。

- 4.2 万步时真实 MK 份额只有 **8–28%**（RND s0 / IOE s1 / RND s1 / IOE s2 = 26 / 22 / 8 / 28），线上 p3 是 0 / 3.8 / 8.7 / 5.5%。
- 份额过 50%：**9.0–11.7 万**；过 80%：25.7–29.2 万；过 90%：45.9–49.4 万。
- 混合 p3 第一次低于线下 26.8%：只要 **0.26 / 0.46 / 1.68 / 0.58 万**步。槽底在 25–50 万，p3 **8.4–13%**，\(\mathbb{E}[n\mid\mathrm{MK}]\) ≈ 1.97（线下 2.27）。终值回到 10.8–19.9%。
- `rev_utd=1`：在线 88–91% 更新发生在份额过半之后；在线平均混合 p3 **11.0–15.0%**。加上 2e6 冻结重训，IQL 四分之三的更新都在冲淡后的 MK 上。
- 把 1e6 预训练 + 1e6 在线平均 + 2e6 重训加权，四条「看见的 MK-p3」是 0.204 / 0.180 / 0.155 / 0.149，和后 100 点 \(J\) 同序。H2 不成立。
- Song et al. 2023 / Ball et al. 2023 都要求线下份额不要消失；厨房 MK 切片终值只剩 4%。不改 \(\mathcal{A}_{\mathrm{ext}}\)。终值表不动。

## 2026-09-24  第 140 轮

无训练作业。load **6**，GPU0/7 有别人的显存，GPU6 已空。仍不碰 4/6/7，不加第三对。CPU 算了无条件混合 \(\mathbb{E}[n]\)，wandb 单键拉了四条 `eval/score`（各 102 点）。

- \(D_{\mathrm{off}}\) \(\mathbb{E}[n]=\) **1.360**。线上前 4.2 万步只有 0.41–0.63。混合 \(\mathbb{E}[n]\) 槽在 **10 万**（1.08–1.14），终值 **1.42–1.48**（超过线下）。
- 在线头 0–10 万最低（611–713），之后涨到 873–986，25–50 万 MK-p3 槽里**没有**回落。
- 重训后 100 点比在线末窗 **+158 / +82 / +199 / +151**（RND s0 / IOE s1 / RND s1 / IOE s2）。这是 OOO 从零重训的 lift，不是 IOE。H2 不成立。终值表不动。

## 2026-09-24  第 141 轮

无训练作业。load **8**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 拆了回合回报的 n=2 地板和 n≥3 盈余；wandb 单键拉了 `eval_explore/score`。

- 线上回合长 450，线下演示平均 252。clip2 四条都是 **606–633**；盈余 26.0 / 30.9 / 40.1 / 53.0，和重训平台同序。
- 线下 43% 到 3，其中不少不经 MK；线上 MK 后到 3 只有 19–36%（线下 71%）。接到时 \(t_3-t_{\mathrm{MK}}\) 仍是 90–101（线下 82）。
- 探索头 0–10 万 321–359，25–50 万 628–691（贴 clip2），末窗 719–804。H4 成立。H2 不成立。终值表不动。

## 2026-09-24  第 142 轮

无训练作业。load **10**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 把盈余拆成启动率 × 强度，并分开经 MK / 不经 MK。

- 接到之后的强度：线上 **185–214** / 回合，四条和四段都稳；盈余差来自 p3（4–6% → 22–42%）。
- 线下到 3 的 **58.5%** 不经 MK（155/265）。绝对 MK 后到 3：线下 **17.7%**，线上 13.5 / 16.5 / 18.3 / **26.4%**。第二对已经不低于线下这块。
- 若线上 MK 后也有 71% 接到，盈余会到 97–106（现在 26–53）。那是「少启动」，不是「接到也更弱」。
- 第一条多出来的物体：下炉远多于电灯。H2 不成立。终值表不动。

## 2026-09-24  第 143 轮

无训练作业。load **11**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 拆了线下 155 条不经 MK 的三任务。

- 签名只有 **MBL 87**、**KBL 68**。步级 3.30% / 2.41%，占线下 \(n\ge 3\) 步的 58%。
- 线上 MBL 步 0.03–0.17%，KBL ≤0.05%，进过 MBL 的回合 1–9 / 2223。
- natural 混合里 MBL 只剩 **0.5%** 步；混合 \(n\ge 3\) 的 83–92% 是线上 MK 后第三条。混合 \(P(n\ge 3)\) 0.063–0.112，和平台同序。H2 不成立。终值表不动。

## 2026-09-24  第 144 轮

无训练作业。load **15**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 看了 MBL/KBL 会不会先做 MK 再撤销。

- 线下 87 条 MBL：水壶从未进球，距离中位/p10 都是 **0.406**。68 条 KBL：微波炉从未进球，距离 **0.75**。MK→MBL / MK→KBL：**0**。
- 线上锁 MK 后撤销水壶 16–20%（278–313 回合），撤销微波炉 1–2%。MK→MBL 仍几乎是 0（只有 IOE s2 各 1 条）。
- 撤销不是切到 MBL。H2 不成立。终值表不动。

## 2026-09-24  第 145 轮

无训练作业。load **15**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 把「锁 MK 后水壶出球」分成抖动和真挪走。

- 线下 12 条全是抖动：\(k_{\max}\) 中位 0.308，出球 2.5 步。真挪走 **0**。
- 线上 16–20% 出球：抖动 7.5–10.7%（4–5 步，\(k_{\max}\) 0.316）；真挪走 **6.7–7.1%**（中位出球 300 步，\(k_{\max}\) 0.47–0.51）。
- 真挪走到 3 只有 2.8–7.4%，留下的 20–40%。不是 MBL。H2 不成立。终值表不动。

## 2026-09-24  第 146 轮

无训练作业。load **12**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 看了真撤销之后 300 步的炉/灯。

- 真撤销：\(\mathbb{E}[n]=1.24\)–1.30，66–77% 步是 n=1。下炉 p10 **0.83–0.85**（休息 0.88），电灯 p10 **0.66–0.69**（休息 0.69）。
- 留下 MK：\(\mathbb{E}[n]=2.10\)–2.22，下炉 rest-gap 0.11–0.17，比撤销更近。
- 线下 MBL 进球后下炉/电灯 p10 是 0.09 / 0.02。撤销更不像 MBL。H2 不成立。终值表不动。

## 2026-09-24  第 147 轮

无训练作业。load **13**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 看了开微波炉之后拿不拿水壶。

- 线下：开过微波炉的 60% 不拿水壶（231 条），其中 **37.7%** 做成 MBL，81.8% 有下炉。拿了水壶的 MBL 是 **0**。
- 线上：78–84% 接着拿水壶。不拿的还有 335–436 条，但 MBL 只有 0.3–2.1%，下炉 18–26%。
- 门在开微波炉后就被水壶关掉。H2 不成立。终值表不动。

## 2026-09-24  第 148 轮

无训练作业。load **14**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 看了开微波炉后水壶/下炉距离，以及不拿水壶里「水壶不动 vs 推了一下」。

- 拿水壶：两边同一条轨迹，中位 42–48 步进球。
- 线下不拿：99% 水壶不动，81% 去下炉（72 步）。
- 线上不拿：46–63% 把水壶推到 0.35–0.37 进不去；水壶不动的下炉也只有 33–42%。真正「不动 + 下炉」13–21%（线下 81%）。
- 那少数走对的间隔仍是 72–80 步。Relay 低层窗口 30 步，这是 2–3 个高层动作。H2 不成立。终值表不动。

## 2026-09-24  第 149 轮

无训练作业。load **11**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 把开微波炉后拆成四条路，并看浅推水壶第 50 步在不在成功包络里。

- 线下：拿水壶 25%、水壶不动+下炉 **30%**、不动去电灯 7%。失败推水壶只有 2 条。
- 线上：拿水壶 69–77%、浅推 **7–11%**、不动+下炉只剩 **2–4%**、剩下 4–6% 乱走（电灯 1–6%；线下同一箱 100% 去电灯）。
- 浅推第 50 步 0% 进 0.30（成功的 76–81% 已经进）。手臂在动，不是 abort 成功轨迹。H2 不成立。终值表不动。

## 2026-09-24  第 150 轮

无训练作业。load **15**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 看了从不开微波炉的 KBL 门。

- 线下 38% 从不开微波炉，微波炉停在 0.75。其中 76% 先拿水壶（46 步），78% 接下炉，38% 做成 KBL（绝对 11%）。
- 线上从不打开只剩 8–11%，KBL 0–0.22%。第一步 89–92% 是微波炉。从不打开的 48–59% 空转。
- 线下没有「开了微波炉就停」；线上这种空转 12–14%。H2 不成立。终值表不动。

## 2026-09-24  第 151 轮

无训练作业。load **11**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 按第一步物体算了整回合占用积分。

- 线下：先开微波炉 59%、积分 **374**、盈余 31.5、到 3 的 54%。先水壶 29% / 344 / 21。先下炉 12% / 168 / **0**。
- 线上跟最高那条：89–92% 先开炉，积分 703–727。先水壶只剩 2–4%，积分 307–370，盈余 0–5，不是做成了的 KBL。
- 两扇门都是贪心前缀。H2 不成立。终值表不动。

## 2026-09-24  第 152 轮

无训练作业。load **13**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 按前 256 步对齐占用，并拆了 MK3 / KBL / MBL。

- 前 256 步：线上先开炉 340–343，线下 344。全体 307–319 vs 315。多出来的分是后段停在 n=2。
- 线上先水壶前 256 步只有 109–140（线下 325），不是做成的 KBL。
- 线下做成 3 的三条路：MK3 407、KBL 383、MBL 375，盈余都约 56–59。贪心跟的是平均值。H2 不成立。终值表不动。

## 2026-09-24  第 153 轮

无训练作业。load **10**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 按采集四段看了第一步物体。

- 头 100 回合先开炉 **43–57%**（线下 59%），空转 37–54%。不是预训练就 90%。
- 第一段 75–82%，第四段 **92–96%**。先水壶全程 2–6%，回不到 29%。
- 第四段 MK3 21–42%，前 256 步占用 351–369。IOE / RND 同一条塌缩。H2 不成立。终值表不动。

## 2026-09-24  第 154 轮

无训练作业。load **9**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 按采集时间看了开微波炉之后拿不拿水壶。

- 头 100 个开过炉的回合：拿水壶 26–59%（线下 40%），浅推 **29–47%**，水壶不动+下炉 **0–7%**（线下 49%）。
- 第四段拿水壶 89–95%，下炉路 0.4–1.9%。
- 先开炉滚动 100 回合过 80% / 90%：第 102–268 / 218–393 个回合。
- KBL 门是采的时候塌的；MBL 门是离线头就已经关掉的。H2 不成立。终值表不动。

## 2026-09-24  第 155 轮

无训练作业。load **10**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 比了开微波炉后臂位/动作对线下两个模态。

- 完成态平均臂位仍差 0.39，平均动作只差 **0.125**。
- 头 100 个浅推：臂位 65–83%、动作 86–92% 更近水壶，和拿水壶的人一样。不是卡在中间。
- 末 100 动作 88–99% 更近水壶。H2 不成立。终值表不动。

## 2026-09-24  第 156 轮

无训练作业。load **14**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 按开微波炉前后的滞后看了两条模态何时分开。

- 开门前 20 步还分不开。完成帧 0.39 臂位差第 5 步塌回 0.044。
- 动作分叉在 **+10–15**（差 0.39→0.67，SNR 过 1），水壶/下炉仍在 0.406 / 0.880。物体 +50 / +72 才动。
- 头 100 浅推在 +10 只有 45–62% 贴水壶，+15–30 锁上，+50 又离开成功包络。\(I_{\mathrm{rest}}\) 整段决策窗是 0。H2 不成立。终值表不动。

## 2026-09-24  第 157 轮

无训练作业。load **16**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 看了 +10/+15 动作轴和采集四段。

- +15 步线下两条技能余弦 **0.90**，轴上 84% vs 5%。差在关节 3/5/0/6，不是夹爪。
- 线上第一段就已经 **82–87%** 贴水壶轴，滚动 100 过 80% 只要第 0–60 个回合。比先开炉塌缩快。
- 浅推模长和拿水壶一样，小动作 0–7%，不是停着。H2 不成立。终值表不动。

## 2026-09-24  第 158 轮

无训练作业。load **8**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 看了 +15 之后浅推和拿水壶何时分道。

- +15 到 +30：平均臂位只差 0.03–0.15，水壶都在 0.406，位移几乎一样。
- 到 +40–50 才剥开。第一段拿水壶 +50 进球 59–64%，浅推 **0%**，臂位差跳到 0.65–0.74。
- 浅推是同一技能末端没进球，不是 +15 选错模态。H2 不成立。终值表不动。

## 2026-09-24  第 159 轮

无训练作业。load **12**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 拆了接触时水壶 7 维误差。

- 剩余误差 **89–95% 是 y**。拿水壶 +40→+50：y 0.34→0.17，z 开始动，夹爪 **−0.15**。
- 浅推：y 0.37→0.33，z=0，夹爪 **0**。最近中位 0.345，p10 也只有 0.31。
- 缺的是合夹爪沿 y 拉壶，不是 +15 选错路。H2 不成立。终值表不动。

## 2026-09-24  第 160 轮

无训练作业。load **17**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 对齐了夹爪和水壶 y 的时间。

- 合夹爪比 y 滑动早 **5–10 步**。+30 两边都还是 0。+35 拿水壶合上（−0.11 到 −0.15），浅推只到 −0.02 到 −0.05 然后松开。
- y 要到 +40–45 才动。第四段拿水壶 +30 就已经合上。
- 合夹爪那一帧水壶仍在休息位，\(I_{\mathrm{rest}}\) 仍是 0。H2 不成立。终值表不动。

## 2026-09-24  第 161 轮

无训练作业。load **17**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 看了 +35 合夹爪能不能预测进球。

- 第一段合上的人 75–84% 后来拿住，没合上的只有 42–46%。
- 浅推 89–96% 合过；+35 已合上的人里 **64–81%** 到 +45 又松开（拿水壶 2–6%）。
- 两边都合着时夹爪一样，臂位仍差 0.11–0.16。缺的是握住。H2 不成立。终值表不动。

## 2026-09-24  第 162 轮

无训练作业。load **16**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 量了第一次连续握住和松开时的水壶 y。

- 线下拿水壶握住 **23.5** 步，松开时 y 误差 0.041。浅推握住 **2** 步（p90 只有 5–6），松开时 y 仍是 **0.400**。
- 浅推 78–89% 在 y 还没动时就松开；合得也更早（6–22 步）。
- 线上拿水壶中位握住短是因为 −0.10 附近抖动，p90 仍是 26–29。H2 不成立。终值表不动。

## 2026-09-24  第 163 轮

无训练作业。load **10**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 看了第一次合夹爪时的臂位。

- 早期合上（≤20）从开门只走了 0.18–0.27，还在微波炉旁；晚期（≥28）才是 1.2–1.3。
- 浅推 49–57% 第一次是早期（拿水壶 38–50%），中位位移 0.36–0.90。
- 水壶合上时都还在 0.406。空抓的位置不对。H2 不成立。终值表不动。

## 2026-09-24  第 164 轮

无训练作业。load **19**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 把出门空抓和接近段真抓拆开。

- 真抓 = 连续 ≥8 步合夹爪，且 ≥25 步或位移 ≥0.8。
- 线上拿水壶第一段 84–90% 有真抓（握住 22–24 步）；浅推只有 **13–15%**，**85–87%** 只有空抓。
- 有真抓的 94–95% 后来拿住；只有空抓的 22–36%。H2 不成立。终值表不动。

## 2026-09-24  第 165 轮

无训练作业。load **13**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 看了接近段 +25–55 的夹爪。

- 浅推 **100%** 走到位移 1.45–1.53，**93–96%** 窗口内合过夹爪。
- 最大连续握住只有 **3–4** 步（p90 7.5–9），≥8 步的 10–13%。拿水壶是 17–20 步、82–87%。
- 不是没到地方，是啄一下就松开。H2 不成立。终值表不动。

## 2026-09-24  第 166 轮

无训练作业。load **12**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 看了接近段最长那一下合夹爪期间的 y 和松开之后。

- 浅推合着时夹爪也是 **−0.16**，和拿水壶一样；下一步 **93–97%** 松开（−0.07），70% 再啄。
- 最长一下 y 只降 **0.006–0.010**（拿水壶 0.26–0.29）。20 步后距离仍是 0.37–0.38。
- 不是软合，是握住立刻终止。H2 不成立。终值表不动。

## 2026-09-24  第 167 轮

无训练作业。load **12**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 对齐了最长合夹爪段的前几步。

- 前 4 步 y / 手臂 / 距离两边一样（y 0.013–0.015 vs 0.006–0.011，臂 0.13）。
- 拉力第 8 步才出现：拿水壶 y 0.073–0.080，浅推 0.028–0.037 且只剩 11–13% 合着。
- 多次啄加起来 y 也只有 0.009–0.014。做成的人前 4 步 \(I_{\mathrm{rest}}\) 也是 0。H2 不成立。终值表不动。

## 2026-09-24  第 168 轮

无训练作业。load **14**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 看了合上第 2–8 步的动作。

- 第 4 步浅推夹爪翻到 −0.10 到 −0.12（仍合着 52–63%），手臂余弦还是 0.73–0.83。
- 第一次松开时手臂余弦 **0.64–0.73**；到第 8 步才掉到 0.38–0.54。
- 先松夹爪，手臂技能随后塌。H2 不成立。终值表不动。

## 2026-09-24  第 169 轮

无训练作业。load **10**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 看了合上第 3 步浅推和拿水壶的状态重叠。

- 56–73% 的浅推落在拿水壶 p90 球内；球内下一步仍合的只有 **59–75%**（拿水壶 92–94%，线下 100%）。
- 近邻拿水壶 79–87% 继续合，浅推自己 52–63%。同一团状态夹爪打架。
- 单峰 \(\mu\) 只能平均到 −0.10 门槛。H2 不成立。终值表不动。

## 2026-09-25  第 170 轮

无训练作业。load **11**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 在松开帧加上了速度和全观测。

- 加手臂速度后球内仍是 62–76%，全 59 维 66–77%。球内浅推下一步仍合 56–73%。
- 邻域夹爪仍是 **−0.15**（87–97% 合）。手臂速度模长两边一样（0.38–0.43 vs 0.37–0.40）。
- 不是速度拆开了状态。探索头在同一状态下松开。H2 不成立。终值表不动。

## 2026-09-25  第 171 轮

无训练作业。load **6–11**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 看了合上第 2–4 步夹爪的均值和方差。

- 第 2 步两边还一样。第 4 步浅推均值到 **−0.08 到 −0.12**，标准差 **0.16–0.24**（拿水壶 −0.15 / 0.05–0.09）。
- 又偏又散，不是纯噪声过门槛。IOE 和 RND 一样。H2 不成立。终值表不动。

## 2026-09-25  第 172 轮

无训练作业。load **15**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 把第 4 步夹爪拆成四档。

- 浅推第 4 步 **25–36%** 死握住（均值 −0.23 到 −0.26），**27–42%** 悬着，6–12% 张开。拿水壶 72–77% 死握。
- 不是摊在门槛上，是双峰。单峰 \(\mu\) 平均到 −0.10。H2 不成立。终值表不动。

## 2026-09-25  第 173 轮

无训练作业。load **17**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 跟了第 4 步还死握的浅推。

- 他们总握住只有 **6–7** 步，之后再合 2–3 步，第 8 步只剩 32–41%。
- 最近距离 0.33–0.34，不是晚一点的拿住。两峰状态只差 0.07–0.16。H2 不成立。终值表不动。

## 2026-09-25  第 174 轮

无训练作业。load **17**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 看了第一次松开之后还会不会重握。

- 浅推第 6 步只剩 25–34%，第 15 步 2–5%。拿水壶第 15 步还有 73–77%。
- 松开后 90–95% 再合，间隔 4–6 步，后来最长 2–3，≥8 的只有 **1–8%**。H2 不成立。终值表不动。

## 2026-09-25  第 175 轮

无训练作业。load **16**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 看了松开后那 4–6 步人在哪。

- 87–98% 停在原处，位移只退 0.02–0.05，距离仍是 0.38，夹爪 0.00 到 −0.02。
- 张着夹爪在壶旁停 4–6 步再啄。\(I_{\mathrm{rest}}\) 仍是 0。H2 不成立。终值表不动。

## 2026-09-25  第 176 轮

无训练作业。load **15**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 看了张着夹爪停在壶旁时手臂还在不在拉。

- 间隔中手臂 \(|a|\) 0.66–0.80（拿水壶握住中 1.02–1.05），停死 0%。
- 与拿水壶手臂余弦只有 0.15–0.42，仍在技能上的 16–26%。松开那一帧还在（0.73–0.83），张开之后手臂也离开了。H2 不成立。终值表不动。

## 2026-09-25  第 177 轮

无训练作业。load **12**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 看了再合时手臂有没有回到拉壶技能。

- 浅推再合夹爪 −0.15 到 −0.19，手臂余弦只有 0.22–0.41，在技能上 18–25%。拿水壶抖完还在 0.77–0.79 / 54–60%。
- 第二次合上是游荡手臂上的夹爪闪一下，不是重新进入技能。H2 不成立。终值表不动。

## 2026-09-25  第 178 轮

无训练作业。load **10**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 看了接近段啄几次、合上步数加起来有没有拉开壶。

- 浅推啄 4 次（p90 7–8），合上总共 9–10 步，最长 4。拿水壶总共 26 步、最长 20–22。
- 总步 ≥15 的浅推仍拉不开：y 最低 0.19–0.29，距离 0.34–0.35。散开的接触代替不了一次握住。H2 不成立。终值表不动。

## 2026-09-25  第 179 轮

无训练作业。load **10**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 在缓冲上算了候选 \(I_{\mathrm{hold}}\)，没接到 \(\pi_{\exp}\)。

- 决策窗 \(I_{\mathrm{rest}}\) 两边都是 0.02。只看合爪窗均 0.18 vs 0.16，啄的次数糊住了。
- 带连续长度的 \(I_{\mathrm{hold}}\) 在合上第 8 步差 3.2–4.7 倍。H2 不成立。终值表不动。

## 2026-09-25  第 180 轮

无训练作业。load **12**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 看了 \(I_{\mathrm{hold}}\) 会不会误打下炉，以及技能门能不能压啄。没接到 \(\pi_{\exp}\)。

- 线下冻结下炉窗均 \(I_{\mathrm{hold}}\) **0.162**（比拿水壶 0.148 还高），99% 回合有分。\(\mathrm{disp}_{\mathrm{MW}}\ge 0.8\) 去下炉也成立。
- 技能门后下炉 0.007、拿水壶 0.145。线上浅推被削一半，拿水壶几乎不动。H2 不成立。终值表不动。

## 2026-09-25  第 181 轮

无训练作业。load **8**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 用线下拿水壶握住帧做模板，不靠线上 \(\mu\)。没接到 \(\pi_{\exp}\)。

- 手臂 qpos 落在线下握住位 p90 球里：线下下炉 **0**，拿水壶 0.134。线上拿水壶留下 93–97%，浅推 0.026–0.028，下炉 0–0.001。
- 不循环。H2 不成立。终值表不动。

## 2026-09-25  第 182 轮

无训练作业。load **13**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 扫了状态球半径，并看 \(I_{\mathrm{hold}}\) 和 \(I_{\mathrm{rest}}\) 谁先亮。没接到 \(\pi_{\exp}\)。

- 0.35–0.44 稳：线下下炉 0，线上拿水壶 89–98%。0.25 太紧，0.55 开始漏下炉。
- \(I_{\mathrm{hold}}\) 比 \(I_{\mathrm{rest}}\ge 0.05\) **提前 6 步**，99% 回合先亮。H2 不成立。终值表不动。

## 2026-09-25  第 183 轮

无训练作业。load **10**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 看了提前 6 步里 \(I_{\mathrm{hold}}\) 攒了多少，以及和 \(I_{\mathrm{rest}}\) 是否重叠。没接到 \(\pi_{\exp}\)。

- \(I_{\mathrm{rest}}\) 没亮时拿水壶已攒 1.94–2.63，浅推只有 0.69–0.75。拿水壶 52–55% 的 \(I_{\mathrm{hold}}\) 在 \(I_{\mathrm{rest}}\) 之前。
- 两灯同时亮只有 3 步。浅推的 \(I_{\mathrm{rest}}\) 几乎全是噪声。H2 不成立。终值表不动。

## 2026-09-25  第 184 轮

无训练作业。load **18**，GPU0/7 有别人的显存。不碰 4/6/7，不加第三对。CPU 看了采集前后前缀质量和重叠 3 步壶在哪。没接到 \(\pi_{\exp}\)。

- 最后四分之一 Spre 不比第一段长（1.88–2.63），壶更早动，沉默窗还略短。浅推一直 0.50–0.94。
- 重叠 3 步距离 0.33–0.34、y 0.32、夹爪 −0.16。握住末尾。H2 不成立。终值表不动。

## 2026-09-25  第 185 轮

把 \(I_{\mathrm{hold}}\) 加成接到 `explore_bonus: ioe_hold`。\(\mathcal{A}_{\mathrm{ext}}\) 不动。门是线下握住球（n=1101，半径 0.40），不是 \(\mathrm{disp}_{\mathrm{MW}}\)。缓冲里还没有连续步数，训练时按门=1。

load **19**，GPU0/7 有别人的显存。按「load 高时不加卡」这轮没开训。H2 仍未用这个分数验证。终值表不动。

## 2026-09-25  第 186 轮

回放加上可选列 `hold_streak`。采集：合爪 \(a_g<-0.10\) 则 \(\tau\leftarrow\tau+1\)，否则清零，回合结束也清零。`ioe_hold` 用 \(\min(\tau,8)/8\)。厨房 \(D_{\mathrm{off}}\) / 旧 59 维 npz 从顺序动作回放补 \(\tau\)（Minari 按回合拼接）；非厨房或缺列仍是 0，回退成门=1。`TRANSITION_KEYS` 没变。不改 \(\mathcal{A}_{\mathrm{ext}}\)。

5090 load **14.4**（23 人），GPU0/7 仍是别人的作业（12729 / 11526 MiB），1/2/3/5 空。按「load 高时不加卡」只交代码、rsync，不开训。H2 仍未用带 \(\tau\) 的分数验证。终值表不动。

## 2026-09-25  第 187 轮

无训练作业。load **16.3**（23 人），比上一轮更高。GPU0/7 仍是别人的作业（12729 / 11526 MiB，GPU7 利用率 47%），1/2/3/5 空。不碰 4/6/7，不开 `ioe_hold`。CPU 用仓库里的 `kitchen_hold_streak_from_actions` 对 \(D_{\mathrm{off}}\) 和四份公平 \(D_{\mathrm{on}}\) 对了三种 \(\tau\)。

- 整段合爪（训练）和球内累加几乎相等；第一次亮门 \(\tau\) 中位 1，拿水壶 \(\mathrm{already}8=0\)。不用改采集计数。
- 带 \(\tau\) 之后拿水壶 / 浅推回合均 4.53–4.66 / 1.53–1.81（2.5–3.0×）；只看门是 1.7–1.9×。下炉 0.03–0.20。
- 混合窗均 \(I_{\mathrm{hold}}=0.0088\)。线下没开微波炉的回合占 \(D_{\mathrm{off}}\) 质量一半，混进线上约 12%。H2 仍未验证。终值表不动。

## 2026-09-25  第 188 轮

load 降到 **10.8**（随后 8.7）。GPU1 空，在上面开了 **一个** `ioe_hold` from-ckpt（seed 0，同一份 offline 头，`--train.no-offline-bonus`，obs_clip=10）。wandb `51fkxw6x`。不碰 4/6/7，不加第二张卡。

- 7681 / 1e6，77 it/s。已过旧 kitchen 的 5116 NaN 点。
- `ioe_nonfinite_rate=0`，bonus / \(\nabla_a Q\) / \(I_\pi\) 都有限。GPU1 1347 MiB，利用率 18%。
- 前 16 个 log 点 `ihold_mean=0`（还没走进握住球）；`ihold_streak_mean` 1.98–3.75，混合批里 \(D_{\mathrm{off}}\) 回放的 \(\tau\) 在动。
- 回合回报最高 435。H2 还要等 `eval_retrain`。终值表不动。

## 2026-09-25  第 189 轮

`51fkxw6x` 跑到约 11 万步。`ioe_nonfinite_rate=0`。剥削头 `eval/score`：683, 893, 697, 694, 601, 803, 787, 720, 800, 742, **812**（0–10 万均 **748**，公平对照同窗 611–713）。探索头 82→458。

**`ihold_mean` / `ihold_pos_rate` 1999 个点全是 0。** `hold_streak` 均值 2.3，列在动，门没亮。厨房 yaml 开了 `state_normalization`，`data_out` 把观测 z-score 之后才进 `kitchen_ihold_gate`，握住球对的是原始 qpos，对不上。

已改：`World.data_out` 留下 `observations_raw`，`ioe_hold` 用它打分。杀掉 GPU1 上这次等价于 IOE 的作业，同一张卡从 ckpt 重开为 [`qvutq1kq`](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/qvutq1kq)。不碰 4/6/7，不加第二张卡。

- 3663 步，79 it/s。53 个 log 点 `ihold_mean` **全大于 0**（均 0.014，最高 0.039；`ihold_pos_rate` 均 0.022，对上 \(D_{\mathrm{off}}\) 门占用 0.021）。
- `ioe_nonfinite_rate=0`。起点 `eval/score` 663。H2 仍要等这条的 `eval_retrain`。终值表不动。

## 2026-09-25  第 190 轮

[`qvutq1kq`](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/qvutq1kq) 52108 / 1e6，69 it/s。load **8.6**，GPU1 1349 MiB / 17%。不加第二张卡，不碰 4/6/7。

- `ihold_mean` 500 点里 495 个 > 0，均 **0.0118**，最高 0.031。`pos_rate` 均 0.019。0–1 万窗 0.0129 / 0.020，4–6 万窗 0.0109 / 0.018（\(\rho_{\mathrm{off}}\) 往自然比掉，线上占用更低）。
- `ioe_nonfinite_rate=0`。bonus / \(\nabla_a Q\) 有限。
- 剥削头 `eval/score`：663, 792, 297, 488, 195, **853**（6 点均 548）。40k 掉到 195，50k 拉回 853。探索头 107→46→211→187→271→374。对照 0–10 万窗均 611–713，这条还在窗内、波动大。H2 未到 `eval_retrain`。终值表不动。

## 2026-09-25  第 191 轮

[`qvutq1kq`](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/qvutq1kq) 14.0 万 / 1e6，79 it/s。load **12.5**。GPU1 1349 MiB / 21%。不加第二张卡，不碰 4/6/7。

剥削头 `eval/score` 15 点：663, 792, 297, 488, 195, 853, 362, 380, 942, 783, 870, **985**, 799, 773, 684。

| 窗 | `ioe_hold` | 公平对照 |
|---|---|---|
| 0–10 万 | **576**（n=10） | 611–713 |
| 10–14 万 | **822**（n=5） | 10–25 万窗 734–807 |

0–10 万被 195 / 297 / 362 拉低，低于对照。过 10 万后贴着对照上沿。探索头 0–10 万均 264，最近一点 528。

`ihold_mean` 仍亮：490/500 > 0，窗均 0.0124→0.0084（线上变多）。`ioe_nonfinite_rate=0`。H2 未到。终值表不动。

## 2026-09-25  第 192 轮

[`qvutq1kq`](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/qvutq1kq) 23.1 万 / 1e6，82 it/s。load **10.7**。GPU1 1349 MiB / 20%。不加第二张卡，不碰 4/6/7。

剥削头 24 点，最高仍是 985，最近 720：

| 窗 | `ioe_hold` | 公平对照 |
|---|---|---|
| 0–10 万 | **576**（n=10） | 611–713 |
| 10–23 万 | **799**（n=14） | 10–25 万 734–807 |

10–23 万压过两条 RND（752 / 762）和 IOE s1（734），略低于 IOE s2（807）。150k 有一次 538，地板比前 10 万高。探索头该窗均 434，最近 502。

`ihold` 仍亮，窗均 0.0119→0.0087。`ioe_nonfinite_rate=0`。H2 未到。终值表不动。

## 2026-09-25  第 193 轮

[`qvutq1kq`](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/qvutq1kq) 32.0 万 / 1e6，82 it/s。load **11.7**。GPU1 1349 MiB / 19%。不加第二张卡，不碰 4/6/7。

10–25 万窗已经齐（n=15）：

| 窗 | `ioe_hold` | 公平对照 |
|---|---|---|
| 0–10 万 | **576**（n=10） | 611–713 |
| 10–25 万 | **797**（n=15） | 734–807 |
| 25–31 万 | **854**（n=7） | 25–50 万 820–882 |

10–25 万高于两条 RND 和 IOE s1，略低于 IOE s2（807）。25 万后 7 点均 854，落在对照带中间。探索头 25–31 万均 634（上一窗 448），最近 644。最高仍是 985。

`ihold` 仍亮，窗均 0.011→0.007。`ioe_nonfinite_rate=0`。H2 未到。终值表不动。

## 2026-09-25  第 194 轮

[`qvutq1kq`](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/qvutq1kq) 40.8 万 / 1e6，82 it/s。load **11.0**。GPU1 1349 MiB / 21%。不加第二张卡，不碰 4/6/7。

剥削头 41 点，新高 **1026**（350k），最近 923：

| 窗 | `ioe_hold` | 公平对照 |
|---|---|---|
| 0–10 万 | **576**（n=10） | 611–713 |
| 10–25 万 | **797**（n=15） | 734–807 |
| 25–40 万 | **855**（n=16） | 25–50 万 820–882 |

25–40 万落在对照带中间：高于 RND s0/s1 和 IOE s1，低于 IOE s2（882）。探索头该窗均 619，最近 513（300k 到过 806）。`ihold` 仍亮，窗均 0.011→0.006。`ioe_nonfinite_rate=0`。H2 未到。终值表不动。

## 2026-09-25  第 195 轮

[`qvutq1kq`](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/qvutq1kq) 49.7 万 / 1e6，80 it/s。load **9.7**。GPU1 1349 MiB / 20%。不加第二张卡，不碰 4/6/7。

25–50 万窗齐（n=25）。新高 **1032**（470k），最近 890：

| 窗 | `ioe_hold` | 公平对照 |
|---|---|---|
| 0–10 万 | **576**（n=10） | 611–713 |
| 10–25 万 | **797**（n=15） | 734–807 |
| 25–50 万 | **855**（n=25） | 820–882 |

25–50 万高于两条 RND（847 / 841）和 IOE s1（820），低于 IOE s2（882）。近 20 次均 854。探索头该窗均 627，最近 669。`ihold` 仍亮，窗均 0.011→0.008。`ioe_nonfinite_rate=0`。H2 未到。终值表不动。

## 2026-09-25  第 196 轮

[`qvutq1kq`](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/qvutq1kq) 58.6 万 / 1e6，83 it/s。load **11.8**。GPU1 1349 MiB / 20%。不加第二张卡，不碰 4/6/7。

| 窗 | `ioe_hold` | 公平对照 |
|---|---|---|
| 0–10 万 | **576**（n=10） | 611–713 |
| 10–25 万 | **797**（n=15） | 734–807 |
| 25–50 万 | **855**（n=25） | 820–882 |
| 50–58 万 | **881**（n=9） | 50–75 万 834–923 |

50–58 万高于 RND s0（834）和 IOE s1（844），低于 RND s1（905）和 IOE s2（923）。最高仍是 1032，550k 又到 1024。近 20 次均 **872**，最近 860。探索头该窗均 673，最近 623。`ihold` 仍亮。`ioe_nonfinite_rate=0`。大约还要 1 小时 20 分。H2 未到。终值表不动。

## 2026-09-25  第 197 轮

[`qvutq1kq`](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/qvutq1kq) 67.4 万 / 1e6，83 it/s。load **11.1**。GPU1 1349 MiB / 21%。不加第二张卡，不碰 4/6/7。

| 窗 | `ioe_hold` | 公平对照 |
|---|---|---|
| 0–10 万 | **576**（n=10） | 611–713 |
| 10–25 万 | **797**（n=15） | 734–807 |
| 25–50 万 | **855**（n=25） | 820–882 |
| 50–67 万 | **873**（n=18） | 50–75 万 834–923 |

50–67 万仍在对照带中下沿：高于 RND s0 / IOE s1，低于 RND s1 / IOE s2。最高 1032，610k 又到 1023。近 20 次均 **871**，最近 846。探索头该窗均 684，最近 **797**（快贴上剥削头）。`ihold` 仍亮。`ioe_nonfinite_rate=0`。大约还要 65 分钟。H2 未到。终值表不动。

## 2026-09-25  第 198 轮

[`qvutq1kq`](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/qvutq1kq) 76.0 万 / 1e6，70 it/s。load **8.3**。GPU1 1349 MiB / 21%。不加第二张卡，不碰 4/6/7。

50–75 万窗齐。新高 **1066**（730k）：

| 窗 | `ioe_hold` | 公平对照 |
|---|---|---|
| 0–10 万 | **576**（n=10） | 611–713 |
| 10–25 万 | **797**（n=15） | 734–807 |
| 25–50 万 | **855**（n=25） | 820–882 |
| 50–75 万 | **895**（n=25） | 834–923 |
| 75–76 万 | **913**（n=2） | 75–100 万 873–986 |

50–75 万贴着 RND s1（905），高于 RND s0 / IOE s1，低于 IOE s2（923）。近 20 次均 **903**，最近 859。探索头该窗均 708。`ihold` 仍亮。`ioe_nonfinite_rate=0`。大约还要 57 分钟。H2 未到。终值表不动。

## 2026-09-25  第 199 轮

[`qvutq1kq`](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/qvutq1kq) 87.9 万 / 1e6，80 it/s。load **18.6**。GPU1 1349 MiB / 24%。不加第二张卡，不碰 4/6/7。

在线窗按 \(\_step-10^6\)、左闭右开（和公平对照同一套）：

| 窗 | `ioe_hold` | 公平对照 |
|---|---|---|
| 0–10 万 | **576**（n=10） | 611–713 |
| 10–25 万 | **797**（n=15） | 734–807 |
| 25–50 万 | **855**（n=25） | 820–882 |
| 50–75 万 | **895**（n=25） | 834–923 |
| 75–87 万 | **894**（n=13） | 75–100 万 873–986 |

75–87 万贴着对照下沿（RND s0 末窗 873），低于 IOE s2（986）。近 20 次均 **915**，最高仍是 **1066**，最近 820。探索头最近 745，最高 895。`ihold` 17430 点里 17055 个 > 0，全程均 0.0087 / `pos_rate` 0.015，对上自然混合期望 0.0088。`ioe_bonus` 均 0.093，所以 \(\lambda=0.25\) 的握住项只占窗均 bonus 的约 2%；握住步上 \(I_\pi\approx 0\)、\(I_{\mathrm{hold}}\) 可到 1，局部仍大。`ioe_nonfinite_rate=0`，`q1` 最后 156。大约还要 25 分钟进重训。H2 未到。终值表不动。

CPU 预登记（`/tmp/ooo_ihold_vs_n3.py`，未改训练）：\(I_{\mathrm{hold}}\) 分不清 MK 后到不到 3。四份公平 \(D_{\mathrm{on}}\) 锁了 MK 的回合，接到第三条和没接到的质量 4.56–4.90 vs 4.51–4.68。take / fail 仍是 2.5–3.0×。线下 `frozen_b`（去下炉、187 条）质量 0；没开微波炉的回合占 \(D_{\mathrm{off}}\) 质量一半，混进线上之后只剩 2–6%。Relay 低层约 30 步，第三条是 80 步选项，8 步合爪盖不住。预期 `eval_retrain` 仍在 819–1118。

同一轮又做了下炉走位球（`/tmp/ooo_iburn_template.py`）：p90=1.20，r=0.40 只打中 16% 线下 `frozen_b`，放大就和 idle 糊在一起。静态球拷不了握住门。不接线，不加卡。

## 2026-09-25  第 200 轮

[`qvutq1kq`](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/qvutq1kq) 93.5 万 / 1e6，80 it/s。load **13.0**。GPU1 1349 MiB / 20%。不加第二张卡，不碰 4/6/7。

| 窗 | `ioe_hold` | 公平对照 |
|---|---|---|
| 0–10 万 | **576**（n=10） | 611–713 |
| 10–25 万 | **797**（n=15） | 734–807 |
| 25–50 万 | **855**（n=25） | 820–882 |
| 50–75 万 | **895**（n=25） | 834–923 |
| 75–93 万 | **927**（n=19） | 75–100 万 873–986 |

75–93 万回到对照带中上：高于两条 RND 末窗（873 / 884）和 IOE s1（921），低于 IOE s2（986）。新高 **1090**（920k），近 20 次均 **926**，最近 1010。探索头最近 665。`ihold` 仍亮，75 万后均 0.0087 / `pos_rate` 0.016。`ioe_nonfinite_rate=0`，`q1` 最后 155。大约还要 13 分钟进重训。H2 未到。终值表不动。

3 个下炉路点（`/tmp/ooo_iburn_waypoints.py`）p90=0.86。无序命中和 idle 几乎一样（线下 89% vs 88%）；按顺序走完线下 36% vs 19%，线上 21–34% vs 11–19%。take 顺序约 0。路点剔得了 take，剔不掉 idle。不接线，不加卡。

## 2026-09-25  第 201 轮

[`qvutq1kq`](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/qvutq1kq) 线上 1e6 齐，已进重训 6.9 万 / 2e6，282 it/s，大约还要 1 小时 54 分。load **10.3**。GPU1 1359 MiB / 28%。不加第二张卡，不碰 4/6/7。

| 窗 | `ioe_hold` | 公平对照 |
|---|---|---|
| 0–10 万 | **576**（n=10） | 611–713 |
| 10–25 万 | **797**（n=15） | 734–807 |
| 25–50 万 | **855**（n=25） | 820–882 |
| 50–75 万 | **895**（n=25） | 834–923 |
| 75–100 万 | **922**（n=25） | 873–986 |

末窗高于两条 RND（873 / 884）和 IOE s1（921），低于 IOE s2（986）。最后一点 **910**，近 20 次 **920**，最高 **1090**。探索头末窗 738。`ihold` 全程均 0.0087，`ioe_nonfinite_rate=0`。重训前几点 0 / 0 / 761 / 607 / 582 / 611 / 674，冷启动，不是平台。终值表不动。

`D_{\mathrm{on}}`（`/tmp/ooo_hold_don.py`）1e6×59/9，0 NaN，有 `hold_streak`。预登记成立：步均 \(I_{\mathrm{hold}}\) 0.0080，和 RND/IOE 一样；take 1522、fail **251**（四条里浅推最多）；MK 后到 3 / 不到 3 质量 4.78 / 4.73；步级 n=3 **7.6%**、回合到 3 **17.8%**，夹在 RND s0 和 RND s1 之间。握住分亮了，采集没拧向第三条。

## 2026-09-25  第 202 轮

[`qvutq1kq`](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/qvutq1kq) 重训 31.3 万 / 2e6，268 it/s，大约还要 1 小时 45 分。load **14.8**。GPU1 1359 MiB / 27%。不加第二张卡，不碰 4/6/7。

`eval_retrain` 31 点，最近 **1253**，近 10 次 **1111**。0–10 万均 550（对照 345–532），10–25 万均 **1001**（对照 863–958，四条里最高），25–31 万均 **1120**（对照 25–50 万 1042–1170）。中段偏高还不是后 100 点平台。公平四条中段也会到 1040–1170 再回落。H2 未到。终值表不动。

`hold_streak` 列和 `kitchen_hold_streak_from_actions` **完全一致**（mae=0）。前半 / 后半占用：n=3 3.7% → 11.5%，n=2 36% → 56%，和公平四条一样后半更锁 MK、第三条也略涨。采集写法没问题。

## 2026-09-25  第 203 轮

[`qvutq1kq`](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/qvutq1kq) 重训 55.2 万 / 2e6，223 it/s，大约还要 1 小时 48 分。load **13.8**。GPU1 1359 MiB / 22%。不加第二张卡，不碰 4/6/7。

| 重训窗 | `ioe_hold` | 公平对照 |
|---|---|---|
| 0–10 万 | **550**（n=9） | 345–532 |
| 10–25 万 | **1001**（n=15） | 863–958 |
| 25–50 万 | **1115**（n=25） | 1042–1170 |
| 50–55 万 | **1067**（n=6） | 50–100 万 1007–1161 |

25–50 万贴着 RND s1（1101），低于 IOE s2（1170）。最高 1308，近 20 次 1091，最近 1111。公平四条后 100 点是 1003–1137，这条现在在带中间。H2 未到。终值表不动。

## 2026-09-25  第 204 轮

[`qvutq1kq`](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/qvutq1kq) 重训 79.9 万 / 2e6，272 it/s，大约还要 1 小时 14 分。load **14.9**。GPU1 1359 MiB / 25%。不加第二张卡，不碰 4/6/7。

| 重训窗 | `ioe_hold` | 公平对照 |
|---|---|---|
| 0–10 万 | **550**（n=9） | 345–532 |
| 10–25 万 | **1001**（n=15） | 863–958 |
| 25–50 万 | **1115**（n=25） | 1042–1170 |
| 50–75 万 | **1053**（n=25） | 50–100 万 1007–1161 |
| 75–79 万 | **1107**（n=5） | 1007–1161 |

50–75 万贴着 RND s0（1057）。650k 单点 195 是评估噪声，下一格回到 1084。近 10 次 1088。H2 未到。终值表不动。

## 2026-09-25  第 205 轮

[`qvutq1kq`](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/qvutq1kq) 重训 103.7 万 / 2e6，226 it/s，大约还要 1 小时 11 分。load **9.5**。GPU1 1359 MiB / 21%。不加第二张卡，不碰 4/6/7。

| 重训窗 | `ioe_hold` | 公平对照 |
|---|---|---|
| 0–10 万 | **550**（n=9） | 345–532 |
| 10–25 万 | **1001**（n=15） | 863–958 |
| 25–50 万 | **1115**（n=25） | 1042–1170 |
| 50–75 万 | **1053**（n=25） | 50–100 万 1007–1161 |
| 75–100 万 | **1076**（n=25） | 1007–1161 |
| 100–103 万 | **1106**（n=4） | 100–150 万 1022–1157 |

75–100 万在带中间。近 10 次 1102，最近 1091。H2 未到。终值表不动。

## 2026-09-25  第 206 轮

[`qvutq1kq`](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/qvutq1kq) 重训 111 万 / 2e6，229 it/s，大约还要 1 小时 5 分。load **11.0**。GPU1 1359 MiB。不加第二张卡，不碰 4/6/7。

| 重训窗 | `ioe_hold` | 公平对照 |
|---|---|---|
| 0–10 万 | **550**（n=9） | 345–532 |
| 10–25 万 | **1001**（n=15） | 863–958 |
| 25–50 万 | **1115**（n=25） | 1042–1170 |
| 50–75 万 | **1053**（n=25） | 50–100 万 1007–1161 |
| 75–100 万 | **1076**（n=25） | 1007–1161 |
| 100–111 万 | **1108**（n=12） | 100–150 万 1022–1157 |

近 10 次 1108，最近 1094。110 万单点 935。H2 未到。终值表不动。

CPU 把 MK 后 80 步选项的 1 步门否掉了：动作 SNR < 0.4，stay 位移更大，朝到达臂位的 \(I_{\mathrm{arrive}}\) 整段质量 stay ≥ then_3，+80 才分开。不接线。下一代理若还想动 H2，要 30 步选项 / 后缀库，不是再收一个球。

## 2026-09-25  第 207 轮

[`qvutq1kq`](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/qvutq1kq) 重训 128 万 / 2e6，235 it/s，大约还要 51 分。load **8.5**。GPU1 1359 MiB。不加第二张卡，不碰 4/6/7。

| 重训窗 | `ioe_hold` | 公平对照 |
|---|---|---|
| 75–100 万 | **1076**（n=25） | 1007–1161 |
| 100–128 万 | **1087**（n=29） | 100–150 万 1022–1157 |

近 10 次 1060，最近 1111，已有点的近 100 次 **1082**。贴着占用预告。H2 未到。终值表不动。

CPU 再否了 30 步窗均动作（`/tmp/ooo_opt30.py`）：线下 H1/H2 SNR 0.41 / 0.35，stay 余弦更高，stay 100% 落进 then_3 库。线上 H1 SNR 0.04–0.11，stay 进库 99%。H3（+60–90，物体快动了）线下才 0.74。Relay 要的是状态子目标，不是 30 步动作均值。不接线。

## 2026-09-25  第 208 轮

[`qvutq1kq`](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/qvutq1kq) 重训 152 万 / 2e6，254 it/s，大约还要 33 分。load **10.2**。GPU1 1359 MiB。不加第二张卡，不碰 4/6/7。

| 重训窗 | `ioe_hold` | 公平对照 |
|---|---|---|
| 75–100 万 | **1076**（n=25） | 1007–1161 |
| 100–150 万 | **1081**（n=50） | 1022–1157 |
| 150–152 万 | **1064**（n=3） | 150–200 万 991–1118 |

100–150 万窗齐，在带中间，贴着占用预告。近 10 次 1073，已有点的近 100 次 1074。H2 未到。终值表不动。

CPU：80 步后缀库两两 L2 中位 7.16，锁态最近邻只降到 5.78。线上 then_3 离库 7.8、stay 8.8。开环回放不是克隆成功轨迹。不接线。

## 2026-09-25  第 209 轮

[`qvutq1kq`](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/qvutq1kq) 重训 176 万 / 2e6，215 it/s，大约还要 18 分。load **16**。GPU1 1359 MiB。不加第二张卡，不碰 4/6/7。

| 重训窗 | `ioe_hold` | 公平对照 |
|---|---|---|
| 100–150 万 | **1081**（n=50） | 1022–1157 |
| 150–176 万 | **1070**（n=27） | 150–200 万 991–1118 |

近 10 次 1065，已有点的近 100 次 1077。H2 未到。终值表不动。

CPU：+15 / +30 子目标球 stay 也在里面（r=0.45 线上 33% / 28%）。+75 线下才分开。不接线。

## 2026-09-25  第 210 轮

[`qvutq1kq`](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/qvutq1kq) **重训齐**。load **10.7**。GPU1 已空，GPU0/7 仍有别人。负载不低，不加第二张卡，不碰 4/6/7。

| | 最后一点 | 近 10 次 | 近 20 次 | 后 100 点 | 150–200 万 |
|---|---|---|---|---|---|
| ioe_hold s0 | **1100** | **1075** | **1076** | **1074** | **1067** |
| 公平四条 | 819–1118 | — | — | 1003 / 1031 / 1083 / 1137 | 991–1118 |

后 100 点贴着占用预告 1030–1080，夹在 RND s0 和 RND s1 之间。预登记成立。H2 仍不成立。H4 仍成立。终值表已写入 `results.md`。

## 2026-09-25  第 211 轮

无训练作业。load **12.8**。GPU0/7 仍有别人的显存。`qvutq1kq` 已齐，不再开第二条 `ioe_hold`（不是 pair 3）。不碰 4/6/7。

公平四条后 100 点对步级 n=3 几乎一条直线（\(859+25.6\cdot n_3\%\)，残差 2–7）。`ioe_hold` 7.6% 预测 1053，实得 **1074**（+21）。五条 \(R^2=0.96\)。残差小于 seed 跨度，不改 H2。不接线。

## 2026-09-25  第 212 轮

无训练作业。load **14.2**。GPU0/7 仍有别人的显存。不加卡，不重开 `ioe_hold`，不碰 4/6/7。

`ioe_hold` \(D_{\mathrm{on}}\) clip2 **609** / 盈余 **35** / 回报 644（`/tmp/ooo_clip2.py`）。公平 clip2 606–633。握住没抬地板；盈余贴着 n=3 线。+21 不是拿水壶增益。H2 仍不成立。

## 2026-09-25  第 213 轮

无训练作业。load **10.4**（1/5/10 分 10.4 / 12.5 / 12.6）。GPU0/7 仍是别人的显存（12729 / 11526 MiB），GPU1–6 空。不加卡，不重开 `ioe_hold`，不碰 4/6/7。

CPU `/tmp/ooo_gc_library.py`（占用过滤库，不是均值球）：

- 微波炉后：线下 385 条 rare **55%** / take 40%；线上 rare **3.1–6.7%**（hold 6.7%）。1-NN 线下 +15 才知情（Δ+0.31），线上到 +75 都猜 take。
- MK 后：线下 +0..+30 不知情，+75 才 Δ+0.32；线上一直不知情。
- 锁态对 \(D_{\mathrm{off}}\) 检索 = 先验（hold 微波炉 50/50/49）。MK+30 起点配对不收紧（0.37 / 0.80 vs 均值 0.41 / 0.84）。
- 闭式 \(I_{\mathrm{gc}}\) 线下 rare=take=0.72，stay ≥ then_3；线上三类一样。不接线。

H2 仍不成立。下一形状是占用差抽取 + 闭环低层，先要厨房 env。

## 2026-09-25  第 214 轮

无训练作业。load **16.9**（1/5/10 分 16.9 / 13.7 / 12.3）。GPU0/7 仍是别人的显存，GPU1–6 空。不加卡，不重开 `ioe_hold`，不碰 4/6/7。

CPU `/tmp/ooo_cf_rare.py` 纠正第 213 轮：开完微波炉不拿水壶不是杠杆。线上 rare n=3 **1–4%**（take 8–15%），clip2 低 100+。`ioe_hold` 换 20% take→rare：clip2 −11，预测 ΔJ ≈ 0。换 20% stay→then_3：clip2 **+5**，n=3 **+4.0pp**，预测 +103（11.6%，贴着 IOE s2）。块内 +30 仍糊。不接线。H2 仍不成立。

## 2026-09-25  第 215 轮

无训练作业。load **9.9**（1/5/10 分 9.9 / 13.5 / 13.2）。GPU0/7 仍是别人的显存。不加卡，不重开 `ioe_hold`，不碰 4/6/7。

CPU `/tmp/ooo_block_suffix.py`：唯一的 49 条 MK+下炉块（174–222）开环后缀两两 p50=**8.00**（混合 7.16），比混在一起还散。线上 then_b/stay 离块 7.6–8.2 / 9.0–9.5。MK 后 80 步壶在球里 0.99 / 0.97，提交第三条不砸 clip2，但开环仍是改写。不接线。H2 仍不成立。

## 2026-09-25  第 216 轮

无训练作业。load **8.8**。GPU0/7 仍是别人的显存。不加卡，不重开 `ioe_hold`，不碰 4/6/7。

CPU `/tmp/ooo_corridor.py`：几何 PD / 时间对齐走廊贴不住 MK→3。H=5 余弦 then=stay=0.85，H=30 只有 0.09。线上 +30 臂位 0.17 vs 0.21，+75 0.21 vs 0.34，下炉中位一直 0.88。`ioe_hold` 锁态 PD 0.81 / 0.82。闭环要学 \(\pi_\ell\)，不能 servo。不接线。H2 仍不成立。

## 2026-09-25  第 217 轮

无训练作业。load **12.3**。GPU0/7 仍是别人的显存。不加卡，不重开 `ioe_hold`，不碰 4/6/7。

CPU `/tmp/ooo_residual.py`：剥掉 H=5 伺服后残差 SNR 线上 +0/+30/+60 只有 0.09–0.25 / 0.24–0.36 / 0.30–0.44。朝到达位锁态 stay ≥ then（线下 0.55 / 0.45，线上两边 0.45–0.61）。W=30 监督对 6372。不接线。H2 仍不成立。

## 2026-09-25  第 218 轮

主张写明不成立：把 \(I_\pi\) 当采集奖励不能抬 `eval_retrain`，公平 \(D_{\mathrm{on}}\) 与 RND 一样。H1 过、H2 不过，是代理错了，不是任务选错。不再改写 H2，不再堆 1 步项，不加卡。

## 2026-09-25  第 219 轮

无训练作业。load **8.8**（1/5/10 分 8.8 / 11.0 / 11.5）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-25  第 220 轮

无训练作业。load **8.5**（1/5/10 分 8.5 / 9.9 / 10.6）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-25  第 221 轮

无训练作业。load **15.2**（1/5/10 分 15.2 / 13.4 / 11.9）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-25  第 222 轮

无训练作业。load **9.2**（1/5/10 分 9.2 / 11.1 / 11.7）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-25  第 223 轮

无训练作业。load **10.1**（1/5/10 分 10.1 / 11.8 / 11.9）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-25  第 224 轮

无训练作业。load **15.2**（1/5/10 分 15.2 / 13.9 / 12.7）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-25  第 225 轮

无训练作业。load **13.4**（1/5/10 分 13.4 / 12.9 / 12.6）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-25  第 226 轮

无训练作业。load **9.1**（1/5/10 分 9.1 / 9.9 / 10.8）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-25  第 227 轮

无训练作业。load **19.3**（1/5/10 分 19.3 / 13.5 / 12.0）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-25  第 228 轮

无训练作业。load **14.5**（1/5/10 分 14.5 / 13.8 / 12.3）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-25  第 229 轮

无训练作业。load **14.8**（1/5/10 分 14.8 / 12.7 / 12.0）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-25  第 230 轮

无训练作业。load **12.6**（1/5/10 分 12.6 / 12.6 / 12.0）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-25  第 231 轮

无训练作业。load **11.6**（1/5/10 分 11.6 / 11.6 / 11.6）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-25  第 232 轮

无训练作业。load **16.2**（1/5/10 分 16.2 / 14.5 / 13.1）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-25  第 233 轮

无训练作业。load **8.6**（1/5/10 分 8.6 / 10.4 / 11.9）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-25  第 234 轮

无训练作业。load **11.8**（1/5/10 分 11.8 / 12.2 / 12.2）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-25  第 235 轮

无训练作业。load **11.0**（1/5/10 分 11.0 / 12.1 / 11.7）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-25  第 236 轮

无训练作业。load **11.4**（1/5/10 分 11.4 / 12.4 / 12.5）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-25  第 237 轮

无训练作业。load **14.6**（1/5/10 分 14.6 / 12.4 / 11.7）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-25  第 238 轮

无训练作业。load **12.1**（1/5/10 分 12.1 / 13.2 / 12.8）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-25  第 239 轮

无训练作业。load **11.4**（1/5/10 分 11.4 / 12.3 / 12.6）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-25  第 240 轮

无训练作业。load **12.2**（1/5/10 分 12.2 / 12.1 / 12.5）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-25  第 241 轮

无训练作业。load **14.9**（1/5/10 分 14.9 / 13.3 / 12.9）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-25  第 242 轮

无训练作业。load **10.8**（1/5/10 分 10.8 / 11.5 / 11.8）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-25  第 243 轮

无训练作业。load **15.1**（1/5/10 分 15.1 / 13.8 / 12.6）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-25  第 244 轮

无训练作业。load **11.7**（1/5/10 分 11.7 / 14.1 / 13.4）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 245 轮

无训练作业。load **14.6**（1/5/10 分 14.6 / 12.9 / 13.1）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 246 轮

无训练作业。load **8.3**（1/5/10 分 8.3 / 9.6 / 10.7）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 247 轮

无训练作业。load **11.3**（1/5/10 分 11.3 / 11.7 / 11.6）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 248 轮

无训练作业。load **12.7**（1/5/10 分 12.7 / 12.8 / 12.5）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 249 轮

无训练作业。load **11.3**（1/5/10 分 11.3 / 12.8 / 12.9）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 250 轮

无训练作业。load **12.3**（1/5/10 分 12.3 / 13.6 / 13.0）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 251 轮

无训练作业。load **12.2**（1/5/10 分 12.2 / 12.4 / 12.8）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 252 轮

无训练作业。load **8.2**（1/5/10 分 8.2 / 11.2 / 12.1）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 253 轮

无训练作业。load **11.8**（1/5/10 分 11.8 / 12.0 / 11.8）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 254 轮

无训练作业。load **13.6**（1/5/10 分 13.6 / 13.3 / 12.7）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 255 轮

无训练作业。load **16.9**（1/5/10 分 16.9 / 12.6 / 11.9）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 256 轮

无训练作业。load **13.0**（1/5/10 分 13.0 / 13.6 / 12.9）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 257 轮

无训练作业。load **15.6**（1/5/10 分 15.6 / 11.6 / 11.7）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 258 轮

无训练作业。load **10.3**（1/5/10 分 10.3 / 11.8 / 12.1）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 259 轮

无训练作业。load **10.1**（1/5/10 分 10.1 / 11.2 / 11.7）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 260 轮

无训练作业。load **13.5**（1/5/10 分 13.5 / 13.0 / 12.5）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 261 轮

无训练作业。load **19.1**（1/5/10 分 19.1 / 15.4 / 14.0）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 262 轮

无训练作业。load **12.2**（1/5/10 分 12.2 / 11.8 / 12.2）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 263 轮

无训练作业。load **8.3**（1/5/10 分 8.3 / 11.4 / 12.2）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 264 轮

无训练作业。load **12.3**（1/5/10 分 12.3 / 11.8 / 11.9）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 265 轮

无训练作业。load **12.8**（1/5/10 分 12.8 / 12.7 / 12.3）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 266 轮

无训练作业。load **9.4**（1/5/10 分 9.4 / 10.6 / 11.3）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 267 轮

无训练作业。load **15.8**（1/5/10 分 15.8 / 12.0 / 11.7）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 268 轮

无训练作业。load **13.2**（1/5/10 分 13.2 / 12.1 / 12.3）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 269 轮

无训练作业。load **13.0**（1/5/10 分 13.0 / 12.2 / 12.1）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 270 轮

无训练作业。load **6.7**（1/5/10 分 6.7 / 10.2 / 11.5）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 271 轮

无训练作业。load **12.0**（1/5/10 分 12.0 / 11.6 / 11.6）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 272 轮

无训练作业。load **12.8**（1/5/10 分 12.8 / 12.4 / 12.5）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 273 轮

无训练作业。load **13.7**（1/5/10 分 13.7 / 11.0 / 11.7）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 274 轮

无训练作业。load **8.5**（1/5/10 分 8.5 / 11.0 / 12.1）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 275 轮

无训练作业。load **17.2**（1/5/10 分 17.2 / 13.8 / 12.6）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 276 轮

无训练作业。load **16.9**（1/5/10 分 16.9 / 13.2 / 13.1）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 277 轮

无训练作业。load **12.7**（1/5/10 分 12.7 / 11.8 / 12.0）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 278 轮

无训练作业。load **10.0**（1/5/10 分 10.0 / 11.3 / 11.8）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 279 轮

无训练作业。load **11.2**（1/5/10 分 11.2 / 11.8 / 12.0）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 280 轮

无训练作业。load **13.5**（1/5/10 分 13.5 / 11.7 / 12.0）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 281 轮

无训练作业。load **11.1**（1/5/10 分 11.1 / 12.5 / 11.9）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 282 轮

无训练作业。load **14.1**（1/5/10 分 14.1 / 13.2 / 12.7）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 283 轮

无训练作业。load **11.5**（1/5/10 分 11.5 / 12.3 / 12.3）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 284 轮

无训练作业。load **10.5**（1/5/10 分 10.5 / 12.1 / 11.9）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 285 轮

无训练作业。load **10.4**（1/5/10 分 10.4 / 11.2 / 11.4）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 286 轮

无训练作业。load **10.3**（1/5/10 分 10.3 / 11.8 / 11.8）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 287 轮

无训练作业。load **16.9**（1/5/10 分 16.9 / 13.2 / 12.1）。GPU0/7 仍是别人的显存；GPU1/2/4/6 也有别人的占用。不加卡，不发明新假说。

## 2026-09-26  第 288 轮

无训练作业。load **14.9**（1/5/10 分 14.9 / 18.8 / 17.9）。GPU0/7 仍是别人的显存；GPU1/2/4/6 也有别人的占用。不加卡，不发明新假说。

## 2026-09-26  第 289 轮

无训练作业。load **20.7**（1/5/10 分 20.7 / 20.3 / 19.8）。GPU0/7 仍是别人的显存；GPU1/2/4/6 也有别人的占用。不加卡，不发明新假说。

## 2026-09-26  第 290 轮

无训练作业。load **23.9**（1/5/10 分 23.9 / 21.4 / 21.1）。GPU0/7 仍是别人的显存；GPU1/2/4/6 也有别人的占用。不加卡，不发明新假说。

## 2026-09-26  第 291 轮

无训练作业。load **19.6**（1/5/10 分 19.6 / 19.4 / 20.0）。GPU0/7 仍是别人的显存；GPU1/2/4/6 也有别人的占用。不加卡，不发明新假说。

## 2026-09-26  第 292 轮

无训练作业。load **24.2**（1/5/10 分 24.2 / 21.7 / 20.9）。GPU0/7 仍是别人的显存；GPU1/2/4/6 也有别人的占用。不加卡，不发明新假说。

## 2026-09-26  第 293 轮

无训练作业。load **19.1**（1/5/10 分 19.1 / 18.6 / 20.0）。GPU0/7 仍是别人的显存；GPU1/2/4/6 也有别人的占用。不加卡，不发明新假说。

## 2026-09-26  第 294 轮

无训练作业。load **19.5**（1/5/10 分 19.5 / 18.9 / 19.3）。GPU0/7 仍是别人的显存；GPU1/2/4/6 也有别人的占用。不加卡，不发明新假说。

## 2026-09-26  第 295 轮

无训练作业。load **25.8**（1/5/10 分 25.8 / 22.3 / 21.3）。GPU0/7 仍是别人的显存；GPU1/2/4/6 也有别人的占用。不加卡，不发明新假说。

## 2026-09-26  第 296 轮

无训练作业。load **23.4**（1/5/10 分 23.4 / 21.6 / 21.3）。GPU0/7 仍是别人的显存；GPU1/2/4/6 也有别人的占用。不加卡，不发明新假说。

## 2026-09-26  第 297 轮

无训练作业。load **17.3**（1/5/10 分 17.3 / 20.5 / 20.7）。GPU0/7 仍是别人的显存；GPU1/2/4/6 也有别人的占用。不加卡，不发明新假说。

## 2026-09-26  第 298 轮

无训练作业。load **22.5**（1/5/10 分 22.5 / 21.4 / 20.9）。GPU0/7 仍是别人的显存；GPU1/2/4/6 也有别人的占用。不加卡，不发明新假说。

## 2026-09-26  第 299 轮

无训练作业。load **20.7**（1/5/10 分 20.7 / 19.9 / 20.5）。GPU0/7 仍是别人的显存；GPU1/2/4/6 也有别人的占用。不加卡，不发明新假说。

## 2026-09-26  第 300 轮

无训练作业。load **19.4**（1/5/10 分 19.4 / 20.2 / 20.3）。GPU0/7 仍是别人的显存；GPU1/2/4/6 也有别人的占用。不加卡，不发明新假说。

## 2026-09-26  第 301 轮

无训练作业。load **20.1**（1/5/10 分 20.1 / 21.6 / 20.9）。GPU0/7 仍是别人的显存；GPU1/2/4/6 也有别人的占用。不加卡，不发明新假说。

## 2026-09-26  第 302 轮

无训练作业。load **19.4**（1/5/10 分 19.4 / 19.1 / 19.5）。GPU0/7 仍是别人的显存；GPU1/2/4 也有别人的占用。不加卡，不发明新假说。

## 2026-09-26  第 303 轮

无训练作业。load **14.4**（1/5/10 分 14.4 / 12.3 / 14.1）。GPU0/7 仍是别人的显存；GPU1/2/4/6 已空出。不加卡，不发明新假说。

## 2026-09-26  第 304 轮

无训练作业。load **13.2**（1/5/10 分 13.2 / 13.6 / 13.2）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 305 轮

无训练作业。load **7.6**（1/5/10 分 7.6 / 9.3 / 10.7）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 306 轮

无训练作业。load **15.2**（1/5/10 分 15.2 / 14.4 / 12.4）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 307 轮

无训练作业。load **12.2**（1/5/10 分 12.2 / 12.1 / 12.0）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 308 轮

无训练作业。load **14.6**（1/5/10 分 14.6 / 11.7 / 11.9）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 309 轮

无训练作业。load **12.5**（1/5/10 分 12.5 / 11.5 / 11.4）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 310 轮

无训练作业。load **12.2**（1/5/10 分 12.2 / 13.1 / 12.9）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 311 轮

无训练作业。load **16.9**（1/5/10 分 16.9 / 13.8 / 13.0）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 312 轮

无训练作业。load **11.5**（1/5/10 分 11.5 / 12.5 / 12.6）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 313 轮

无训练作业。load **16.4**（1/5/10 分 16.4 / 14.4 / 13.6）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 314 轮

无训练作业。load **13.6**（1/5/10 分 13.6 / 13.7 / 13.5）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 315 轮

无训练作业。load **16.3**（1/5/10 分 16.3 / 13.2 / 12.5）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-26  第 316 轮

无训练作业。load **5.6**（1/5/10 分 5.6 / 9.6 / 11.3）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 317 轮

无训练作业。load **12.4**（1/5/10 分 12.4 / 11.0 / 11.4）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 318 轮

无训练作业。load **9.9**（1/5/10 分 9.9 / 12.8 / 13.2）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 319 轮

无训练作业。load **14.3**（1/5/10 分 14.3 / 13.3 / 12.8）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 320 轮

无训练作业。load **12.4**（1/5/10 分 12.4 / 12.7 / 12.5）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 321 轮

无训练作业。load **7.7**（1/5/10 分 7.7 / 10.9 / 11.8）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 322 轮

无训练作业。load **15.2**（1/5/10 分 15.2 / 13.3 / 12.5）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 323 轮

无训练作业。load **11.8**（1/5/10 分 11.8 / 11.5 / 11.5）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 324 轮

无训练作业。load **16.1**（1/5/10 分 16.1 / 14.6 / 13.4）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 325 轮

无训练作业。load **16.3**（1/5/10 分 16.3 / 15.1 / 14.1）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 326 轮

无训练作业。load **13.9**（1/5/10 分 13.9 / 12.0 / 12.6）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 327 轮

无训练作业。load **15.8**（1/5/10 分 15.8 / 15.3 / 14.1）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 328 轮

无训练作业。load **9.8**（1/5/10 分 9.8 / 10.5 / 11.9）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 329 轮

无训练作业。load **17.6**（1/5/10 分 17.6 / 13.1 / 12.0）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 330 轮

无训练作业。load **11.0**（1/5/10 分 11.0 / 10.6 / 11.0）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 331 轮

无训练作业。load **9.3**（1/5/10 分 9.3 / 11.5 / 11.5）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 332 轮

无训练作业。load **9.0**（1/5/10 分 9.0 / 10.4 / 11.1）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 333 轮

无训练作业。load **12.2**（1/5/10 分 12.2 / 11.8 / 11.7）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 334 轮

无训练作业。load **14.5**（1/5/10 分 14.5 / 11.5 / 11.1）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 335 轮

无训练作业。load **12.3**（1/5/10 分 12.3 / 11.2 / 11.5）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 336 轮

无训练作业。load **10.6**（1/5/10 分 10.6 / 13.3 / 12.9）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 337 轮

无训练作业。load **13.2**（1/5/10 分 13.2 / 12.9 / 12.7）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 338 轮

无训练作业。load **10.5**（1/5/10 分 10.5 / 10.2 / 11.6）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 339 轮

无训练作业。load **6.8**（1/5/10 分 6.8 / 11.4 / 12.3）。GPU0/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 340 轮

无训练作业。load **10.8**（1/5/10 分 10.8 / 11.6 / 11.7）。GPU0/7 仍是别人的显存；GPU1 也有别人的占用。不加卡，不发明新假说。

## 2026-09-27  第 341 轮

无训练作业。load **15.7**（1/5/10 分 15.7 / 18.1 / 16.5）。GPU0/7 仍是别人的显存；GPU1/2 也有别人的占用。不加卡，不发明新假说。

## 2026-09-27  第 342 轮

无训练作业。load **9.9**（1/5/10 分 9.9 / 11.9 / 14.6）。GPU0/7 仍是别人的显存；GPU1/2 也有别人的占用。不加卡，不发明新假说。

## 2026-09-27  第 343 轮

无训练作业。load **12.0**（1/5/10 分 12.0 / 11.8 / 13.1）。GPU0/7 仍是别人的显存；GPU1/2 也有别人的占用。不加卡，不发明新假说。

## 2026-09-27  第 344 轮

无训练作业。load **10.1**（1/5/10 分 10.1 / 10.4 / 11.8）。GPU0/7 仍是别人的显存；GPU1/2 也有别人的占用。不加卡，不发明新假说。

## 2026-09-27  第 345 轮

无训练作业。load **15.2**（1/5/10 分 15.2 / 12.6 / 12.1）。GPU0/7 仍是别人的显存；GPU1/2 也有别人的占用。不加卡，不发明新假说。

## 2026-09-27  第 346 轮

无训练作业。load **20.9**（1/5/10 分 20.9 / 16.6 / 14.0）。GPU0/7 仍是别人的显存；GPU1/2 也有别人的占用。不加卡，不发明新假说。

## 2026-09-27  第 347 轮

无训练作业。load **20.0**（1/5/10 分 20.0 / 18.4 / 17.3）。GPU0/7 仍是别人的显存；GPU1/2 也有别人的占用。不加卡，不发明新假说。

## 2026-09-27  第 348 轮

无训练作业。load **24.3**（1/5/10 分 24.3 / 21.5 / 20.0）。GPU0/7 仍是别人的显存；GPU1/2 也有别人的占用。不加卡，不发明新假说。

## 2026-09-27  第 349 轮

无训练作业。load **13.3**（1/5/10 分 13.3 / 14.6 / 17.0）。GPU0/7 仍是别人的显存；GPU1/2 也有别人的占用。不加卡，不发明新假说。

## 2026-09-27  第 350 轮

无训练作业。load **12.6**（1/5/10 分 12.6 / 12.8 / 14.7）。GPU0/7 仍是别人的显存；GPU1/2 也有别人的占用。不加卡，不发明新假说。

## 2026-09-27  第 351 轮

无训练作业。load **10.5**（1/5/10 分 10.5 / 12.4 / 12.9）。GPU0 已空出；GPU1/2/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 352 轮

无训练作业。load **12.0**（1/5/10 分 12.0 / 11.9 / 12.6）。GPU0 仍空；GPU1/2/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 353 轮

无训练作业。load **19.1**（1/5/10 分 19.1 / 15.4 / 13.5）。GPU0 仍空；GPU1/2/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 354 轮

无训练作业。load **15.5**（1/5/10 分 15.5 / 15.1 / 14.6）。GPU0 仍空；GPU1/2/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 355 轮

无训练作业。load **10.6**（1/5/10 分 10.6 / 12.1 / 13.3）。GPU0 仍空；GPU1/2/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 356 轮

无训练作业。load **15.4**（1/5/10 分 15.4 / 15.2 / 15.2）。GPU0 又被占；GPU1/2/4/5/7 也是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 357 轮

无训练作业。load **15.5**（1/5/10 分 15.5 / 16.8 / 16.5）。GPU0/1/2/4/5/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 358 轮

无训练作业。load **13.3**（1/5/10 分 13.3 / 17.1 / 17.3）。GPU0/1/2/4/5/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 359 轮

无训练作业。load **19.9**（1/5/10 分 19.9 / 17.3 / 17.0）。GPU0/1/2/4/5/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 360 轮

无训练作业。load **11.1**（1/5/10 分 11.1 / 15.5 / 16.2）。GPU0/1/2/4/5/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 361 轮

无训练作业。load **16.5**（1/5/10 分 16.5 / 15.7 / 15.6）。GPU0/1/2/4/5/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 362 轮

无训练作业。load **15.7**（1/5/10 分 15.7 / 15.4 / 15.8）。GPU0/1/2/4/5/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 363 轮

无训练作业。load **18.4**（1/5/10 分 18.4 / 15.0 / 15.4）。GPU0/1/2/4/5/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-27  第 364 轮

无训练作业。load **20.0**（1/5/10 分 20.0 / 18.0 / 17.0）。GPU0/1/2/4/5/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-28  第 365 轮

无训练作业。load **20.5**（1/5/10 分 20.5 / 16.5 / 15.6）。GPU0/1/2/4/5/7 仍是别人的显存。不加卡，不发明新假说。

## 2026-09-28  停止巡检

用户说结束。已关掉 `loop-ooo-explore` 定时器。5090 上无 oorl 作业。IOE 主张维持不成立。不接线，不加卡。
