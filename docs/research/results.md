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
| 2026-09-23 16:37 | kitchen mixed | IOE from scratch | 0 | 0 | [fvtxwkpx](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/fvtxwkpx) | **作废** | **0*** | — | 仍写出脏 \(D_{\mathrm{on}}\)：988541/1e6 行动作 NaN（11459 步后）。已挪到 `runs/buffers/poisoned/` |
| 2026-09-23 17:49 | kitchen mixed | shared offline IQL | 0 | 1 | wandb offline `nsj2itdb` | **完成** | — | — | `runs/ckpts/D4RL_kitchen_mixed-v2_offline_s0.pt`（14M） |
| 2026-09-23 19:15 | kitchen mixed | RND from ckpt | 0 | 1 | [n3tujtnd](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/n3tujtnd) | **作废** | **0** | **0*** | \(D_{\mathrm{on}}\) 99.5% 动作是 NaN（5116 步后全坏）。重训 Q 全 NaN，`eval_retrain=0` 不是任务失败 |
| 2026-09-23 19:53 | kitchen mixed | IOE from ckpt | 1 | 2 | [mw46td1c](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/mw46td1c) | 作废 | — | — | 7 min 即 IOE NaN，已停 |
| 2026-09-23 20:03 | kitchen mixed | IOE from ckpt | 1 | 2 | [fncvei39](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/fncvei39) | **作废** | **0*** | — | sanitizer 把 bonus 置 0；和 RND 一样，上线后 Q 也 NaN |
| 2026-09-23 23:00 | kitchen mixed | IOE from ckpt | 1 | 0 | [dkugp8mf](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/dkugp8mf) | **完成** | **834** | **819** | 200 点。近 10 次 **950** / 近 20 次 **998**，最高 **1209**。最后三点 934, 910, **819** 是回落。`D_on` 457M，0 NaN |
| 2026-09-23 23:00 | kitchen mixed | RND from ckpt | 0 | 1 | [ty3cd6c9](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/ty3cd6c9) | **完成** | **874** | **877** | 200 点。近 10 次 **997** / 近 20 次 **983**，最高 **1272**。最后两点 895, **877** 是回落。`D_on` 457M，0 NaN |
| 2026-09-24 06:01 | kitchen mixed | IOE from ckpt | 2 | 0 | [3de4ppuu](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/3de4ppuu) | **完成** | **1112** | **1084** | 200 点。近 10 次 **1114** / 近 20 次 **1133**，最高 **1324**。`train/q1` 最后 169，0 NaN。`D_on` 457M，0 NaN。`nonfinite_rate` 全程 0 |
| 2026-09-24 06:01 | kitchen mixed | RND from ckpt | 1 | 1 | [n0lqs61o](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/runs/n0lqs61o) | **完成** | **1044** | **1118** | 200 点。近 10 次 **1060** / 近 20 次 **1068**，最高 **1335**。`train/q1` 最后 164，0 NaN。`D_on` 457M，0 NaN |

## 公平对照（同一份 offline 头，同一 \(B\)，同一 \(\mathcal{A}_{\mathrm{ext}}\)）

| 方法 | seed | `eval_retrain/score` | `eval/score` | 探索头 |
|------|------|----------------------|--------------|--------|
| RND | 0 | **15420** | 15365 | 11661 |
| IOE | 1 | **15396** | 15313 | 11316 |
| RND | 1 | **15548** | 15406 | 10413 |
| IOE | 2 | **15402** | 15484 | 12611 |
| RND | 2 | **15537** | 15299 | 12025 |

from-ckpt 均值：最后一点 RND n=3 为 **15502**，IOE n=2 为 **15399**（Δ103）。近 20 次 RND **15440** / IOE **15348**（Δ92）。200 点全程均值 RND **14437** / IOE **14477**（IOE 高 40）。seed 间 RND 最后一点本身就有 128 的跨度。无论用哪一窗，H2 在 halfcheetah medium 上都不成立。探索头 10–13k，剥削重训 15.3–15.5k，H4 成立。全预算 IOE s0 **15529** 不能直接比。

半人马六份 \(D_{\mathrm{on}}\) 都是 1e6、动作 0 NaN。探索者回合大约 9.7k–10.3k。obs MMD² 全在 \(10^{-4}\) 量级（有的无偏估计略负），方法间和 seed 间分不开。和厨房一样：IOE 与 RND 采到的数据几乎一样。

### kitchen mixed from-ckpt（`obs_clip=10`，同一份 offline 头）

| 方法 | seed | `eval_retrain` 最后一点 | 近 10 次 | 近 20 次 | 最高 | 在线剥削头 | 探索头 |
|------|------|-------------------------|----------|----------|------|------------|--------|
| RND | 0 | **877** | 997 | 983 | 1272 | 874 | 793 |
| IOE | 1 | **819** | 950 | 998 | 1209 | 834 | 640 |
| RND | 1 | **1118** | 1060 | 1068 | 1335 | 1044 | 833 |
| IOE | 2 | **1084** | 1114 | 1133 | 1324 | 1112 | 868 |

按最后一次 `eval_retrain`：第一对 RND **877** vs IOE **819**（Δ58）；第二对 RND **1118** vs IOE **1084**（Δ34）。两对都是 RND 略高，都小于厨房约 200 的单点噪声。近 20 次反过来：第一对 983 vs 998，第二对 1068 vs 1133，IOE 略高。200 点全程均值：第一对 RND **1007** / IOE **979**；第二对 RND **1048** / IOE **1099**。n=2 均值：最后一点 RND **997** / IOE **952**；近 20 次 RND **1026** / IOE **1066**；全程 RND **1028** / IOE **1039**。**H2 在 kitchen mixed 上不成立**。H4 成立：探索头 640–868，重训平台大约 980–1130。seed 间平台差约 80–200，比方法差更大。

IOE 没有被置零：两次 kitchen IOE 的 `ioe_bonus_mean` 各 20000 点，全程 0 NaN、0 个恰好 0。均值约 **0.094 / 0.100**，约 98% 为正（19598 / 19617），`pos_rate` 均值约 0.47。`nonfinite_rate` 全程 0。H2 失败不是「bonus 没加上」。

kitchen mixed 上一轮 online **数值崩坏，不能当对照**。根因不是环境恒 0：

- RND \(D_{\mathrm{on}}\) 观测有限（[-4.8, 7.4]），但 **99.5% 动作是 NaN**（前 5116 步正常，之后全坏）。
- 数据集拟合的 obs-norm 里，物体 qpos/qvel 标准差可到 \(2\times10^{-6}\)。策略一碰到物体，\(z\) 到 **3e4**。Actor / Q 随后 NaN。
- RND / 公平 IOE / from-scratch 的 `exploit/train/q1` 都在上线后变成 NaN。RND 重训 Q 也全是 NaN，所以连续 `eval_retrain=0` **不是**「任务太难」，是在用脏 \(D_{\mathrm{on}}\) 训。
- IOE 诊断 NaN 是同一件事的下游：Q 已经非有限，再乘 \(\nabla_a Q\) 就是 \(0\times\infty\)。旧 sanitizer 把 bonus 置 0，等于没做 IOE。

修复（RND / IOE 共用，不改 IQL 超参）：`obs_clip=10`；IQL 遇到非有限 loss 跳过该步；rollout 动作 `nan_to_num`；IOE 对 \(\nabla_a Q\) **clamp 而不是置 0**，诊断用有限均值。脏 run 作废，从同一份 kitchen ckpt 重采。

`obs_clip=10` 重采已经写出干净 \(D_{\mathrm{on}}\)，对照成立：

- 两份 buffer 都是 1e6 × 59 / 9，**动作 0 NaN**（旧脏 RND 从第 5116 步起 994884/1e6 行坏掉）。观测有限，奖励在 \([0,4]\)。
- 探索者回合回报（不是主指标）：RND **665 ± 259**（2120/2223 非 0，max 1250）；IOE **645 ± 268**（2095/2223 非 0，max 1298）。接近，支持 H4。
- 在线剥削头终窗：IOE 最后 **812**（101 次全非 0，max **1106**，近 10 次均值 886）；RND 最后 **728**（max 1060，近 10 次均值 847）。领先来回倒过，不当终值。
- 重训 Q 两边都有限（IOE 最后 `train/q1`~163，RND ~171），和脏 run「重训 Q 500/500 NaN」相反。
- **RND 终值**：最后一点 **877**（200/200）。近 10 次 **997**，近 20 次 **983**，最高 **1272**。最后 15 点里多数仍在 1000–1080，末尾 895 / 877 是回落。
- **IOE 终值**：最后一点 **819**（200/200）。近 10 次 **950**，近 20 次 **998**，最高 **1209**。最后 15 点里也有 1092 / 1087，末尾 934 / 910 / 819 是回落。
- 按最后一点 RND 高 58；按近 20 次 IOE 高 15。都小于厨房评估噪声。第一对 seed **不支持 H2**。
- 第二对两边都已写出干净 \(D_{\mathrm{on}}\)（1e6 × 59 / 9，**动作 0 NaN**），对照成立。
- IOE s2 `ioe_seed2.npz`：观测 [-10.6, 13.6]，奖励 \([0,4]\)。探索者回合 **675 ± 281**（2120/2223 非 0，max 1327）。5116 前后 `|a|` 1.28 / 1.03。
- RND s1 `rnd_seed1.npz`：探索者回合 **648 ± 284**（2084/2223 非 0，max 1335）。5116 前后 `|a|` 1.53 / 1.07。
- 在线剥削头终值（完成 run 最后一点）：IOE **1112**，RND **1044**。不当主指标。
- **第二对 RND 终值**：最后一点 **1118**（200/200）。近 10 次 **1060**，近 20 次 **1068**，最高 **1335**。197/200 非 0。`train/q1` 最后 164。在线剥削头 **1044**，探索头 833。
- **第二对 IOE 终值**：最后一点 **1084**（200/200）。近 10 次 **1114**，近 20 次 **1133**，最高 **1324**。195/200 非 0。`train/q1` 最后 169。`nonfinite_rate` 全程 0。在线剥削头 **1112**，探索头 868。
- 按最后一点两对都是 RND 略高（Δ58 / Δ34）；按近 20 次两对都是 IOE 略高（Δ15 / Δ65）。都在噪声里。**H2 不成立**。H4 成立。
- \(D_{\mathrm{on}}\) 分布几乎一样（CPU MMD，不是主指标）。方法内 / 方法间同一个量级：同对 IOE–RND 为 0.016 / 0.006；同方法跨 seed 为 RND 0.012、IOE 0.007。最小的反而是跨对的 IOE s1 vs RND s1（0.002）。方法不是 \(D_{\mathrm{on}}\) 几何的主因。
- 探索者回报上 10% 分位跟着重训平台走，不跟着方法走：第一对 p90 **835–938**（重训平台 ~980）；第二对 p90 **1020–1033**（平台 ~1100）。
- 厨房物体占用（CPU，从 \(D_{\mathrm{on}}\) 观测重算 persistent +n，阈值 0.3；与存盘奖励直方图几乎重合）：

  | 方法 | seed | 微波炉 步占用 | 水壶 | 下炉 | 电灯 | 步级 n=2 | 步级 n=3 | 回合曾到 n=3 | p90 |
  |------|------|----------------|------|------|------|----------|----------|--------------|-----|
  | RND | 0 | 80.2% | 58.6% | 7.1% | 1.8% | 51.4% | 6.8% | 16.6% | 938 |
  | IOE | 1 | 78.3% | 55.0% | 7.6% | 2.0% | 50.0% | 5.7% | 13.5% | 835 |
  | RND | 1 | 77.7% | 53.4% | 10.0% | 2.6% | 45.2% | 8.5% | 18.2% | 1020 |
  | IOE | 2 | 78.4% | 56.5% | 10.0% | 4.8% | 44.3% | 11.0% | 25.6% | 1033 |

  四条探索者都卡在 **微波炉+水壶**（约一半步 n=2；n=4 < 0.4%）。下炉 / 电灯几乎没打开。第一对 n=3 约 6–7%，第二对 8–11%，正好对上重训平台 ~980 vs ~1100。方法差小于这对差。IOE s2 电灯 / n=3 略多，和该对近 20 次 / 全程均值 IOE 略高一致；最后一点仍是 RND 高，是噪声。未列入 mixed 的滑柜 / 铰链 / 上炉占用 0–6%，两边一样不乱跑。
- 探索者后半段都在涨（第一对 565→766 / 556→733；第二对 554→742 / 589→761），不是一边学会、一边卡住。
- 线下 \(D_{\mathrm{off}}\)（Minari mixed-v2，156560 步 / 621 回合；flat obs 与 `achieved_goal` 占用一致）**并不缺**后两个物体：

  | 数据 | 微波炉 | 水壶 | 下炉 | 电灯 | 步级 n=3 | 回合曾到 n=3 | 回合回报 |
  |------|--------|------|------|------|----------|--------------|----------|
  | \(D_{\mathrm{off}}\) | 48.0% | 38.8% | **33.6%** | **14.7%** | 9.8% | **42.7%** | 343 ± 92 |
  | \(D_{\mathrm{on}}\) 四条 | 78–80% | 53–59% | **7–10%** | **2–5%** | 6–11% | **14–26%** | 645–675 |

  线上相对线下：微波炉 / 水壶采多了，下炉少 3–5 倍，电灯少 3–7 倍。\(D_{\mathrm{off}}\) 有 43% 的回合到过 3 任务、0 个到 4；线上只有 14–26% 到 3。
- 稀有物体不是「靠近了但差 0.3 没完成」，是**根本没去**。下炉休息位距离约 0.88，电灯约 0.69：

  | 数据 | 下炉 <0.3 | 下炉 <0.5 | 下炉 p10 | 电灯 <0.3 | 电灯 <0.5 | 电灯 p10 |
  |------|-----------|-----------|----------|-----------|-----------|----------|
  | \(D_{\mathrm{off}}\) | 33.6% | 35.6% | **0.05** | 14.7% | 15.3% | **0.01** |
  | RND s0 / IOE s1 | 7.1 / 7.6% | 11.5 / 11.7% | 0.42 / 0.41 | 1.8 / 2.0% | 3.0 / 3.4% | **0.68 / 0.68** |
  | RND s1 / IOE s2 | 10.0 / 10.0% | 14.9 / 14.4% | 0.30 / 0.30 | 2.6 / 4.8% | 3.8 / 6.4% | 0.68 / 0.64 |

  线下离开休息位就几乎完成。线上电灯的 p10 还停在休息位；下炉 p10 0.30–0.42，也到不了 0.3 球。IOE 与 RND 同一量级。
- 训练是 natural **50/50 batch**，不是按条数 6:1。50/50 之后下炉完成率从 33.6% 被冲到 **20–22%**，电灯从 14.7% 冲到 **8–10%**。IOE 没有把采集拧向这些被冲淡的物体。这就是 H2 打平的数据原因。
- 四份公平 \(D_{\mathrm{on}}\) 再查：动作 **0 / 1e6 NaN**，5116 之后也干净。旧三份作废结论不变。
- in-loop `eval_retrain` 已经是同一 \(\mathcal{A}_{\mathrm{ext}}\) 换 \(D_{\mathrm{on}}\)。独立重训只是复现。load ~9–12，GPU6/7 仍有别人的显存。这轮不加卡。不铺第三对、不铺半人马。GPU0–5 空，4/6/7 不碰。

## 文献与机制（H2 失败不是「没跑够」）

完整推导在 [ioe_method.md §8](ioe_method.md)。要点：

- H2 写的是「\(D_{\mathrm{off}}\) 缺高优势动作」。HC medium 不缺。kitchen mixed 按 Fu et al. (2020) / Gupta et al. (2019) 是**拼接**题：线下四个物体都有，没有任何一条演示走完四个。OOO 原文的「难探索」是把目标附近从 \(D_{\mathrm{off}}\) 删掉（antmaze-goal-missing），不是 mixed。
- Hampel / Koh & Liang 的影响、Hu et al. (2025) 的 IIF，打分的都是**已经在 buffer 里的** \(z\)。把 IIF 翻成采集奖励，到不了休息位以外的电灯 / 下炉。\(I_\pi\) 只在当前 \(\mu\) 的邻域线性化；AWR 的 \(w\) 还把伸手去拧炉子的 OOD 动作压成 0。
- Basu et al. (ICLR 2021)：深度网上一阶影响本身脆。H1（一步 AWR）可以过，H2（从零重训 2e6）仍可以输。
- RND 在厨房也采不到稀有物体：没碰到的物体维标准差可到 \(10^{-6}\)，休息位看起来「已经见过」。OOO 原文 kitchen 用 RND 系数 10、在线 4e6；我们协议是 0.5 / 1e6，不能为了追他们的表改 \(\mathcal{A}_{\mathrm{ext}}\)。
- 50/50 混合把下炉从 34% 冲到 20–22%。下一代理必须带占用差 / 混合权重，而不是再调 \(I_\pi\) 的 clamp。第三对 seed 预期仍是两任务塌缩，这轮不加。

`I_{\mathrm{mix}}` 占用差（CPU，假说还没上训练）：只微波炉+水壶、没有下炉/电灯的步，线下 **11.2%**，线上 **42–50%**。有下炉或电灯的步，线下 **41.5%**，线上 **8.7–14.2%**。任务权重 \(\max(0,\hat u_{\mathrm{off}}-\hat u_{\mathrm{on}})\)：微波炉 / 水壶 = **0**，下炉 **0.24–0.27**，电灯 **0.10–0.13**。因此线上那一半「简单两任务」步的混合项是 0，稀有步才约 0.20–0.24。IOE / RND 四条同一结构。load ~14，不加卡。
