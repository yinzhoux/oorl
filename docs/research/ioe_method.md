# Influence-Optimal Exploration (IOE)

本文给出 OOO 目标下 \(\pi_{\mathrm{exp}}\) 的一个**一阶、可计算**代理，而不是再引入与 \(J(\pi_{\mathrm{ext}})\) 无直接关系的新奇性奖励。

主文问题见 [ooo_exploration_objective.md](../ooo_exploration_objective.md)。实现：`algos/modules/influence.py`，由 `iql-ooo` 的 `explore_bonus: ioe` 调用。

---

## 1. 问题写成双层规划

固定 \(D_{\mathrm{off}}\)、预算 \(B\)、剥削训练器 \(\mathcal{A}_{\mathrm{ext}}\)（本仓库为 IQL + 约定的混合比与更新次数）。令

\[
\theta^\star(D)=\mathcal{A}_{\mathrm{ext}}(D),\qquad
J(\theta)=\mathbb{E}_{s_0}\big[V^{\pi_\theta}(s_0)\big].
\]

目标是

\[
\max_{\pi_{\mathrm{exp}}}
\mathbb{E}_{D_{\mathrm{on}}\sim\pi_{\mathrm{exp}}}
\Bigl[J\bigl(\theta^\star(D_{\mathrm{off}}\cup D_{\mathrm{on}})\bigr)\Bigr]
\quad\text{s.t.}\quad |D_{\mathrm{on}}|\le B.
\]

这不是“让探索者自己回报高”，而是**让新数据最能提高剥削策略的任务回报**。OOO 原文用 RND 做乐观探索，那是覆盖启发式，不是这个双层目标的驻点条件。

---

## 2. 从统计学借来的影响函数

把 \(\mathcal{A}_{\mathrm{ext}}\) 在当前参数 \(\theta\) 附近看成对 IQL 经验损失的一步（或局部）ERM：

\[
L(\theta;D)=\frac1{|D|}\sum_{z\in D}\ell(\theta;z).
\]

给数据集加一个无穷小权重 \(\varepsilon\) 的新转移 \(z\)。隐函数定理给出经典影响函数（Hampel 1974；Koh & Liang 2017）

\[
\frac{\mathrm{d}\theta}{\mathrm{d}\varepsilon}\Big|_{\varepsilon=0}
=-H_\theta^{-1}\nabla_\theta\ell(\theta;z),
\qquad
I(z)=\nabla_\theta J(\theta)^\top\frac{\mathrm{d}\theta}{\mathrm{d}\varepsilon}
=-\nabla_\theta J(\theta)^\top H_\theta^{-1}\nabla_\theta\ell(\theta;z).
\]

Hessian-向量积在深度 IQL 上不稳且贵。TracIn / 一阶展开（Pruthi et al. 2020；Hu et al. 2025, *Snapshot of Influence*）用可微代理 \(f\approx J\) 与一步梯度下降 \(\Delta\theta=-\eta\nabla\ell\)：

\[
\Delta f\approx-\eta\langle\nabla_\theta f(\theta),\,\nabla_\theta\ell(\theta;z)\rangle.
\]

于是采集目标是：**收集使 \(\langle\nabla f,\nabla\ell\rangle\) 尽量负的 \(z\)**（一步剥削更新后 \(f\) 上升）。定义

\[
\tilde I(z)=-\langle\nabla_\theta f(\theta),\,\nabla_\theta\ell(\theta;z)\rangle.
\]

这与“先收集、再按影响过滤”的 IIF 方向相反：OOO 允许我们把**影响当作采集奖励**，因为评估不再绑定 \(\pi_{\mathrm{exp}}\)。

---

## 3. IQL 上的闭式一阶量

本仓库 IQL 的策略提取是 AWR：

\[
\ell_\pi(\theta;s,a)=-w(s,a)\log\pi_\phi(a\mid s),
\qquad
w=\exp\bigl(\beta(Q(s,a)-V(s))\bigr).
\]

Actor 为对角高斯（`clamp` 后处理不改高斯对数概率）。取代理

\[
f(\theta)=Q\bigl(s,\mu_\phi(s)\bigr)
\]

（当前状态上、沿剥削均值的 Q；离线预训练后这是 \(J\) 的常用可微代理）。对均值 \(\mu\) 线性化：

\[
\nabla_\mu\ell_\pi \propto w\,(\mu-a),\qquad
\nabla_\mu f=\nabla_a Q(s,\mu).
\]

一步 AWR 把 \(\mu\) 拉向 \(a\)，幅度正比于 \(w\)。因此

\[
\boxed{
I_\pi(s,a)=w(s,a)\,(a-\mu(s))\cdot\nabla_a Q(s,\mu(s))
}
\]

含义：

- 只采集**会被 AWR 高权重提取**、并且**把 \(\mu\) 推向 Q 上升方向**的动作；
- 已在数据里、权重低、或与 \(\nabla_a Q\) 反向的动作，一阶影响为负或接近 0；
- 这不是“探索者自己走高 Q”，而是“这段 \((s,a)\) 写进 \(D_{\mathrm{on}}\) 之后，\(\mathcal{A}_{\mathrm{ext}}\) 会把 \(\pi_{\mathrm{ext}}\) 往提高 \(J\) 的方向改”。

由 performance-difference lemma：\(\Delta J\approx\mathbb{E}_s[A(s,\pi_{\mathrm{new}})-A(s,\pi_{\mathrm{old}})]\)。高斯均值移动 \(\Delta\mu\propto w(a-\mu)\) 时，上式的一阶项正是 \(I_\pi\)。

### 可选：Q 拟合的试验设计项

\(I_\pi\) 把当前 \(Q\) 当作真。若要同时降低剥削占用上的 Bellman 误差（G / A-optimal design 的占用加权形式），可加

\[
I_Q(z)=\lvert\delta(z)\rvert\,\exp\bigl(-\overline{\|a-\mu\|_2^2}/(2b^2)\bigr),
\qquad
\delta=Q(s,a)-(r+\gamma(1-d)V(s')).
\]

默认 `ioe_q_coef = 0`：主方法只用 \(I_\pi\)。\(I_Q\) 作为消融，不是主主张。

覆盖的边际收益递减（同一 \((s,a)\) 再采一次，杠杆/影响变小）可用 RND 预测误差作新近代理：

\[
\tilde I_{\mathrm{cov}}(z)=\tilde I(z)\cdot r_{\mathrm{RND}}(z)^{\rho}.
\]

对应 `explore_bonus: ioe_rnd`。\(\rho=0\) 退回纯 IOE。

---

## 4. 算法（固定 \(\mathcal{A}_{\mathrm{ext}}\)）

与现有 OOO 循环相同，只改探索奖励：

1. 离线：两条 IQL 头在 \(D_{\mathrm{off}}\) 上预训练；IOE 用当前剥削头打分。
2. 在线：只有 \(\pi_{\mathrm{exp}}\) 与环境交互。混合 batch 上计算 \(\tilde I\)，探索头优化 \(r+\alpha\tilde I_{\mathrm{rms}}\)，剥削头仍只看任务 \(r\)。
3. 预算用尽后：用**同一个** IQL 协议在 \(D_{\mathrm{off}}\cup D_{\mathrm{on}}\) 上重训新鲜剥削头。

比较时不得改 IQL 超参、混合日程、预算 \(B\)。主指标是 `eval/score`（在线剥削）与 `eval_retrain/score`（最终重训），**不是**探索者回报。

---

## 5. 与已有工作的关系

| 工作 | 用了什么 | 和本目标的差距 |
|------|----------|----------------|
| OOO (Sobol Mark et al. 2023) | 解耦 + RND | 提出了问题框架；探索仍是新奇性启发式 |
| 最优试验设计 / DOE-finetune (NeuRIPS 2023) | 为下游策略设计一条采集策略 | 理论设定偏表格/可稀疏化 MDP |
| Safe optimal design (Zhu et al.) | 日志策略的 G-optimal | 上下文/bandit，不是连续控制 OOO |
| Active offline RL (AAAI 2025 等) | 表征ensemble 不确定性 | 采集“没见过的”，不是“对 \(\mathcal{A}_{\mathrm{ext}}\) 有用的” |
| Snapshot of Influence (Hu et al. 2025) | 在线 RL 的 TracIn 归因与过滤 | 过滤已采数据；我们把它**翻成采集目标** |

IOE 的主张：在解耦之后，探索的正当目标是**数据对固定剥削学习器的影响**，而这是统计学里已经定义好的对象。

---

## 6. 可证伪的假说

1. **H1（代理有效）** 在冻结剥削 \(Q\) 时，对高 \(I_\pi\) 子集做一步 AWR，\(\Delta Q(s,\mu(s))\) 应高于低 \(I_\pi\) 子集；单点上 \(I_\pi\) 与有限差分 \(\Delta f\) 的 Spearman \(\rho>0\)。CPU 单测覆盖此条。
2. **H2（主指标）** 同一 \(D_{\mathrm{off}},B,\mathcal{A}_{\mathrm{ext}}\) 下，IOE 的 `eval_retrain/score` 应不低于 RND，并在“离线数据缺高优势动作”的任务上拉开。
3. **H3（机制）** 增益应跟着 \(D_{\mathrm{on}}\) 走，而不是跟着探索器实现走：同一套 `main_ooo_retrain.py` + 同一 \(T\) 下，IOE 采到的 npz 重训应优于 RND 采到的 npz。
4. **H4（不是探索者自己变强）** 允许 `eval_explore/score` 低于 RND，只要剥削 \(J\) 更高。

一阶式是**近视**的：它近似“再做一步 AWR”的 \(\Delta J\)，不是完整 \(\mathcal{A}_{\mathrm{ext}}\) 轨迹。这是影响函数的标准局部化；H1 检验的是这个局部命题，H2/H3 才谈全预算。

---

## 7. 已知缺口（实验前）

- \(f=Q(s,\mu(s))\) 在 \(Q\) 严重外推时偏；IQL 本身悲观不足。
- 闭式式忽略 `clamp` 边界与高阶（\(Q\) 更新改变未来 \(w\)）。
- 负影响转移对校正 \(Q\) 仍可能有用；主方法默认不专门采集它们。
- H3 需要采集时 `--train.save-online-buffer`。

---

## 8. 全预算之后：H2 为什么失败

数字见 [results.md](results.md)。这里只把公式、文献和厨房占用对上。H1 单测仍成立；H2 在 halfcheetah medium 与 kitchen mixed 上都不成立；H4 成立。

### 8.1 两个任务都不满足 H2 写的前提

H2 原文指望「离线数据缺高优势动作」时拉开。实际跑的两份数据都不是这种：

- **halfcheetah medium**：单模态运动。六份 \(D_{\mathrm{on}}\) 的 obs MMD² 都在 \(10^{-4}\)，方法和 seed 分不开。
- **kitchen mixed**：D4RL 明文写的是拼接题，不是「没见过物体」。Fu et al. (2020) / Gupta et al. (2019, *Relay Policy Learning*)：mixed「没有任何一条演示走完全程，每条只完成不同的子任务，智能体必须把子轨迹拼起来」。Minari mixed-v2 同样：621 回合、156560 步，四个目标物体都在数据里，只是从未按顺序做完四个。我们重算占用：下炉 33.6%、电灯 14.7%、43% 回合到过 3 任务、**0** 个到 4。线下四种三任务步级都约 2–3%，最高的是微波炉+下炉+电灯（**无水壶**）；线上几乎只有微波炉+水壶再加一个。缺的是这种串联，不是物体。

OOO 原文（Sobol Mark et al., arXiv:2310.08558）自己做「更难探索」时，是把 **目标附近的转移从 \(D_{\mathrm{off}}\) 删掉**（antmaze-goal-missing、maze2d-missing-data）。那才是 H2 的设定。kitchen mixed / HC medium 不是。

### 8.2 影响函数打分的是已经在 support 上的 \(z\)

Hampel (1974) / Koh & Liang (2017) 的 \(I(z)\) 是：给**已经出现在经验分布里**的 \(z\) 加无穷小权重，\(\theta\) 怎么动。Hu et al. (2025, *Snapshot of Influence*, NeurIPS) 的 IIF 也是对**当前 rollout buffer** 做 TracIn，再把负影响滤掉。他们写得很清楚：在线 RL 里一条经验既更新 \(\theta\)，也塑造以后采什么；但他们仍然只在已经采到的记录上归因。

OOO 的因果约束不许凭空插入没交互到的转移。于是

\[
I_\pi(s,a)=w(s,a)\,(a-\mu(s))\cdot\nabla_a Q(s,\mu(s))
\]

只在 \(\pi_{\mathrm{exp}}\) **当前占用到的** \(s\) 上有采集含义。厨房电灯的线上 p10 仍停在休息位 0.64–0.68（线下 p10 是 0.01）：那些会把电灯推进 0.3 球的 \((s,a)\) 根本不在 batch 里，\(I_\pi\) 没有机会给它们打分。

把 IIF **翻成采集奖励**，不是同一个泛函的合法逆：过滤假定 support 已经盖住好/坏两种 \(z\)；采集必须先到达那些 \(z\)。一阶式给不了「走 30 步去开灯」的计划。Gupta 的 kitchen 正是为分层、目标条件、固定窗低层策略设计的。

### 8.3 局部一阶 + AWR 权重会强化当前模态

在当前 \(\mu\) 处对 \((a-\mu)\) 线性化。IQL 的 expectile / AWR 权重 \(w=\exp(\beta(Q-V))\) 对外推动作给低 \(Q\)、因而低 \(w\)。从休息位伸手去拧下炉的那串 \(a\) 对当前 \(\mu\) 是 OOD，\(I_\pi\approx 0\)。反过来，已经停在微波炉+水壶的状态上，小的、与 \(\nabla_a Q\) 同向的 \((a-\mu)\) 给出正的 \(I_\pi\)，于是继续采这两个物体。

厨房把这一点钉死在**已经在 support 里的微波炉完成态**上。第一次开微波炉时物体位姿中位相同（水壶 0.41、下炉 0.88）。开微波炉前 10 步，线下随后去水壶 / 去下炉的两种模态臂位几乎重合（间距 0.05）；完成那一帧才拉到 0.39。线上平均臂位更近水壶模态，但逐点最近邻只轻度偏斜（52–56% 对上水壶近邻，对线下先验 40%），30–35% 仍然对上下炉近邻。落到下炉近邻上之后，线上仍 76–79% 去水壶；头 10 步动作到近邻自己续步的中位是 0.43–0.56，到线下水壶模态均值只有 0.25–0.29（68–81% 更近水壶模态）。

这不是选错了高 \(J\) 续步。线下先下炉更常见（189 vs 154），但开微波炉后剩余 \(\sum n\) 是先水壶 **402**、先下炉 322；先水壶 71% 会到第 3 个（电灯 61、下炉 49），先下炉只有 46%。IQL 的 \(Q\) 应偏向水壶，\(I_\pi\) 跟着 \(\nabla_a Q\) 也指向同一边。线上选对了第二个物体。锁死 MK 之后，线下 100 步内 25% 接到电灯（p10 距离 0.009）、32% 接下炉；线上 1.1–2.4% 电灯、10–15% 下炉，电灯 p10 停在休息位 0.65–0.68，69–78% 不再接第三个。接到第三个的剩余 \(\sum n\) 约 900–940，停在 MK 只有 664–684。电灯完成态仍不在 batch 里，\(I_\pi\) 在已经高 \(Q\) 的 MK 上继续奖励停留。

这是影响函数的标准局部化（方法文第 6 节已经写了），不是实现 bug：两次 kitchen IOE 的 `ioe_bonus_mean` 约 0.094 / 0.100，全程有限、约 98% 为正。H1 可以过（冻结 \(Q\) 上一步 AWR 的排序），H2 仍可以输（全预算重训）。

Basu et al. (ICLR 2021) 说明深度网上一阶影响本身就脆；Koh & Liang (NeurIPS 2019) 说明**成组**加点会高估影响。我们一次加进去约 \(10^6\) 条几乎相同的两任务转移，局部 \(\tilde I\) 更不能代表从零重训 2e6 步的 \(\Delta J\)。

### 8.4 RND 也采不到稀有物体，机制不同、占用一样

Burda et al. (2018) 的 RND 奖的是随机嵌入里 \(s\) 的预测误差。厨房里没碰到的物体 qpos 标准差可以到 \(10^{-6}\)（也是当初 obs-norm 炸 NaN 的根因）。休息位的电灯 / 下炉在 \(D_{\mathrm{off}}\) 和 \(D_{\mathrm{on}}\) 里都是「已经见过」的常量维；微波炉和水壶一动，嵌入新奇性就被这两维占满。所以 RND 同样不会去拧灯。

OOO 原文在 kitchen 上把 RND 系数加到 **10**、在线步数 **4e6**（我们协议是系数 0.5、1e6，不能为了追他们的表改 \(\mathcal{A}_{\mathrm{ext}}\)）。他们把 kitchen 当成覆盖问题。我们的占用说明：物体不是没覆盖，是线上把线下已有的稀有物体冲淡了。

Active offline RL（AAAI 2025 等）采的是表征 ensemble 的不确定区域，同样只在已访问状态上估不确定度。DOE-finetune（Wagenmaker et al., NeurIPS 2023）从 \(D_{\mathrm{off}}\) **先设计一条**采集策略，去补稀疏化 MDP 的洞——这更接近 kitchen 真正缺的东西，而且不是逐步近视的 \(I_\pi\)。

### 8.5 natural 混合是试验设计问题，不是「再采一点总有好处」

\(\mathcal{A}_{\mathrm{ext}}\) 的 `data_schedule: natural` 是步级 \(\rho_{\mathrm{off}}=|D_{\mathrm{off}}|/(|D_{\mathrm{off}}|+|D_{\mathrm{on}})\)，终值 **0.135 / 0.865**，不是 yaml 里那个没用上的 0.5。厨房的 \(J\) 近似 \(\mathbb{E}[\sum_t n(s_t)]\)。

线上 MK 后占 \(D_{\mathrm{on}}\) 的 54–61% 步，线下只占 15%。natural 下 MK 态上 **96%** 的梯度来自线上自己的 n=2，\(P(n\ge 3\mid\mathrm{MK})\) 从线下 26.8% 被冲到 11–20%。要让 MK 上一半一半，线上只能占 batch 的 0.20–0.22。四条 run 的 `train/offline_ratio` 各 500 点全是 0.1354。用终值 \(f_{\mathrm{on}}=0.57\) 会把「份额过半」估在 4.2 万步；真实前缀里早期 \(f_{\mathrm{on}}\) 只有 0.05–0.22，份额过半要 **9–12 万**。但混合 \(P(n\ge 3\mid\mathrm{MK})\) 在 **0.26–1.7 万**步就掉到线下以下（早期线上 MK 的 p3≈0），25–50 万步槽底 8–13%，终值才回到 11–20%。在线 88–91% 的剥削更新、加上 2e6 冻结重训，都在冲淡后的 MK 上。不改日程。

这正好是 Hybrid RL / RLPD 写过的失败模式。Song et al. (ICLR 2023, *Hybrid RL*) 要求每次更新都留住**不可消失**的线下份额，否则会忘掉支撑好策略的 \(\nu\)；Ball et al. (ICML 2023, RLPD) 的默认是 50/50 symmetric sampling，100% 线上不是 RLPD。厨房 natural 终值线下只有 13.5%，MK 切片上只剩约 4%。连 50/50 在 MK 上仍有 78–80% 来自线上（第 136 轮）。不改 \(\mathcal{A}_{\mathrm{ext}}\)。

冲淡分两段，指标不能混用。无条件混合 \(\mathbb{E}[n]\) 的槽在 **10 万**步（1.08–1.14，线下 1.36），因为早期线上还是 n=0/1；锁 MK 之后线上停在 n=2，终值混合 \(\mathbb{E}[n]\) **超过**线下（1.42–1.48）。MK 条件 p3 的槽更晚（25–50 万，8–13%）。在线剥削头 `eval/score` 跟第一段走（0–10 万最低，之后涨），**不**跟 MK-p3 槽往下掉。从零重训再抬 +80–200（Nikishin et al. 的 primacy / OOO 原文要消的偏差），终值平台仍按 MK-p3 排序。H2 比的是这个平台，不是在线头。

探索者回报几乎就是 n=2 地板：四条 \(D_{\mathrm{on}}\) 的 \(\sum_t\min(n_t,2)\) 均值 606–633，盈余 \(\sum_t\max(n_t-2,0)\) 只有 26–53。配对 \(J\) 差等于这笔盈余，不是地板差。接到之后强度四条差不多（185–214 / 回合），差在启动率；按采集四段强度也不涨。

「MK 后 71% vs 19–36%」不能直接当失败幅度。线下只有 25% 回合锁 MK，71% 是这块小分母上的续步；绝对 MK 后到 3 只有 17.7%。线上 70% 回合都锁 MK，绝对 MK 后到 3 是 14–26%，第二对已经不低于线下。线下到 3 的 **58%** 根本不经 MK：签名只有 **MBL 87** 和 **KBL 68**。这不是 MK 的续步。MBL 里水壶全程停在休息位 0.406（**从未**进球），KBL 里微波炉全程 0.75；线下 0 条 MK→MBL。Gupta / Fu 的 mixed 本来就是「每条演示只做不同子集」，不是四任务前缀。\(I_\pi\) 在水壶已入球的 MK 上线性化，support 里没有「水壶不动、去拧炉和灯」的 \(z\)。线上 16–20%「出球」里一半是 0.30 边缘抖动（和线下 8% 一样），另一半约 7% 是真把水壶推到 0.47+ 并在球外停 300 步。这 300 步 \(\mathbb{E}[n]=1.24\)–\(1.30\)（66–77% 只剩微波炉），下炉/电灯距离 p10 仍是 0.83–0.85 / 0.66–0.69（休息位）。留下 MK 的人离下炉更近。撤销是掉到 n=1，不是切到 MBL。MBL 的门在开微波炉之后：**不拿水壶，再去下炉和灯**。线下 60% 的微波炉回合不拿水壶，其中 38% 做成 MBL。线上 78–84% 接着拿水壶；剩下 16–22% 不拿的也不是 MBL（下炉 18–26% vs 线下 82%）。距离轨迹更硬：线下不拿的 99% 水壶停在 0.406，72 步去下炉；线上不拿的 46–63% 把水壶推到 0.35 进不去球，真正「水壶不动 + 下炉」只剩 13–21%。按全部回合：线下这条下炉路占 **30%**，线上只剩 **2–4%**；多出来的 8–12% 是浅推水壶——第 50 步 0% 进入成功拿水壶的 0.30 包络（成功的 76–81% 已经进球）。不是成功轨迹末尾 abort，是从未走进那条路。选项偶尔被走对（间隔仍是 72–80 步，手臂位移也一样），只是几乎不选。这正是完成一个子任务之后的决策点（Fu 的拼接题 / Relay 的高层动作）。\(I_\pi\) 跟着开微波炉后更高的剩余 \(J\) 指向水壶，把这条门关掉。\(I_{\mathrm{rest}}\) 在这扇门上同样是 0：决策态下炉仍在休息位 0.88。KBL 的门更早：必须**从不开微波炉**。线下 38% 回合微波炉停在 0.75，其中 76% 第一步拿水壶、38% 做成 KBL（绝对 11%）。线上 89–92% 第一步就开微波炉，从不打开的也有 48–59% 空转，KBL 只剩 0–0.22%。两扇门都在「下一个物体仍在休息位」时被更高 \(J\) 的常见前缀关掉。起始态也一样：线下先开微波炉的占用积分 **374**，先拿水壶 344，先下炉 168（盈余 0）。贪心选项价值排开微波炉第一，线上就 89–92% 走它。按前 256 步对齐，线上先开炉 **340–343** 和线下 344 一样，多出来的分是回合更长停在 n=2。KBL / MBL / MK3 做成之后占用几乎打平（383 / 375 / 407）；贪心排的是带失败的平均，不是做成了也更差。先开炉的 374 本身是 24% MBL + 30% MK3 + 12% MK2 + 34% 更弱的混合物。塌缩不是预训练锁死的：头 100 个线上回合先开炉仍是 43–57%（线下 59%），只是 37–54% 空转；到第四段才 92–96%。Nikishin 的 primacy 在这里是「早期还杂、后来把最高平均 \(J\) 前缀写死」。MBL 门相反：头 100 个开过炉的回合里，水壶不动去下炉已经只有 0–7%（线下 49%），多的是浅推 29–47%。开微波炉那一帧两条模态动作只差 0.125，浅推的臂位/动作已经贴着拿水壶，不是平均成中间值。单峰 AWR \(\mu\) 在完成态上没有下炉自己的动作可表示。SPiRL 在同一厨房用 skill prior 比较 50 步选项；\(I_\pi\) 没有这一层。natural 下 MBL 只剩 batch 的 0.5%。

| 数据 | 下炉 | 电灯 |
|------|------|------|
| \(D_{\mathrm{off}}\) | 33.6% | 14.7% |
| \(D_{\mathrm{on}}\) 四条 | 7–10% | 2–5% |
| 若按 50/50 混 | 20–22% | 8–10% |
| 实际 natural（0.135/0.865） | ~11–14% | ~4–6% |

多采线上数据会把拼接所需的稀有任务冲淡。\(I_\pi\) 没有混合权重那一项。若把占用 \(\rho=(1-\alpha)\rho_{\mathrm{off}}+\alpha\rho_{\mathrm{on}}\) 对添加 \(z\) 做 Gâteaux 导数，应有

\[
\delta J[z]\;\propto\; I_{\mathrm{local}}(z;\theta(\rho))-\lambda\,\rho(z),
\]

第二项是「这种 \(z\) 在混合里已经太多则少采」。`ioe_rnd` 用 RND 当递减覆盖代理，厨房上这个代理是错的（见 8.4）。

### 8.6 H2 应改写；下一方法要满足的条件

**改写后的 H2**：只在「\(D_{\mathrm{off}}\) 被明确挖掉高价值区域」的任务上期待 IOE \(\ge\) RND（OOO 原文的 goal-missing maze、截断 Adroit）。kitchen mixed 与 HC medium 上打平，不再当作反驳「影响是正当目标」，只说明**当前闭式 \(I_\pi\) 当采集奖励**推不动 support。

不改 \(\mathcal{A}_{\mathrm{ext}}\) 的下一代理，至少要同时满足：

1. **在 support 外仍有信号**：分数必须能从 \(D_{\mathrm{off}}\) 的目标占用反推「现在缺哪一类 \(z\)」，而不能只依赖当前 batch 上的 \(\nabla_a Q(s,\mu)\)。
2. **带混合权重**：同类 \(z\) 在 \(\rho_{\mathrm{on}}\) 里已经多于 \(\rho_{\mathrm{off}}\) 时，分数应变负或变小。
3. **承认一阶只局部有效**：H1 继续管一步 AWR；全预算 \(J\) 要用占用或从零重训来验，不能再用 \(\tilde I\) 均值当成功标准。

一个仍闭式、可先做 CPU 假说的方向：令 \(g(s)\in\{0,1\}^4\) 为四个厨房目标是否在球内，\(\hat u_{\mathrm{off}},\hat u_{\mathrm{on}}\) 为经验频率，\(\delta_i=\max(0,\hat u_{\mathrm{off},i}-\hat u_{\mathrm{on},i})\)，

\[
I_{\mathrm{mix}}(s,a)=I_\pi(s,a)\cdot \sum_{i=1}^{4}\delta_i\,g_i(s).
\]

这不是新奇性启发式，而是把 \(\delta J[z]\) 的第二项换成可观测的目标占用差。CPU 已在四份公平 \(D_{\mathrm{on}}\) 上算过：只微波炉+水壶的步线下 11.2%、线上 42–50%，混合项为 0；下炉 / 电灯权重 0.24–0.27 / 0.10–0.13。

**\(g_i\) 本身不够。** 锁 MK 之后，线下 61 条接到电灯的回合里有 627 步距离在减且尚未进球：这些步上 \(I_{\mathrm{mix}}\) 的 \(g\)-权重 **全是 0**。进球之后才是 0.11。接近段创造稀有占用，指示函数要等占用已经出现才给分——线上进不了球，因子永远打不着。下一代理还要第 4 条：

4. **给朝亏空目标前进的步打分**，而不是只给已经在球内的步打分。
5. **能启动约 80 步的选项**，不能只在 \(\mu\) 附近打分。锁 MK 时电灯仍在休息位，成功轨迹也要再过 80 步才离开。

一个仍闭式的改写：

\[
I_{\mathrm{pot}}(s,a)=I_\pi(s,a)\cdot \sum_{i=1}^{4}\delta_i\,\mathrm{relu}\bigl(d_i(s)-d_i(s')\bigr).
\]

同一 627 步上 \(I_{\mathrm{pot}}\) 的势权重 **100%** 为正。休息位上 \(\varepsilon=10^{-4}\) 的一步下降线上有 1.6–3.2% 假阳性。更好的势垒不看一步、看离休息位多远：

\[
I_{\mathrm{rest}}(s,a)=I_\pi(s,a)\cdot \sum_{i}\delta_i\,\max\bigl(0,\,d_{\mathrm{rest},i}-d_i(s)\bigr).
\]

锁 MK 之后电灯 \(d_{\mathrm{rest}}=0.69\)：线下接到电灯的回合 \(\mathbb{E}[I_{\mathrm{rest}}\text{ 势}]=0.238\)，没接到的回合 **精确 0**；线上没接到的回合只有 0.009–0.014。`kitchen.kitchen_irest_weight` 已单测，还没接到 \(\pi_{\mathrm{exp}}\)。

\(I_{\mathrm{rest}}\) 和 \(I_{\mathrm{pot}}\) 都**不能启动**接近。第一次锁 MK 时电灯距离中位和 p10 都是 0.6918（线下成功回合也一样），\(I_{\mathrm{rest}}=0\)；头 10 步 \(\Delta d<0\) 也是 0%。真正离开休息位的中位步是 80。开微波炉后走 MBL 的那扇门一样：决策态下炉仍在 0.88，\(I_{\mathrm{rest}}=0\)；线下成功回合也要再过 72 步才拧炉。决策态上四个闭式因子都是 0。这 80 步里线下两种臂位只差 0.14–0.22，线上最近邻落在「去电灯」模态的比例就是先验 40%。不是准备态走廊没采到，是到了也不走。kitchen 的第三条是约 80 步的选项，不是 \(\mu\) 附近的微扰。Gupta 的分层 / 目标条件厨房正是为这种时间尺度设计的；一阶 \(I_\pi\) 乘上任何只依赖当前 \(d_i\) 的势，仍给不出「现在开始去拧灯」。

采集顺序上线上**没有**越来越锁 MK：锁 MK 后到第 3 个从第一段 10–16% 升到最后一段 26–53%，多半是下炉。电灯仍少（多数种子最后一段 4–10%）。\(I_\pi\) / RND 会慢慢多采一点下炉第三条。这和 \(D_{\mathrm{off}}\) 的块结构对得上：mixed-v2 是 26 段拼接技能，微波炉+水壶+下炉是一段 49，微波炉+水壶+电灯是三段共 61；锁 MK 后剩余 \(\sum n\) 仍是下炉第三条更高（380 vs 337）。线上追的是更高 \(J\) 的第三条，不是没看见电灯块。50/50 混合仍把前半段更差的 \(D_{\mathrm{on}}\) 和整份 \(D_{\mathrm{off}}\) 搅在一起。

### 8.7 这轮不加的实验

- 厨房第三对 seed：预期仍是两任务塌缩，改变不了 8.2–8.5。
- 再铺半人马：H2 已在三个窗上失败。
- 独立 H3 重训：in-loop `eval_retrain` 已经是同一 \(\mathcal{A}_{\mathrm{ext}}\) 换 \(D_{\mathrm{on}}\)。
- 只改 \(I_\pi\) 的 clamp / RMS、不动 support 或混合项：解决不了「休息位上没有可打分的 \(z\)」。
