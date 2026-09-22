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

## 7. 已知缺口

- \(f=Q(s,\mu(s))\) 在 \(Q\) 严重外推时偏；IQL 本身悲观不足。
- 闭式式忽略 `clamp` 边界与高阶（\(Q\) 更新改变未来 \(w\)）。
- 负影响转移对校正 \(Q\) 仍可能有用；主方法默认不专门采集它们。
- 尚未在 D4RL 全预算上验证 H2–H4（见实验协议）。
- H3 需要采集时 `--train.save-online-buffer`；没有 npz 就无法交换数据。
