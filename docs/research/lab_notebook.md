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
