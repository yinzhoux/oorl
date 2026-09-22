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

用户有两台 8 卡 SSH（5090 / 3090）。本 Agent 已生成专用 ed25519（fingerprint `SHA256:ODOD8BRfVyqO4F/JXg0bopEq/3ZI+XMCUVxRWnrwYOM`）。等用户把公钥写入两台 `authorized_keys` 并回传 host/user/repo。单卡作业脚本：`scripts/launch_ooo_job.sh`。先 3090 冒烟，再并行 seed。
