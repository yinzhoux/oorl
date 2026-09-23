# 实验室算力（目前只用 5090）

Cloud Agent 在 Cursor 托管机上，没有 GPU。训练只在 `5090`（`xubotian@113.96.35.213:2223`，机器名 lightyear）上跑。

**硬规则**

- 每个训练进程只绑 **一张** 卡：`CUDA_VISIBLE_DEVICES=<k>`，`k` 必须是单个整数。
- `scripts/launch_ooo_job.sh` 未绑卡、绑多张、或写成 `0,1` 会直接退出。
- 只挑当时空闲的卡（显存低、利用率低）。别人占用的卡不碰。
- 激活环境 / `import torch` 之前必须已经绑好这一张卡。这台共用机不设 `CUDA_VISIBLE_DEVICES` 会初始化全部 8 张 5090，容易把 SSH 拖死。
- 不做数据并行，不一次拉满 8 卡。
- `scripts/launch_ooo_job.sh` 会把 inductor / OpenMP 线程压到 2–4，避免 compile worker 把共用 CPU 打满。
- 监控用 `python scripts/ooo_lab_status.py`，不要 `tail` 整份带 `\r` 的 tqdm 日志。

---

## 你需要做的（一次）

1. 把下面这把公钥写进**两台**机器上训练用户的 `~/.ssh/authorized_keys`（不要用 root 日常训）。
2. 在对话里回我：每台的 `host`、`port`、`user`、仓库路径、Python / conda、数据是否已经在、wandb 是否已 login。若要跳板机，写清跳板。
3. **不要**把密码或私钥贴到对话里。

公钥（fingerprint `SHA256:ODOD8BRfVyqO4F/JXg0bopEq/3ZI+XMCUVxRWnrwYOM`）：

```
ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIKW+FdTrCowwcbASi+VhOt7wGpmdJO0D4F4nkygFKVI9 oorl-cloud-agent-31cb
```

两台都执行：

```bash
mkdir -p ~/.ssh && chmod 700 ~/.ssh
echo 'ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIKW+FdTrCowwcbASi+VhOt7wGpmdJO0D4F4nkygFKVI9 oorl-cloud-agent-31cb' >> ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys
```

仓库与数据（每台一份即可）：

```bash
# 建议路径，你也可以用现成的
git clone https://github.com/yinzhoux/oorl.git && cd oorl
git fetch origin cursor/ooo-ioe-explore-31cb && git checkout cursor/ooo-ioe-explore-31cb
# 按你平时的方式装依赖；5090 若官方 torch 不认 sm_120，用该卡可用的 CUDA wheel
uv pip install -e ".[minari]"   # 或你现有的 conda
wandb login
# 先下载要用的 Minari 数据集，避免 8 个进程同时抢
```

从你本机「机器」表里已经读到的（别名，不是公网地址）：

| 别名 | 远程仓库 | env | 推断用户 |
|------|----------|-----|----------|
| `5090` | `~/zhoujianxun/repos/oorl` | `~/zhoujianxun/env_setup.sh` | `zhoujianxun` |
| `rbt149` | `/home/cv/zjx/oorl` | `~/zjx/env_setup.sh` | `zjx` |

Cloud Agent 不在你的 Mac 上，解析不了 `Host 5090` / `Host rbt149`。在**你的笔记本**上跑完把输出贴回来即可（不含私钥）：

```bash
for h in 5090 rbt149; do echo "==== $h ===="; ssh -G "$h" | egrep '^(user|hostname|port|proxyjump|proxycommand) '; done
```

---

## 我连上之后怎么跑

冒烟（3090 的 GPU0，约几分钟）：协议 A。

主表（先 3090）：每个 GPU 一个作业。例如 6 卡同时：

| GPU | 方法 | 任务 | seed |
|-----|------|------|------|
| 0–2 | RND | halfcheetah medium | 0,1,2 |
| 3–5 | IOE | halfcheetah medium | 0,1,2 |

5090 确认能跑后再铺 kitchen mixed，同样 3 seed × RND/IOE。

代码用 rsync 同步到 `~/zhoujianxun/repos/oorl-ioe`（不含 `.venv` / `.git`）。在 5090 上：

```bash
rsync -az --exclude '.venv/' --exclude '.git/' --exclude 'wandb/' \
  /workspace/ 5090:~/zhoujianxun/repos/oorl-ioe/
```

起训（必须先绑一张卡）：

```bash
export CUDA_VISIBLE_DEVICES=0
source ~/zhoujianxun/env_set.sh oorl
cd ~/zhoujianxun/repos/oorl-ioe
tmux new -d -s oorl-ioe-gpu0 './scripts/launch_ooo_job.sh --bonus ioe --seed 0'
```

日志在 `runs/logs/`，`D_on` 在 `runs/buffers/`，共享 offline 头在 `runs/ckpts/`。主指标仍是 `eval_retrain/score`。

```bash
# 先做一份可复用的 offline IQL（只要一张空闲卡）
tmux new -d -s oorl-ioe-pretrain \
  'export CUDA_VISIBLE_DEVICES=1; source ~/zhoujianxun/env_set.sh oorl; cd ~/zhoujianxun/repos/oorl-ioe; exec ./scripts/launch_ooo_job.sh --pretrain-only --seed 0'

# ckpt 齐了再上对照（跳过 1e6 offline）
tmux new -d -s oorl-ioe-gpu1 \
  'export CUDA_VISIBLE_DEVICES=1; source ~/zhoujianxun/env_set.sh oorl; cd ~/zhoujianxun/repos/oorl-ioe; exec ./scripts/launch_ooo_job.sh --bonus rnd --seed 0 --load-offline-ckpt runs/ckpts/mujoco_halfcheetah_medium-v0_offline_s0.pt'

# H3：同一 A_ext，只换已保存的 D_on
tmux new -d -s oorl-ioe-h3-gpu0 \
  'export CUDA_VISIBLE_DEVICES=0; source ~/zhoujianxun/env_set.sh oorl; cd ~/zhoujianxun/repos/oorl-ioe; exec ./scripts/launch_ooo_retrain.sh --buffer runs/buffers/mujoco_halfcheetah_medium-v0_ioe_seed1.npz --retrain-updates 2000000'
```

kitchen mixed 的 yaml 已齐（`D4RL_kitchen_mixed-v2.yaml` / `_ioe.yaml` / `_rnd.yaml`）。**不要**往共用 `oorl` venv 里装 `gymnasium-robotics` 或降级 `mujoco`（共用环境是 mujoco 3.11，kitchen 数据按 ~3.2.x 生成）。隔离栈：

```bash
cd ~/zhoujianxun/repos/oorl-ioe
./scripts/setup_kitchen_ext.sh          # .ext/kitchen-venv，无 torch，不碰共用 venv
.ext/kitchen-venv/bin/python scripts/diagnose_kitchen_reward.py --episodes 5
```

`diagnose` 的 live replay 回报必须和数据集存储回报同一量级（百级，不是恒 0）才能把 kitchen 当 IOE/RND 任务。online return 一直为 0 的代码侧原因：`recover_environment()` 丢掉 Minari kwargs 后，`FrankaKitchen-v1` 退回稀疏 one-shot。`world.py` 现在会强制 `remove_task_when_completed=False` 并用 `kitchen.py` 按目标重算持续奖励。
