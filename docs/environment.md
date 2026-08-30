# Benchmark environments

This page describes the two offline-RL suites we use: **OGBench** and **D4RL**.
Score tables live in [benchmark.md](benchmark.md). Online Gymnasium MuJoCo (e.g. `Ant-v5`) is separate and is not covered here.

---

## OGBench

**Paper:** Park, Frans, Eysenbach, Levine. *OGBench: Benchmarking Offline Goal-Conditioned RL*. ICLR 2025. [arXiv:2410.20092](https://arxiv.org/abs/2410.20092) · [OpenReview](https://openreview.net/forum?id=M992mjgKzI)

**Release:** [github.com/seohongpark/ogbench](https://github.com/seohongpark/ogbench) · [project page](https://seohong.me/projects/ogbench/) · PyPI `ogbench` · datasets from `https://rail.eecs.berkeley.edu/datasets/ogbench/`

Designed for **offline goal-conditioned RL**, with extra **singletask** variants for standard (reward-maximizing) offline RL. 8 env families, 85 datasets, 410 singletask tasks.

### Environment characteristics

- **Locomotion mazes:** Point / Ant / Humanoid in `medium|large|giant|teleport` layouts. Goal is an xy cell. Humanoid is high-DoF (obs dim 69) with long horizons (2k–4k). Teleport adds stochastic warps.
- **AntSoccer:** Ant plus a ball; goal is ball xy, not agent xy.
- **Manipulation (ManipSpace):** UR5e + gripper. Cube (1–8 blocks), Scene (cube + 2 buttons + drawer + window, lock coupling), Puzzle (button grid).
- **Powderworld:** discrete brush on a particle grid. GCRL only (no singletask).
- **Visual:** `visual-*` prefix, 64×64 pixels. State-based MLP agents in this repo do not support them.
- **No official dense-reward envs.** Singletask rewards are sparse (maze/soccer: `0 / -1`) or stepwise-sparse (manip: `#successes - #subgoals`).

Singletask name: `{env}-{dataset}-singletask[-taskN]-v0`. Omit `taskN` for the default task.

| Family | Default task |
|---|---|
| `pointmaze-*`, `antmaze-*`, `humanoidmaze-*` | task1 |
| `antsoccer-*` | task4 |
| `cube-*`, `scene-*` | task2 |
| `puzzle-{3x3,4x4}` | task4 |
| `puzzle-{4x5,4x6}` | task2 |

Load with `ogbench.make_env_and_datasets` (not `gymnasium.make`). Local cache: `./.ogbench`.

### Dataset characteristics

Data is **not** collected by a policy that solves the eval goal. Trajectories do not stop when the singletask goal is reached.

| Token | Where | What it tests |
|---|---|---|
| `navigate` | mazes, soccer | noisy expert wandering the maze (standard) |
| `stitch` | mazes, soccer | short segments; needs stitching |
| `explore` | antmaze | random exploration, low quality / high coverage |
| `play` | manip | scripted play covering many object interactions |
| `noisy` | manip | noisier / more suboptimal play |

**GCRL** (`compact_dataset=False`): `observations`, `actions`, `next_observations`, `terminals`. Reward is 1 at the commanded goal else 0 (online); the npz itself has no `rewards`.

**Singletask** adds relabelled `rewards` and `masks`:

- `masks`: 0 iff the **task is complete** (do not bootstrap); 1 otherwise. Use this for Q-learning, not `terminals`.
- `terminals`: trajectory end only (timeout / split), independent of success.
- Agents in this repo bootstrap with `(1 - terminated)`. Offline entry maps `terminated = 1 - masks`.

Optional `add_info=True`: `qpos`, `qvel`, `button_states`. Visual obs are `uint8`; Powderworld actions are `int32`.

<details>
<summary><b>Per-environment notes (OGBench)</b></summary>

#### PointMaze

- Force-actuated 2D point. Obs: xy + velocity. Horizon 1000.
- Layouts: medium / large / giant / teleport.
- **Dense reward:** no. Singletask: `0` in goal radius (`tol=1.0`), else `-1`.
- Datasets: `navigate`, `stitch`.
- Fields: GCRL `{observations, actions, next_observations, terminals}`; singletask + `{rewards, masks}`.

#### AntMaze

- Gym/DMC Ant in the same maze family. Goal tol `0.5`. Horizon 1000.
- Harder control than PointMaze; still sparse navigation.
- **Dense reward:** no. Same `0 / -1` singletask reward.
- Datasets: `navigate`, `stitch`, `explore`.
- Fields: same as PointMaze. Relabel uses `qpos[:, :2]` vs goal xy.

#### HumanoidMaze

- DMC Humanoid (obs 69-d). Horizon 2000 (medium/large/teleport) or 4000 (giant).
- Same maze layouts; long horizon + fall-over makes it much harder than AntMaze. Common to use `gamma=0.995`.
- **Dense reward:** no. `0 / -1`.
- Datasets: `navigate`, `stitch`.
- Fields: same. Default eval: task1, e.g. medium `(1,1) → (6,6)`.

#### AntSoccer

- Ant must move a **ball** to a target xy. Arena (open) or medium maze.
- Goal is ball position, not Ant. Horizon 1000. Default singletask: **task4**.
- **Dense reward:** no. `0 / -1` on ball–goal distance.
- Datasets: `navigate`, `stitch`.
- Fields: same; relabel uses ball xy in `qpos`.

#### Cube

- Place `N` cubes on mocap targets (`single/double/triple/quadruple/octuple`). Horizon 200–1500.
- Success per cube: xyz error `≤ 0.04`. Default singletask: **task2**.
- **Dense reward:** no. `reward = (#cubes in place) - N` (stepwise sparse). Full success only when all cubes match.
- Datasets: `play`, `noisy`. `cube-octuple` has a singletask env but no default official dataset.
- Fields: singletask `{observations, actions, next_observations, terminals, rewards, masks}`.

#### Scene

- 1 cube, 2 buttons, drawer, window. Buttons lock/unlock drawer and window (order matters). Horizon 750.
- Default **task2** (`unlock_and_lock`): close an open drawer and window, then restore button/lock state.
- **Dense reward:** no. `reward = sum(subgoal successes) - #subgoals` (cube, 2 buttons, drawer, window).
- Datasets: `play`, `noisy`.
- Fields: same as Cube; relabel also uses `button_states`.

#### Puzzle

- Button grid `3x3 / 4x4 / 4x5 / 4x6`. Pressing flips a button and neighbors (Lights-Out style). Horizon 500–1000.
- Default: task4 (`3x3`,`4x4`) or task2 (`4x5`,`4x6`).
- **Dense reward:** no. `reward = (#correct buttons) - #buttons`.
- Datasets: `play`, `noisy`.
- Fields: same; relabel from `button_states`.

#### Powderworld

- Discrete actions on a falling-sand grid. GCRL / drawing only.
- **No singletask.** No official dense reward.
- Datasets: `play` (`easy/medium/hard`). Actions `int32`. Obs are grid/pixels.
- Fields: GCRL `{observations, actions, next_observations, terminals}` (no `rewards` / `masks`).

#### Visual (`visual-*`)

- Same tasks with 64×64 pixel obs. Same reward / dataset tokens as the state-based twin.
- **Dense reward:** no. Not used by the current MLP agents.

</details>

---

## D4RL

**Paper:** Fu, Kumar, Nachum, Tucker, Levine. *D4RL: Datasets for Deep Data-Driven Reinforcement Learning*. 2020. [arXiv:2004.07219](https://arxiv.org/abs/2004.07219)

**Release:** [github.com/Farama-Foundation/D4RL](https://github.com/Farama-Foundation/D4RL) · [website](https://sites.google.com/view/d4rl/home) · [task list](https://github.com/Farama-Foundation/D4RL/wiki/Tasks)

Classic offline RL benchmark (Gym API). Farama now points new work to [Minari](https://farama.org/Announcing-Minari); D4RL remains the usual comparison set. Prefer **v2** Gym-MuJoCo and **v1** Adroit over v0.

### Environment characteristics

- **Gym-MuJoCo:** HalfCheetah, Hopper, Walker2d, Ant. Dense locomotion (forward speed, alive bonus, control cost). Normalized score via `env.get_normalized_score`.
- **Maze2D:** 2D point to a fixed target. Sparse (`+1` in radius) or **dense** (`-exp(dist)`), via `*-dense-*` ids.
- **AntMaze:** Ant in umaze / medium / large. Sparse goal (`+1` at goal). Common to train on `r-1` (same `0/-1` as OGBench singletask). No official dense AntMaze in original D4RL.
- **Adroit:** 24-DoF dexterous hand (pen, door, hammer, relocate). Shaped / relatively dense DAPG rewards.
- **FrankaKitchen:** 4 subtasks (microwave, kettle, light, cabinet). Stepwise `+1` per completed subtask, not distance-dense.
- Also: MiniGrid, Flow, CARLA (less used here).

### Dataset characteristics

One fixed dataset per env id. Quality is encoded in the name:

| Suffix | Typical contents |
|---|---|
| `random` | random policy (~1M) |
| `medium` | SAC ~1/3 expert (~1M) |
| `expert` | fully trained SAC (~1M) |
| `medium-replay` | replay up to medium |
| `medium-expert` | 50/50 mix (~2M) |
| `play` / `diverse` | AntMaze: scripted / random goals (not a task expert) |
| `human` / `cloned` / `expert` | Adroit: 25 demos / BC+demos / DAPG expert |
| `complete` / `partial` / `mixed` | Kitchen: whether the 4 eval subtasks appear in sequence |

`env.get_dataset()`:

| Field | Meaning |
|---|---|
| `observations`, `actions`, `rewards` | transitions |
| `terminals` | true termination (fall, success, …), **not** timeout |
| `timeouts` | hit max episode length |
| `infos/*` | optional `qpos`, `qvel`, action log-probs (v2) |

`d4rl.qlearning_dataset(env)` adds `next_observations`. For Q-learning, bootstrap with `mask = 1 - terminals` (ignore timeouts as terminals), matching common IQL/CQL code.

AntMaze datasets do **not** mark episode cuts cleanly; people often split when `‖s_{t+1} - s'_t‖` is large.

<details>
<summary><b>Per-environment notes (D4RL)</b></summary>

#### Gym-MuJoCo (`halfcheetah-*`, `hopper-*`, `walker2d-*`, `ant-*`)

- **Dense reward:** yes (velocity / alive / ctrl cost).
- Ids: `{env}-{random,medium,expert,medium-replay,medium-expert}-v2` (use v2).
- Horizon 1000. Metric: normalized score.
- Fields: `observations, actions, rewards, terminals, timeouts` (+ `next_observations` via `qlearning_dataset`). v2 extras: `infos/qpos`, `infos/qvel`, `infos/action_log_probs`.

#### Maze2D (`maze2d-{open,umaze,medium,large}-v1`)

- Point mass, fixed goal. Dataset is one long random-goal navigation trajectory (almost no `terminals`; `timeouts` mark reached random goals).
- **Dense reward:** only `maze2d-*-dense-v1` (`-exp(distance)`). Non-dense: `+1` within 0.5 of the target, else 0.
- Fields: standard D4RL keys. No `masks`; derive bootstrap from `timeouts` / `terminals`.

#### AntMaze (`antmaze-{umaze,medium,large}-{play,diverse}-v2`)

- Same mazes as Maze2D, Ant embodiment. `umaze` also has a fixed start–goal dataset (`antmaze-umaze-v2`).
- `play`: hand-picked start/goal. `diverse`: random goals. Need stitching / long-horizon credit.
- **Dense reward:** no. Env/dataset reward is sparse `+1` at goal. Practice: `rewards - 1` → `0 / -1`.
- Fields: standard keys. Episode boundaries are unreliable; detect jumps in `obs` vs `next_obs`.

#### Adroit (`pen|door|hammer|relocate-{human,cloned,expert}-v1`)

- 24-DoF Shadow hand. Pen (orientation), door, hammer (nail), relocate (ball).
- **Dense reward:** yes (shaped DAPG). Still hard under `human` / `cloned` (narrow support).
- Fields: standard + v1 `infos/qpos`, `infos/qvel`, task state; expert has `infos/action_log_probs`.

#### FrankaKitchen (`kitchen-{complete,partial,mixed}-v0`)

- Eval: microwave + kettle + light + slide cabinet (4 subtasks).
- `complete`: demos of all 4 in order. `partial`: 4 appear in sequence among other tasks. `mixed`: never all 4 in sequence (needs stitching).
- **Dense reward:** no. `+1` per newly completed subtask (stepwise sparse).
- Fields: standard D4RL keys.

#### MiniGrid / Flow / CARLA

- MiniGrid-FourRooms: discrete, sparse navigation.
- Flow: traffic; dense-ish flow objective.
- CARLA: pixel driving (`carla-lane-v0`, `carla-town-v0`); `carla-town-full-v0` is chunked.
- **Dense reward:** MiniGrid no; Flow/CARLA shaped. Rarely used in this repo.

</details>

---

## Quick comparison

| | OGBench singletask | D4RL Gym-MuJoCo | D4RL AntMaze / Maze2D |
|---|---|---|---|
| Goal | sparse navigation / manip | dense locomotion | sparse maze |
| Dense reward | never | yes | Maze2D `*-dense-*` only |
| Data vs eval goal | unlabeled / not task-expert | on-policy quality mix | play/diverse, not eval-expert |
| Bootstrap field | `masks` (not `terminals`) | `1 - terminals` | `1 - terminals` (AntMaze often `r-1`) |
| Load | `ogbench.make_env_and_datasets` | `d4rl` / `env.get_dataset` | same |
