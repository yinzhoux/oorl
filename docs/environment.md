# Benchmark environments

This page describes the two offline-RL suites we use: **OGBench** and **Minari** (D4RL reproductions).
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

### Task names

`TrainConfig.task_name` when `suite='ogbench'`. Must include `singletask` (needs `rewards` / `masks`). GCRL names without `singletask` will fail. `visual-*` and `powderworld-*` are not used here.

Format: `{env}-{dataset}-singletask[-taskN]-v0`. Omit `-taskN` for the default goal (`task1`–`task5` all exist).

Default names (copy into `task_name`):

**PointMaze** (`navigate`, `stitch`)

- `pointmaze-medium-navigate-singletask-v0`
- `pointmaze-large-navigate-singletask-v0`
- `pointmaze-giant-navigate-singletask-v0`
- `pointmaze-teleport-navigate-singletask-v0`
- `pointmaze-medium-stitch-singletask-v0`
- `pointmaze-large-stitch-singletask-v0`
- `pointmaze-giant-stitch-singletask-v0`
- `pointmaze-teleport-stitch-singletask-v0`

**AntMaze** (`navigate`, `stitch`, `explore`)

- `antmaze-medium-navigate-singletask-v0`
- `antmaze-large-navigate-singletask-v0`
- `antmaze-giant-navigate-singletask-v0`
- `antmaze-teleport-navigate-singletask-v0`
- `antmaze-medium-stitch-singletask-v0`
- `antmaze-large-stitch-singletask-v0`
- `antmaze-giant-stitch-singletask-v0`
- `antmaze-teleport-stitch-singletask-v0`
- `antmaze-medium-explore-singletask-v0`
- `antmaze-large-explore-singletask-v0`
- `antmaze-giant-explore-singletask-v0`
- `antmaze-teleport-explore-singletask-v0`

**HumanoidMaze** (`navigate`, `stitch`)

- `humanoidmaze-medium-navigate-singletask-v0`
- `humanoidmaze-large-navigate-singletask-v0`
- `humanoidmaze-giant-navigate-singletask-v0`
- `humanoidmaze-teleport-navigate-singletask-v0`
- `humanoidmaze-medium-stitch-singletask-v0`
- `humanoidmaze-large-stitch-singletask-v0`
- `humanoidmaze-giant-stitch-singletask-v0`
- `humanoidmaze-teleport-stitch-singletask-v0`

**AntSoccer** (`navigate`, `stitch`)

- `antsoccer-arena-navigate-singletask-v0`
- `antsoccer-medium-navigate-singletask-v0`
- `antsoccer-arena-stitch-singletask-v0`
- `antsoccer-medium-stitch-singletask-v0`

**Cube** (`play`, `noisy`; `cube-octuple` has a singletask env but no official dataset)

- `cube-single-play-singletask-v0`
- `cube-double-play-singletask-v0`
- `cube-triple-play-singletask-v0`
- `cube-quadruple-play-singletask-v0`
- `cube-single-noisy-singletask-v0`
- `cube-double-noisy-singletask-v0`
- `cube-triple-noisy-singletask-v0`
- `cube-quadruple-noisy-singletask-v0`

**Scene** (`play`, `noisy`)

- `scene-play-singletask-v0`
- `scene-noisy-singletask-v0`

**Puzzle** (`play`, `noisy`)

- `puzzle-3x3-play-singletask-v0`
- `puzzle-4x4-play-singletask-v0`
- `puzzle-4x5-play-singletask-v0`
- `puzzle-4x6-play-singletask-v0`
- `puzzle-3x3-noisy-singletask-v0`
- `puzzle-4x4-noisy-singletask-v0`
- `puzzle-4x5-noisy-singletask-v0`
- `puzzle-4x6-noisy-singletask-v0`

Example with a non-default goal: `scene-play-singletask-task1-v0`.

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

## Minari (D4RL reproductions)

**D4RL paper:** Fu, Kumar, Nachum, Tucker, Levine. *D4RL: Datasets for Deep Data-Driven Reinforcement Learning*. 2020. [arXiv:2004.07219](https://arxiv.org/abs/2004.07219)

**Minari:** [minari.farama.org](https://minari.farama.org/) · [github.com/Farama-Foundation/Minari](https://github.com/Farama-Foundation/Minari) · [dataset generation](https://github.com/Farama-Foundation/minari-dataset-generation-scripts)

Gymnasium-native datasets. Mazes / Adroit / Kitchen need `gymnasium-robotics`. These are **reproductions**, not byte-identical to original D4RL (new MuJoCo, new policies, no `medium-replay` / `medium-expert` on locomotion). Do not mix Minari scores with old D4RL tables.

Load: `suite='minari'`, `task_name` = Minari id. Cache: `~/.minari` (`MINARI_DATASETS_PATH`). Install: `uv pip install minari gymnasium-robotics`.

### Task names

`TrainConfig.task_name` when `suite='minari'`. Must be a Minari dataset id (not old D4RL ids like `halfcheetah-medium-v2`).

**Gymnasium MuJoCo**

- `mujoco/halfcheetah/medium-v0`
- `mujoco/halfcheetah/expert-v0`
- `mujoco/halfcheetah/simple-v0`
- `mujoco/hopper/medium-v0`
- `mujoco/hopper/expert-v0`
- `mujoco/hopper/simple-v0`
- `mujoco/walker2d/medium-v0`
- `mujoco/walker2d/expert-v0`
- `mujoco/walker2d/simple-v0`
- `mujoco/ant/medium-v0`
- `mujoco/ant/expert-v0`
- `mujoco/ant/simple-v0`

**PointMaze**

- `D4RL/pointmaze/umaze-v2`
- `D4RL/pointmaze/medium-v2`
- `D4RL/pointmaze/large-v2`
- `D4RL/pointmaze/open-v2`
- `D4RL/pointmaze/umaze-dense-v2`
- `D4RL/pointmaze/medium-dense-v2`
- `D4RL/pointmaze/large-dense-v2`
- `D4RL/pointmaze/open-dense-v2`

**AntMaze**

- `D4RL/antmaze/umaze-v1`
- `D4RL/antmaze/umaze-diverse-v1`
- `D4RL/antmaze/medium-play-v1`
- `D4RL/antmaze/medium-diverse-v1`
- `D4RL/antmaze/large-play-v1`
- `D4RL/antmaze/large-diverse-v1`

**Adroit**

- `D4RL/pen/human-v2`
- `D4RL/pen/cloned-v2`
- `D4RL/pen/expert-v2`
- `D4RL/door/human-v2`
- `D4RL/door/cloned-v2`
- `D4RL/door/expert-v2`
- `D4RL/hammer/human-v2`
- `D4RL/hammer/cloned-v2`
- `D4RL/hammer/expert-v2`
- `D4RL/relocate/human-v2`
- `D4RL/relocate/cloned-v2`
- `D4RL/relocate/expert-v2`

**Kitchen**

- `D4RL/kitchen/complete-v2`
- `D4RL/kitchen/partial-v2`
- `D4RL/kitchen/mixed-v2`

Other remote Minari ids (e.g. `mujoco/swimmer/*`, `D4RL/minigrid/*`) also load if `minari.load_dataset` accepts them. This repo does not use MiniGrid.

### Environment characteristics

- **Gymnasium MuJoCo:** HalfCheetah / Hopper / Walker2d / Ant (`*-v5`). Dense locomotion. Eval is raw return; Gymnasium envs have no D4RL `get_normalized_score`.
- **PointMaze:** force-actuated ball to a target. Sparse `+1` or dense (`*-dense-*`). GoalEnv dict obs; this repo flattens to the `observation` vector.
- **AntMaze:** Ant in umaze / medium / large. Sparse `+1` at goal. Offline entry subtracts 1 (`r-1` → `0 / -1`).
- **Adroit:** Shadow hand (pen, door, hammer, relocate). Dense DAPG-style rewards.
- **FrankaKitchen:** 4 subtasks. Stepwise `+1` per completed subtask.

### Dataset characteristics

One Minari dataset per id. Episodes are stored with `observations` of length `T+1` and `actions/rewards/terminations/truncations` of length `T`. Offline entry flattens to Q-learning arrays and sets `masks = 1 - terminations`.

| Token | Typical contents |
|---|---|
| `medium` / `expert` / `simple` | MuJoCo: SB3 TQC/SAC quality levels (~1M). No replay mix. |
| `play` / `diverse` | AntMaze: scripted vs random goals (not eval-expert) |
| `human` / `cloned` / `expert` | Adroit: 25 demos / BC+demos / expert |
| `complete` / `partial` / `mixed` | Kitchen: whether the 4 eval subtasks appear in sequence |

<details>
<summary><b>Per-environment notes (Minari)</b></summary>

#### Gymnasium MuJoCo (`mujoco/{halfcheetah,hopper,walker2d,ant}/*`)

- **Dense reward:** yes.
- Ids: `mujoco/{env}/{medium,expert,simple}-v0`.
- Horizon 1000. Metric: episode return.
- Fields after flatten: `observations, actions, next_observations, rewards, masks, terminals`.

#### PointMaze (`D4RL/pointmaze/*`)

- Point mass, fixed eval goal. Dataset is random-goal navigation.
- **Dense reward:** `D4RL/pointmaze/{umaze,medium,large,open}-dense-v2`. Sparse: same without `-dense`.
- GoalEnv: flatten uses `observation` only.

#### AntMaze (`D4RL/antmaze/*`)

- Ids: `D4RL/antmaze/{umaze,umaze-diverse,medium-play,medium-diverse,large-play,large-diverse}-v1`.
- **Dense reward:** no. Sparse `+1`; we train on `rewards - 1`.
- GoalEnv flatten same as PointMaze.

#### Adroit (`D4RL/{pen,door,hammer,relocate}/*`)

- Ids: `D4RL/{env}/{human,cloned,expert}-v2`.
- **Dense reward:** yes. Hard under `human` / `cloned`.

#### FrankaKitchen (`D4RL/kitchen/*`)

- Ids: `D4RL/kitchen/{complete,partial,mixed}-v2`.
- Eval subtasks: microwave, kettle, light switch, slide cabinet.
- **Dense reward:** no. Stepwise sparse `+1`.

</details>

---

## Quick comparison

| | OGBench singletask | Minari MuJoCo | Minari AntMaze / PointMaze |
|---|---|---|---|
| Goal | sparse navigation / manip | dense locomotion | sparse maze |
| Dense reward | never | yes | PointMaze `*-dense-*` only |
| Data vs eval goal | unlabeled / not task-expert | on-policy quality mix | play/diverse, not eval-expert |
| Bootstrap field | `masks` (not `terminals`) | `1 - terminations` | `1 - terminations` (AntMaze `r-1`) |
| Load | `ogbench.make_env_and_datasets` | `minari.load_dataset` | same |
