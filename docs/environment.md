# Benchmark environments introduction

Offline suites: **OGBench** and **Minari**. Score tables: [benchmark.md](benchmark.md).

---

## OGBench

- Paper: [arXiv:2410.20092](https://arxiv.org/abs/2410.20092)
- Docs / ids: [github.com/seohongpark/ogbench](https://github.com/seohongpark/ogbench) · [project page](https://seohong.me/projects/ogbench/)

We use **singletask** only (`suite='ogbench'`). Format `{env}-{dataset}-singletask[-taskN]-v0`; omit `-taskN` for the default goal. Load via `ogbench.make_env_and_datasets`, cache `./.ogbench`. Horizon is the registered env `max_episode_steps` (not overridden). After load, data is canonicalized to gymnasium `terminated` / `truncated` (bootstrap is `1 - terminated`). Eval metric: **success rate**. Data is not collected by a task expert.

### Characteristics

- Sparse / stepwise-sparse rewards only. No official dense reward.
- Mazes: goal is an xy cell. Teleport adds stochastic warps. Humanoid is high-DoF, long horizon.
- Manipulation: UR5e + gripper (cubes / scene / puzzle).
- Dataset tokens we use: `navigate` (mazes, soccer), `play` (manip).

Default `-taskN` if omitted: mazes `task1`, soccer `task4`, cube/scene `task2`, `puzzle-{3x3,4x4}` `task4`, `puzzle-{4x5,4x6}` `task2`.

### Name list

**PointMaze**

- `pointmaze-medium-navigate-singletask-v0`
- `pointmaze-large-navigate-singletask-v0`
- `pointmaze-giant-navigate-singletask-v0`
- `pointmaze-teleport-navigate-singletask-v0`

**AntMaze**

- `antmaze-medium-navigate-singletask-v0`
- `antmaze-large-navigate-singletask-v0`
- `antmaze-giant-navigate-singletask-v0`
- `antmaze-teleport-navigate-singletask-v0`

**HumanoidMaze**

- `humanoidmaze-medium-navigate-singletask-v0`
- `humanoidmaze-large-navigate-singletask-v0`
- `humanoidmaze-giant-navigate-singletask-v0`
- `humanoidmaze-teleport-navigate-singletask-v0`

**AntSoccer**

- `antsoccer-arena-navigate-singletask-v0`
- `antsoccer-medium-navigate-singletask-v0`

**Cube**

- `cube-single-play-singletask-v0`
- `cube-double-play-singletask-v0`
- `cube-triple-play-singletask-v0`
- `cube-quadruple-play-singletask-v0`

**Scene**

- `scene-play-singletask-v0`

**Puzzle**

- `puzzle-3x3-play-singletask-v0`
- `puzzle-4x4-play-singletask-v0`
- `puzzle-4x5-play-singletask-v0`
- `puzzle-4x6-play-singletask-v0`

### Task details

<details>
<summary>PointMaze — task / reward</summary>

**Task:** Force-actuated 2D point in a maze (`medium` / `large` / `giant` / `teleport`). Reach a fixed goal cell. Horizon 1000. Obs: xy + velocity.

**Reward:** Sparse. `0` inside goal radius (`tol=1.0`), else `-1`.

</details>

<details>
<summary>AntMaze — task / reward</summary>

**Task:** Same maze family as PointMaze, Ant embodiment. Harder control. Horizon 1000. Goal tol `0.5`.

**Reward:** Sparse. `0` at goal, else `-1`.

</details>

<details>
<summary>HumanoidMaze — task / reward</summary>

**Task:** DMC Humanoid (obs 69-d) in the same maze layouts. Horizon 2000 (`medium` / `large` / `teleport`) or 4000 (`giant`). Easy to fall; often `gamma=0.995`.

**Reward:** Sparse. `0` at goal, else `-1`.

</details>

<details>
<summary>AntSoccer — task / reward</summary>

**Task:** Ant must move a **ball** to a target xy (not the Ant). `arena` (open) or `medium` maze. Horizon 1000. Default goal is task4.

**Reward:** Sparse. `0` when ball is in goal radius, else `-1`.

</details>

<details>
<summary>Cube — task / reward</summary>

**Task:** Place `N` cubes on mocap targets (`single` / `double` / `triple` / `quadruple`). Horizon 200–1000. A cube counts if xyz error `≤ 0.04`. Full success only when all cubes match.

**Reward:** Stepwise sparse. `(#cubes in place) - N`. Range `[-N, 0]`.

</details>

<details>
<summary>Scene — task / reward</summary>

**Task:** UR5e scene with 1 cube, 2 buttons, drawer, window. Buttons lock/unlock drawer and window (order matters). Horizon 750. Default task2 (`unlock_and_lock`): close an open drawer and window, then restore button/lock state.

**Reward:** Stepwise sparse. `sum(subgoal successes) - #subgoals` (cube, 2 buttons, drawer, window).

</details>

<details>
<summary>Puzzle — task / reward</summary>

**Task:** Lights-Out button grid (`3x3` / `4x4` / `4x5` / `4x6`). Pressing flips a button and its neighbors. Horizon 500–1000.

**Reward:** Stepwise sparse. `(#correct buttons) - #buttons`.

</details>

---

## Minari

- Catalog: [minari.farama.org](https://minari.farama.org/) · [MuJoCo](https://minari.farama.org/datasets/mujoco/) · [D4RL group](https://minari.farama.org/datasets/D4RL/)
- D4RL paper: [arXiv:2004.07219](https://arxiv.org/abs/2004.07219)

Stored as gymnasium `terminated` / `truncated` (bootstrap is `1 - terminated`). GoalEnv dict obs are flattened to `observation`. Horizon is the recovered env's official `max_episode_steps`. Eval metric: **episode return**. AntMaze `rewards - 1` is applied once in `train_reward()` at load (and again on online `append`).

### Characteristics

- **MuJoCo:** dense locomotion on Gymnasium `*-v5`. Eval is raw return. Qualities: `medium` / `expert` / `simple` .
- **PointMaze / AntMaze:** sparse maze. AntMaze data is play/diverse, not eval-expert. Training uses `rewards - 1`; eval still uses the original env return.
- **Adroit:** dense DAPG-style hand tasks. Narrow support on `human` / `cloned`.
- **Kitchen:** Minari eval is episode return. Each step gives \(+n\) for \(n\) recovered goals currently in the 0.3 ball (`remove_task_when_completed=False`). Horizon is the recovered TimeLimit (280 complete, 450 mixed/partial). D4RL papers instead count 0–4 completions (normalized \(\times 25\)). Live env must be recovered with those kwargs plus the persistent-reward wrap in `kitchen.py`; otherwise online return is identically 0. See the Kitchen task details below.

### Name list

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

### Task details

<details>
<summary>Gymnasium MuJoCo — task / reward</summary>

**Task:** HalfCheetah / Hopper / Walker2d / Ant, horizon 1000. Run forward without falling.

**Reward:** Dense (forward velocity, alive bonus, control cost). Metric: episode return.

</details>

<details>
<summary>PointMaze — task / reward</summary>

**Task:** Force-actuated ball to a **fixed** eval target (`umaze` / `medium` / `large`). Dataset is random-goal navigation. GoalEnv; we flatten to `observation`.

**Reward:** Sparse `+1` in goal radius, else `0`.

</details>

<details>
<summary>AntMaze — task / reward</summary>

**Task:** Ant in umaze / medium / large. `play`: scripted start/goal. `diverse`: random goals. Need stitching. GoalEnv flatten same as PointMaze.

**Reward:** Sparse `+1` at goal, else `0`. **Eval uses this original return.** Training relabels to `rewards - 1` (`0 / -1`), same trick as IQL/CQL on D4RL AntMaze: almost all dataset reward is 0, Q collapses; `-1` per step makes the target look like remaining cost-to-goal. Does not change the eval env.

</details>

<details>
<summary>Adroit — task / reward</summary>

**Task:** 24-DoF Shadow hand. Pen (orientation), door, hammer (nail), relocate (ball). `human` = 25 demos, `cloned` = BC mix, `expert` = DAPG expert.

**Reward:** Dense shaped DAPG reward.

</details>

<details>
<summary>Kitchen — task / reward</summary>

**Task:** Franka. Recovered Minari `env_spec` (what this repo uses):

- `complete-v2` / `partial-v2`: microwave + kettle + light switch + slide cabinet, horizon 280 / 450
- `mixed-v2`: microwave + kettle + **bottom burner** + light switch, horizon **450** (not the D4RL-paper eval set, which swaps in slide cabinet)

`world.py` now **forces** those kwargs on `recover_environment()`. Gymnasium-Robotics `FrankaKitchen-v1` defaults are the opposite (`remove_task_when_completed=True`, horizon 280, all 7 objects). If the stored EnvSpec is dropped — gymnasium 1.x `EnvSpec.from_json`, or a `gym.make("FrankaKitchen-v1")` fallback — the live env becomes one-shot sparse and online/eval return sticks at 0 while the dataset rewards stay in the hundreds.

**Reward (Minari / this repo):** Persistent. Each step: how many of the recovered 4 goals are currently inside the 0.3-norm ball. `KitchenPersistentReward` recomputes this from `achieved_goal` / qpos so we do not depend on `KitchenEnv.tasks_to_complete` (Farama #166). Typical “good” scores are in the **hundreds**; max is \(4\times\) horizon (1120 at 280, 1800 at 450). **Not** D4RL one-shot \(+1\) per newly completed subtask (paper 0–4 / 0–100).

A second, separate failure mode: shared-venv `mujoco 3.11` vs the ~3.2.x stack the datasets were generated with can push object qpos outside the 0.3 ball even when the demo actions are replayed. Diagnose with `scripts/diagnose_kitchen_reward.py` before treating kitchen as an IOE/RND task.

</details>
