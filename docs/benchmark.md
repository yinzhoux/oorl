# Benchmark

Fill `eval/score`. OGBench = success rate. Minari = episode return (sum of env rewards). Horizon is the official env `max_episode_steps`.

Kitchen numbers in this table are that **raw return** (often tens–hundreds, up to \(4\times\) horizon), not D4RL's 0–4 subtask count or 0–100 normalized score. Minari `FrankaKitchen-v1` must be recovered with `remove_task_when_completed=False`: each step rewards how many of the recorded 4 goals are currently met. mixed-v2 horizon is 450 (max 1800); complete-v2 is 280 (max 1120). If those kwargs are dropped, live return is a sparse 0–4 and looks like “always 0”.

Task names and rewards: [environment.md](environment.md).

Official catalogs:

- OGBench: [github.com/seohongpark/ogbench](https://github.com/seohongpark/ogbench) · [project page](https://seohong.me/projects/ogbench/)
- Minari: [minari.farama.org](https://minari.farama.org/) · [MuJoCo](https://minari.farama.org/datasets/mujoco/) · [D4RL](https://minari.farama.org/datasets/D4RL/)

## OGBench

### PointMaze


| Task                                        | BCQ | CQL(H) | CQL(ρ) | AWAC | IQL | RECAP | TD3 | SAC |
| ------------------------------------------- | --- | ------ | ------ | ---- | --- | ----- | --- | --- |
| `pointmaze-medium-navigate-singletask-v0`   |     |        |        |      |     |     |     |     |
| `pointmaze-large-navigate-singletask-v0`    |     |        |        |      |     |     |     |     |
| `pointmaze-giant-navigate-singletask-v0`    |     |        |        |      |     |     |     |     |
| `pointmaze-teleport-navigate-singletask-v0` |     |        |        |      |     |     |     |     |




### AntMaze


| Task                                      | BCQ | CQL(H) | CQL(ρ) | AWAC | IQL | RECAP | TD3 | SAC |
| ----------------------------------------- | --- | ------ | ------ | ---- | --- | ----- | --- | --- |
| `antmaze-medium-navigate-singletask-v0`   |     |        |        |      |     |     |     |     |
| `antmaze-large-navigate-singletask-v0`    |     |        |        |      |     |     |     |     |
| `antmaze-giant-navigate-singletask-v0`    |     |        |        |      |     |     |     |     |
| `antmaze-teleport-navigate-singletask-v0` |     |        |        |      |     |     |     |     |




### HumanoidMaze


| Task                                           | BCQ | CQL(H) | CQL(ρ) | AWAC | IQL | RECAP | TD3 | SAC |
| ---------------------------------------------- | --- | ------ | ------ | ---- | --- | ----- | --- | --- |
| `humanoidmaze-medium-navigate-singletask-v0`   |     |        |        |      |     |     |     |     |
| `humanoidmaze-large-navigate-singletask-v0`    |     |        |        |      |     |     |     |     |
| `humanoidmaze-giant-navigate-singletask-v0`    |     |        |        |      |     |     |     |     |
| `humanoidmaze-teleport-navigate-singletask-v0` |     |        |        |      |     |     |     |     |




### AntSoccer


| Task                                      | BCQ | CQL(H) | CQL(ρ) | AWAC | IQL | RECAP | TD3 | SAC |
| ----------------------------------------- | --- | ------ | ------ | ---- | --- | ----- | --- | --- |
| `antsoccer-arena-navigate-singletask-v0`  |     |        |        |      |     |     |     |     |
| `antsoccer-medium-navigate-singletask-v0` |     |        |        |      |     |     |     |     |




### Cube


| Task                                | BCQ | CQL(H) | CQL(ρ) | AWAC | IQL | RECAP | TD3 | SAC |
| ----------------------------------- | --- | ------ | ------ | ---- | --- | ----- | --- | --- |
| `cube-single-play-singletask-v0`    |     |        |        |      |     |     |     |     |
| `cube-double-play-singletask-v0`    |     |        |        |      |     |     |     |     |
| `cube-triple-play-singletask-v0`    |     |        |        |      |     |     |     |     |
| `cube-quadruple-play-singletask-v0` |     |        |        |      |     |     |     |     |




### Scene


| Task                       | BCQ | CQL(H) | CQL(ρ) | AWAC | IQL | RECAP | TD3 | SAC |
| -------------------------- | --- | ------ | ------ | ---- | --- | ----- | --- | --- |
| `scene-play-singletask-v0` |     |        |        |      |     |     |     |     |




### Puzzle


| Task                            | BCQ | CQL(H) | CQL(ρ) | AWAC | IQL | RECAP | TD3 | SAC |
| ------------------------------- | --- | ------ | ------ | ---- | --- | ----- | --- | --- |
| `puzzle-3x3-play-singletask-v0` |     |        |        |      |     |     |     |     |
| `puzzle-4x4-play-singletask-v0` |     |        |        |      |     |     |     |     |
| `puzzle-4x5-play-singletask-v0` |     |        |        |      |     |     |     |     |
| `puzzle-4x6-play-singletask-v0` |     |        |        |      |     |     |     |     |




## Minari



### Gymnasium MuJoCo


| Task                           | BCQ         | CQL(H)         | CQL(ρ)         | AWAC        | IQL         | RECAP           | TD3      | SAC     |
| ------------------------------ | ----------- | -------------- | -------------- | ----------- | ----------- | --------------- | -------- | ------- |
| `mujoco/halfcheetah/medium-v0` | 15208/10282 | 6395/2480(难调)  | 2184/1952(难调)  | 13647/10218 | 15501/13929 | 15515.5/15196.5 | 650/-403 | 942/318 |
| `mujoco/halfcheetah/expert-v0` |             |                |                |             |     |     |          |         |
| `mujoco/halfcheetah/simple-v0` |             |                |                |             |     |     |          |         |
| `mujoco/hopper/medium-v0`      |             |                |                |             |     |     |          |         |
| `mujoco/hopper/expert-v0`      |             |                |                |             |     |     |          |         |
| `mujoco/hopper/simple-v0`      |             |                |                |             |     |     |          |         |
| `mujoco/walker2d/medium-v0`    |             |                |                |             |     |     |          |         |
| `mujoco/walker2d/expert-v0`    |             |                |                |             |     |     |          |         |
| `mujoco/walker2d/simple-v0`    |             |                |                |             |     |     |          |         |
| `mujoco/ant/medium-v0`         |             |                |                |             |     |     |          |         |
| `mujoco/ant/expert-v0`         |             |                |                |             |     |     |          |         |
| `mujoco/ant/simple-v0`         |             |                |                |             |     |     |          |         |




### PointMaze


| Task                       | BCQ | CQL(H) | CQL(ρ) | AWAC | IQL | RECAP | TD3 | SAC |
| -------------------------- | --- | ------ | ------ | ---- | --- | ----- | --- | --- |
| `D4RL/pointmaze/umaze-v2`  |     |        |        |      |     |     |     |     |
| `D4RL/pointmaze/medium-v2` |     |        |        |      |     |     |     |     |
| `D4RL/pointmaze/large-v2`  |     |        |        |      |     |     |     |     |




### AntMaze


| Task                             | BCQ | CQL(H) | CQL(ρ) | AWAC | IQL | RECAP | TD3 | SAC |
| -------------------------------- | --- | ------ | ------ | ---- | --- | ----- | --- | --- |
| `D4RL/antmaze/umaze-v1`          |     |        |        |      |     |     |     |     |
| `D4RL/antmaze/umaze-diverse-v1`  |     |        |        |      |     |     |     |     |
| `D4RL/antmaze/medium-play-v1`    |     |        |        |      |     |     |     |     |
| `D4RL/antmaze/medium-diverse-v1` |     |        |        |      |     |     |     |     |
| `D4RL/antmaze/large-play-v1`     |     |        |        |      |     |     |     |     |
| `D4RL/antmaze/large-diverse-v1`  |     |        |        |      |     |     |     |     |




### Adroit


| Task                      | BCQ | CQL(H) | CQL(ρ) | AWAC | IQL | RECAP | TD3 | SAC |
| ------------------------- | --- | ------ | ------ | ---- | --- | ----- | --- | --- |
| `D4RL/pen/human-v2`       |     |        |        |      |     |     |     |     |
| `D4RL/pen/cloned-v2`      |     |        |        |      |     |     |     |     |
| `D4RL/pen/expert-v2`      |     |        |        |      |     |     |     |     |
| `D4RL/door/human-v2`      |     |        |        |      |     |     |     |     |
| `D4RL/door/cloned-v2`     |     |        |        |      |     |     |     |     |
| `D4RL/door/expert-v2`     |     |        |        |      |     |     |     |     |
| `D4RL/hammer/human-v2`    |     |        |        |      |     |     |     |     |
| `D4RL/hammer/cloned-v2`   |     |        |        |      |     |     |     |     |
| `D4RL/hammer/expert-v2`   |     |        |        |      |     |     |     |     |
| `D4RL/relocate/human-v2`  |     |        |        |      |     |     |     |     |
| `D4RL/relocate/cloned-v2` |     |        |        |      |     |     |     |     |
| `D4RL/relocate/expert-v2` |     |        |        |      |     |     |     |     |




### Kitchen


| Task                       | BCQ     | CQL(H)  | CQL(ρ) | AWAC        | IQL         | RECAP      | TD3 | SAC |
| -------------------------- | ------- | ------- | ------ | ----------- | ----------- | ---------- | --- | --- |
| `D4RL/kitchen/complete-v2` | 127/0   | 315/0   | 231/0  | 226.7/135.1 | 309.9/181.2 |            | -   | -   |
| `D4RL/kitchen/partial-v2`  |         |         |        |             |             |            |     |     |
| `D4RL/kitchen/mixed-v2`    | 260.6/0 | 228.8/0 | -      | 710.3/0     | 984.3/677.5 | 1062.2/827 | -   | -   |


