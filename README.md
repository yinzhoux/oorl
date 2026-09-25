# OORL (Offline 2 Online RL Lib)

- Online: `python main_online.py`
- Offline: `python main_offline.py` (`suite`: `ogbench` or `minari`)
- Config: `python main_offline.py --algo iql --task mujoco/halfcheetah/medium-v0` (loads `configs/offline/<algo>/<task>.yaml`; `/` in task → `_`)
- CLI overlay: `python main_offline.py --algo cql --task D4RL/kitchen/complete-v2 --train.total-updates 1000 --world.train-device cuda`
- Dump yaml: `python main_offline.py --algo iql --dump-config configs/offline/iql/mujoco_halfcheetah_medium-v0.yaml`
- Minari extra: `uv pip install -e ".[minari]"`
- Environments: [docs/environment.md](docs/environment.md)
- Benchmark table: [docs/benchmark.md](docs/benchmark.md)



## Baseline



### Offline

1. `half-cheetah`[wandb panel](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/workspace/panel/8xqu8nns9?nw=nwuserzhoujx23)


| Task                           | BCQ         | CQL(H)        | CQL(ρ)        | AWAC        | IQL         | TD3      | SAC     | RECAP           |
| ------------------------------ | ----------- | ------------- | ------------- | ----------- | ----------- | -------- | ------- | --------------- |
| `mujoco/halfcheetah/medium-v0` | 15208/10282 | 6395/2480(难调) | 2184/1952(难调) | 13647/10218 | 15501/13929 | 650/-403 | 942/318 | 15515.5/15196.5 |


---

1. `Kitchen`[wandb panel](https://wandb.ai/zhou-jx23-tsinghua-university/oorl/workspace/panel/8xqu8nns9?nw=nwuserzhoujx23)


| Task                       | BCQ     | CQL(H)  | CQL(ρ) | AWAC        | IQL         | TD3 | SAC | RECAP      |
| -------------------------- | ------- | ------- | ------ | ----------- | ----------- | --- | --- | ---------- |
| `D4RL/kitchen/complete-v2` | 127/0   | 315/0   | 231/0  | 226.7/135.1 | 309.9/181.2 | -   | -   |            |
| `D4RL/kitchen/partial-v2`  |         |         |        |             |             |     |     |            |
| `D4RL/kitchen/mixed-v2`    | 260.6/0 | 228.8/0 | -      | 710.3/0     | 984.3/677.5 | -   | -   | 1062.2/827 |




### Offline to Online

```bash
python main_offline2online.py --algo iql --task mujoco/halfcheetah/medium-v0
python main_offline2online.py --algo awac --task D4RL/kitchen/mixed-v2
python main_offline2online2offline.py --algo iql-ooo --task mujoco/halfcheetah/medium-v0
```

YAML under `configs/o2o/{iql,awac}/` and `configs/ooo/iql-ooo/`. OOO defaults to `data_schedule: natural`.

OOO exploration bonus (explore head only): `--algo.explore-bonus {rnd,ioe,ioe_rnd,ioe_hold}`. IOE is first-order influence of a transition on exploit \(J\); `ioe_hold` adds a kitchen kettle-hold term (online weighted by consecutive close). See [docs/research/ioe_method.md](docs/research/ioe_method.md) and [docs/research/experiment_protocol.md](docs/research/experiment_protocol.md).

```bash
# dump D_on during OOO, then retrain a fresh exploit on that buffer (H3)
python main_offline2online2offline.py --algo iql-ooo --task mujoco/halfcheetah/medium-v0 \
  --algo.explore-bonus ioe --train.save-online-buffer runs/hc_ioe_seed0.npz
python main_ooo_retrain.py --algo iql-ooo --task mujoco/halfcheetah/medium-v0 \
  --train.online-buffer-path runs/hc_ioe_seed0.npz
```

