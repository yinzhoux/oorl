# OORL

A modular reinforcement learning codebase for RL(offline/online/offline2online/structured-representation-based).

## Installation

```bash
uv sync
uv pip install -r requirements.txt
```

## Training

Run all commands from the project root. **Not all algorithm supports all scripts**.

| Training mode | Entry point |
|---|---|
| Offline | `scripts.offline` |
| Online | `scripts.online` |
| Offline-to-Online | `scripts.offline2online` |
| Offline-to-Online-to-Offline | `scripts.offline2online2offline` |
| Forward-Backward (Single-task) | `scripts.fb_singletask` |
| Forward-Backward (Multi-task) | `scripts.fb_multitask` |

## Configuration

Configurations are defined using nested dataclasses.
Each configuration contains `world`, `train`, `algo`, and `wandb`.

Configuration priority: CLI > YAML > defaults.

### Train with default configuration

```bash
uv run python -m scripts.offline --algo iql
```

### Override parameters

```bash
uv run python -m scripts.offline --algo iql \
    --world.train-device cuda \
    --train.batch-size 512 \
    --algo.actor-lr 0.0003
```

### Export configuration

```bash
uv run python -m scripts.offline --algo iql \
    --dump-config configs/iql.yaml
```

### Load configuration

```bash
uv run python -m scripts.offline --config configs/iql.yaml
```

### Available parameters

```bash
uv run python -m scripts.offline --algo iql --help
```

## Supported Algorithms

- Online RL: DDPG, TD3, SAC
- Offline RL: AWAC, BCQ, CQL, IQL, TD3-BC, RECAP
- Offline-to-Online-to-Offline: OOO-IQL
- Forward-Backward: OneStep FB, IFB

## Adding an Algorithm

1. Create an algorithm module under `algos/`.
2. Define its `AlgoConfig` dataclass and `Agent` class.
3. Register the module in `algos/__init__.py`.