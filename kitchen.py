"""Minari FrankaKitchen reward and recover-environment helpers.

Gymnasium-Robotics ``FrankaKitchen-v1`` defaults to a one-shot sparse bonus
(``remove_task_when_completed=True``): reward is the number of tasks that
*newly* enter the 0.3-norm ball on that step, then those tasks are dropped.
A policy that never finishes a subtask therefore scores **0 every episode**.

Minari D4RL kitchen datasets were collected with

    remove_task_when_completed=False
    terminate_on_tasks_completed=False

so each step rewards how many listed goals are *currently* met (0–4). Episode
returns land in the hundreds, matching the numbers in ``docs/benchmark.md``.

``dataset.recover_environment()`` is supposed to replay the stored EnvSpec,
but gymnasium 1.x ``EnvSpec.from_json`` plus a missing
``gymnasium-robotics`` pin often drops those kwargs. The live env then silently
falls back to the sparse defaults, while offline training still uses the
stored persistent rewards. Online / eval return sticks at 0.

This module:

1. Restores the documented Minari kwargs (including the per-dataset task list).
2. Recomputes the persistent reward from goals / qpos so we do not depend on
   ``KitchenEnv.tasks_to_complete`` (Farama-Foundation/Gymnasium-Robotics#166).
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np

BONUS_THRESH = 0.3

# Full-qpos indices from gymnasium_robotics.envs.franka_kitchen.kitchen_env
OBS_ELEMENT_INDICES: dict[str, np.ndarray] = {
    "bottom burner": np.array([11, 12]),
    "top burner": np.array([15, 16]),
    "light switch": np.array([17, 18]),
    "slide cabinet": np.array([19]),
    "hinge cabinet": np.array([20, 21]),
    "microwave": np.array([22]),
    "kettle": np.array([23, 24, 25, 26, 27, 28, 29]),
}

OBS_ELEMENT_GOALS: dict[str, np.ndarray] = {
    "bottom burner": np.array([-0.88, -0.01]),
    "top burner": np.array([-0.92, -0.01]),
    "light switch": np.array([-0.69, -0.05]),
    "slide cabinet": np.array([0.37]),
    "hinge cabinet": np.array([0.0, 1.45]),
    "microwave": np.array([-0.75]),
    "kettle": np.array([-0.23, 0.75, 1.62, 0.99, 0.0, 0.0, -0.06]),
}

# D4RL paper / Minari kitchen index (complete + partial).
KITCHEN_D4RL_EVAL_TASKS: tuple[str, ...] = (
    "microwave",
    "kettle",
    "light switch",
    "slide cabinet",
)

# Recorded Minari env_spec.kwargs["tasks_to_complete"]. mixed-v2 is not the
# paper eval set: it substitutes bottom burner for slide cabinet.
KITCHEN_TASKS: dict[str, tuple[str, ...]] = {
    "D4RL/kitchen/mixed-v2": (
        "microwave",
        "kettle",
        "bottom burner",
        "light switch",
    ),
    "D4RL/kitchen/complete-v2": KITCHEN_D4RL_EVAL_TASKS,
    "D4RL/kitchen/partial-v2": KITCHEN_D4RL_EVAL_TASKS,
}

# Recovered env TimeLimit. mixed/partial store 450; complete stores 280.
# FrankaKitchen-v1 default is 280 — another silent drop if EnvSpec is lost.
KITCHEN_HORIZON: dict[str, int] = {
    "D4RL/kitchen/mixed-v2": 450,
    "D4RL/kitchen/partial-v2": 450,
    "D4RL/kitchen/complete-v2": 280,
}

# Flattened 59-d observation: 9 robot qpos + 9 robot qvel + object qpos/qvel.
# object qpos starts at index 18, which is full-qpos index 9, so
# full_qpos[k] (k >= 9) sits at flat_obs[k + 9].
_FLAT_QPOS_OFFSET = 9


def kitchen_tasks(task_name: str) -> tuple[str, ...]:
    if task_name in KITCHEN_TASKS:
        return KITCHEN_TASKS[task_name]
    if "kitchen" in task_name.lower():
        return KITCHEN_D4RL_EVAL_TASKS
    raise ValueError(f"not a kitchen task: {task_name}")


def is_kitchen_task(task_name: str) -> bool:
    return "kitchen" in task_name.lower()


def kitchen_recover_kwargs(task_name: str) -> dict[str, Any]:
    """kwargs for ``dataset.recover_environment`` / ``gym.make``.

    Empty for non-kitchen tasks so callers can splat unconditionally.
    """
    if not is_kitchen_task(task_name):
        return {}
    tasks = kitchen_tasks(task_name)
    out: dict[str, Any] = {
        "remove_task_when_completed": False,
        "terminate_on_tasks_completed": False,
        "tasks_to_complete": list(tasks),
    }
    horizon = KITCHEN_HORIZON.get(task_name)
    if horizon is not None:
        out["max_episode_steps"] = horizon
    return out


def kitchen_goal_from_flat(obs, task: str) -> np.ndarray:
    idx = OBS_ELEMENT_INDICES[task]
    arr = np.asarray(obs, dtype=np.float64)
    return arr[..., idx + _FLAT_QPOS_OFFSET]


# Unused-object rest distances on mixed-v2 (CPU occupancy of D_off / D_on).
KITCHEN_REST_DIST: dict[str, float] = {
    "bottom burner": 0.88,
    "light switch": 0.69,
}

# D_off mixed-v2 take-kettle rest-hold arm qpos (MW+25..+80, arrived, closed,
# kettle still outside the 0.3 ball). n=1101, empirical p90=0.30. Radius 0.40
# is the stable gate from the CPU occupancy study: burner occupancy stays 0,
# online take keeps 89-98%. Not a live μ — using online take would be circular.
KITCHEN_HOLD_QPOS = np.array(
    [
        -0.75486892,
        -1.76367211,
        2.12480497,
        -2.13285661,
        0.29006609,
        0.96581298,
        1.86186790,
        0.02663626,
        0.02747122,
    ],
    dtype=np.float64,
)
KITCHEN_HOLD_RADIUS = 0.40
KITCHEN_HOLD_CLOSE = -0.10
KITCHEN_HOLD_STREAK_CAP = 8


def kitchen_goal_distance(obs, task: str) -> np.ndarray:
    """L2 from the named object qpos to its kitchen goal. ``obs`` is flat 59-d."""
    delta = kitchen_goal_from_flat(obs, task) - OBS_ELEMENT_GOALS[task]
    return np.linalg.norm(np.asarray(delta, dtype=np.float64), axis=-1)


def kitchen_rest_gap(obs, task: str) -> np.ndarray:
    """How much closer than the unused rest pose. Zero at rest; large in-ball."""
    if task not in KITCHEN_REST_DIST:
        raise KeyError(f"no rest distance for {task}")
    return np.maximum(0.0, KITCHEN_REST_DIST[task] - kitchen_goal_distance(obs, task))


def kitchen_imix_weight(
    obs,
    deficits: Mapping[str, float],
    *,
    thresh: float = BONUS_THRESH,
) -> np.ndarray:
    """``sum_i deficit_i * 1[object i in the thresh ball]``. Zero on approach."""
    w = np.zeros(np.asarray(obs).shape[:-1], dtype=np.float64)
    for name, delta in deficits.items():
        if not delta:
            continue
        w = w + float(delta) * (kitchen_goal_distance(obs, name) < thresh).astype(np.float64)
    return w


def kitchen_irest_weight(obs, deficits: Mapping[str, float]) -> np.ndarray:
    """``sum_i deficit_i * max(0, d_rest_i - d_i)``. Fires on the way to the ball."""
    w = np.zeros(np.asarray(obs).shape[:-1], dtype=np.float64)
    for name, delta in deficits.items():
        if not delta:
            continue
        w = w + float(delta) * kitchen_rest_gap(obs, name)
    return w


def kitchen_ihold_gate(
    obs,
    act,
    *,
    radius: float = KITCHEN_HOLD_RADIUS,
    close: float = KITCHEN_HOLD_CLOSE,
    thresh: float = BONUS_THRESH,
):
    """1 if arm is in the D_off kettle-hold ball, gripper closed, kettle not in-ball.

    Works on numpy or torch. ``disp_MW>=0.8`` is *not* used — that gate pays the
    burner walk. Zero on non-kitchen shapes.
    """
    if _is_torch(obs):
        return _ihold_gate_torch(obs, act, radius=radius, close=close, thresh=thresh)
    obs_a = np.asarray(obs, dtype=np.float64)
    act_a = np.asarray(act, dtype=np.float64)
    if obs_a.shape[-1] != 59 or act_a.shape[-1] < 1:
        return np.zeros(obs_a.shape[:-1], dtype=np.float64)
    dist = np.linalg.norm(obs_a[..., :9] - KITCHEN_HOLD_QPOS, axis=-1)
    d_k = kitchen_goal_distance(obs_a, "kettle")
    closed = act_a[..., -1] < close
    return ((dist <= radius) & closed & (d_k >= thresh)).astype(np.float64)


def kitchen_ihold_weight(
    obs,
    act,
    streak=None,
    *,
    radius: float = KITCHEN_HOLD_RADIUS,
    close: float = KITCHEN_HOLD_CLOSE,
    thresh: float = BONUS_THRESH,
    cap: int = KITCHEN_HOLD_STREAK_CAP,
):
    """``gate * min(τ, cap) / cap``. ``streak is None`` counts as τ=1.

    ``streak`` may be a scalar or a ``(B,)`` / ``(B, 1)`` column; extra
    trailing singleton dims are squeezed so replay columns broadcast.
    """
    gate = kitchen_ihold_gate(obs, act, radius=radius, close=close, thresh=thresh)
    if _is_torch(gate):
        import torch

        if streak is None:
            tau = torch.ones_like(gate)
        else:
            tau = streak if torch.is_tensor(streak) else torch.as_tensor(streak, device=gate.device, dtype=gate.dtype)
            tau = tau.to(device=gate.device, dtype=gate.dtype)
            while tau.ndim > gate.ndim and tau.shape[-1] == 1:
                tau = tau.squeeze(-1)
            tau = torch.broadcast_to(tau, gate.shape)
        return gate * tau.clamp(max=float(cap)) / float(cap)
    if streak is None:
        tau = np.ones_like(gate)
    else:
        tau = np.asarray(streak, dtype=np.float64)
        while tau.ndim > gate.ndim and tau.shape[-1] == 1:
            tau = np.squeeze(tau, axis=-1)
        tau = np.broadcast_to(tau, gate.shape)
    return gate * np.minimum(tau, float(cap)) / float(cap)


def kitchen_next_hold_streak(action, prev=0.0, *, close: float = KITCHEN_HOLD_CLOSE) -> float:
    """Consecutive close-gripper steps. Resets when the last action dim opens."""
    act = np.asarray(action).reshape(-1)
    if act.size == 0:
        return 0.0
    if float(act[-1]) < close:
        return float(prev) + 1.0
    return 0.0


def kitchen_hold_streak_from_actions(
    actions,
    terminated=None,
    truncated=None,
    *,
    close: float = KITCHEN_HOLD_CLOSE,
) -> np.ndarray:
    """Replay consecutive close-gripper counts. Resets on open or episode end.

    Used when loading D_off / old kitchen npz that have no ``hold_streak``
    column. Minari kitchen dumps stay in episode order, so this is the same
    counter the online collect loop writes.
    """
    act = np.asarray(actions)
    n = int(act.shape[0]) if act.ndim >= 1 else 0
    out = np.zeros((n, 1), dtype=np.float32)
    if n == 0 or act.ndim < 2 or act.shape[-1] < 1:
        return out
    grip = act.reshape(n, -1)[:, -1]
    done = np.zeros(n, dtype=bool)
    if terminated is not None:
        done |= np.asarray(terminated).reshape(-1).astype(bool)
    if truncated is not None:
        done |= np.asarray(truncated).reshape(-1).astype(bool)
    tau = 0.0
    for i in range(n):
        tau = tau + 1.0 if float(grip[i]) < close else 0.0
        out[i, 0] = tau
        if done[i]:
            tau = 0.0
    return out


def _is_torch(x) -> bool:
    return type(x).__module__.startswith("torch")


def _ihold_gate_torch(obs, act, *, radius: float, close: float, thresh: float):
    import torch

    if obs.shape[-1] != 59 or act.shape[-1] < 1:
        return torch.zeros(obs.shape[:-1], dtype=obs.dtype, device=obs.device)
    mu = torch.as_tensor(KITCHEN_HOLD_QPOS, dtype=obs.dtype, device=obs.device)
    dist = torch.linalg.norm(obs[..., :9] - mu, dim=-1)
    idx = torch.as_tensor(OBS_ELEMENT_INDICES["kettle"] + _FLAT_QPOS_OFFSET, device=obs.device)
    goal = torch.as_tensor(OBS_ELEMENT_GOALS["kettle"], dtype=obs.dtype, device=obs.device)
    d_k = torch.linalg.norm(obs[..., idx] - goal, dim=-1)
    closed = act[..., -1] < close
    return ((dist <= radius) & closed & (d_k >= thresh)).to(dtype=obs.dtype)


def kitchen_persistent_n(
    obs,
    tasks: Sequence[str] | None = None,
    *,
    thresh: float = BONUS_THRESH,
) -> float:
    """How many listed kitchen goals are currently inside ``thresh``."""
    if isinstance(obs, Mapping) and "achieved_goal" in obs and "desired_goal" in obs:
        achieved: Mapping[str, Any] = obs["achieved_goal"]
        desired: Mapping[str, Any] = obs["desired_goal"]
        names: Iterable[str] = tasks if tasks is not None else desired.keys()
        n = 0
        for name in names:
            if name not in achieved or name not in desired:
                continue
            distance = np.linalg.norm(
                np.asarray(achieved[name], dtype=np.float64)
                - np.asarray(desired[name], dtype=np.float64)
            )
            if distance < thresh:
                n += 1
        return float(n)

    if isinstance(obs, Mapping) and "observation" in obs:
        return kitchen_persistent_n(obs["observation"], tasks, thresh=thresh)

    if tasks is None:
        tasks = KITCHEN_D4RL_EVAL_TASKS
    n = 0
    for name in tasks:
        distance = np.linalg.norm(
            kitchen_goal_from_flat(obs, name) - OBS_ELEMENT_GOALS[name]
        )
        if distance < thresh:
            n += 1
    return float(n)


def wrap_kitchen_persistent_reward(env, tasks: Sequence[str] | None = None):
    """Replace the live env reward with persistent +n. gymnasium only; no MuJoCo."""
    import gymnasium

    class _KitchenPersistentReward(gymnasium.Wrapper):
        def __init__(self, inner, task_names):
            super().__init__(inner)
            self._tasks = list(task_names) if task_names is not None else None

        def step(self, action):
            obs, reward, terminated, truncated, info = self.env.step(action)
            persistent = kitchen_persistent_n(obs, self._tasks)
            info = {} if info is None else dict(info)
            info["kitchen/sparse_env_reward"] = float(reward)
            info["kitchen/persistent_n"] = persistent
            return obs, persistent, terminated, truncated, info

    return _KitchenPersistentReward(env, tasks)


def maybe_wrap_kitchen_env(env, task_name: str):
    if not is_kitchen_task(task_name):
        return env
    return wrap_kitchen_persistent_reward(env, kitchen_tasks(task_name))
