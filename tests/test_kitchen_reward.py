"""Kitchen persistent-reward helpers. No Minari / MuJoCo required."""

from __future__ import annotations

import numpy as np
import pytest

from kitchen import (
    BONUS_THRESH,
    KITCHEN_D4RL_EVAL_TASKS,
    KITCHEN_HOLD_QPOS,
    KITCHEN_REST_DIST,
    OBS_ELEMENT_GOALS,
    OBS_ELEMENT_INDICES,
    kitchen_goal_distance,
    kitchen_ihold_gate,
    kitchen_ihold_weight,
    kitchen_hold_streak_from_actions,
    kitchen_next_hold_streak,
    kitchen_imix_weight,
    kitchen_irest_weight,
    kitchen_persistent_n,
    kitchen_recover_kwargs,
    kitchen_rest_gap,
    kitchen_tasks,
    wrap_kitchen_persistent_reward,
)


def _flat_obs_with_goals(met: dict[str, bool]) -> np.ndarray:
    obs = np.zeros(59, dtype=np.float64)
    for name, goal in OBS_ELEMENT_GOALS.items():
        idx = OBS_ELEMENT_INDICES[name] + 9
        obs[idx] = goal if met.get(name, False) else goal + 10.0
    return obs


def test_recover_kwargs_mixed_forces_persistent_reward():
    kw = kitchen_recover_kwargs("D4RL/kitchen/mixed-v2")
    assert kw["remove_task_when_completed"] is False
    assert kw["terminate_on_tasks_completed"] is False
    assert kw["max_episode_steps"] == 450
    assert kw["tasks_to_complete"] == [
        "microwave",
        "kettle",
        "bottom burner",
        "light switch",
    ]


def test_recover_kwargs_complete_uses_d4rl_eval_tasks():
    kw = kitchen_recover_kwargs("D4RL/kitchen/complete-v2")
    assert tuple(kw["tasks_to_complete"]) == KITCHEN_D4RL_EVAL_TASKS
    assert kw["max_episode_steps"] == 280


def test_recover_kwargs_non_kitchen_empty():
    assert kitchen_recover_kwargs("mujoco/halfcheetah/medium-v0") == {}


def test_persistent_n_from_flat_obs():
    none = _flat_obs_with_goals({})
    assert kitchen_persistent_n(none, kitchen_tasks("D4RL/kitchen/mixed-v2")) == 0.0
    two = _flat_obs_with_goals({"microwave": True, "kettle": True})
    assert kitchen_persistent_n(two, kitchen_tasks("D4RL/kitchen/mixed-v2")) == 2.0
    # slide cabinet is not a mixed-v2 target
    slide = _flat_obs_with_goals({"slide cabinet": True})
    assert kitchen_persistent_n(slide, kitchen_tasks("D4RL/kitchen/mixed-v2")) == 0.0
    assert kitchen_persistent_n(slide, KITCHEN_D4RL_EVAL_TASKS) == 1.0


def test_persistent_n_from_goal_dict():
    obs = {
        "observation": np.zeros(59, dtype=np.float64),
        "achieved_goal": {
            "microwave": OBS_ELEMENT_GOALS["microwave"],
            "kettle": OBS_ELEMENT_GOALS["kettle"] + 5.0,
        },
        "desired_goal": {
            "microwave": OBS_ELEMENT_GOALS["microwave"],
            "kettle": OBS_ELEMENT_GOALS["kettle"],
        },
    }
    assert kitchen_persistent_n(obs) == 1.0
    just_missed = {
        "achieved_goal": {"microwave": OBS_ELEMENT_GOALS["microwave"] + BONUS_THRESH},
        "desired_goal": {"microwave": OBS_ELEMENT_GOALS["microwave"]},
    }
    assert kitchen_persistent_n(just_missed) == 0.0


def test_wrapper_replaces_sparse_zero():
    import gymnasium
    from gymnasium import spaces

    class SparseKitchen(gymnasium.Env):
        metadata = {"render_modes": []}

        def __init__(self):
            self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
            self.observation_space = spaces.Dict(
                {
                    "observation": spaces.Box(-np.inf, np.inf, shape=(59,), dtype=np.float64),
                    "achieved_goal": spaces.Dict(
                        {"microwave": spaces.Box(-np.inf, np.inf, shape=(1,), dtype=np.float64)}
                    ),
                    "desired_goal": spaces.Dict(
                        {"microwave": spaces.Box(-np.inf, np.inf, shape=(1,), dtype=np.float64)}
                    ),
                }
            )

        def reset(self, *, seed=None, options=None):
            return self._obs(), {}

        def step(self, action):
            return self._obs(), 0.0, False, True, {"tasks_to_complete": []}

        def _obs(self):
            return {
                "observation": _flat_obs_with_goals({"microwave": True}),
                "achieved_goal": {"microwave": OBS_ELEMENT_GOALS["microwave"].copy()},
                "desired_goal": {"microwave": OBS_ELEMENT_GOALS["microwave"].copy()},
            }

    env = wrap_kitchen_persistent_reward(SparseKitchen(), ["microwave"])
    _, reward, _, _, info = env.step(env.action_space.sample())
    assert reward == 1.0
    assert info["kitchen/sparse_env_reward"] == 0.0
    assert info["kitchen/persistent_n"] == 1.0
    env.close()


def test_diagnose_script_help():
    import subprocess
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "diagnose_kitchen_reward.py"
    proc = subprocess.run(["python3", str(script), "--help"], check=True, capture_output=True, text=True)
    assert "kitchen" in proc.stdout.lower()


def test_world_minari_load_passes_kitchen_kwargs(monkeypatch):
    """``world._load`` must splat kitchen kwargs into recover_environment."""
    import world as world_mod

    seen = []

    class FakeDataset:
        def recover_environment(self, eval_env=False, **kwargs):
            import gymnasium
            from gymnasium import spaces

            seen.append((eval_env, kwargs))

            class Dummy(gymnasium.Env):
                metadata = {"render_modes": []}

                def __init__(self):
                    self.observation_space = spaces.Box(-np.inf, np.inf, shape=(59,), dtype=np.float32)
                    self.action_space = spaces.Box(-1.0, 1.0, shape=(9,), dtype=np.float32)

                def reset(self, *a, **k):
                    return np.zeros(59, dtype=np.float32), {}

                def step(self, action):
                    return np.zeros(59, dtype=np.float32), 0.0, False, True, {}

            return Dummy()

        def iterate_episodes(self):
            return []

    class FakeMinari:
        @staticmethod
        def load_dataset(name, download=True):
            assert name == "D4RL/kitchen/mixed-v2"
            return FakeDataset()

    monkeypatch.setattr(world_mod, "_minari_to_transitions", lambda dataset: {
        "observations": np.zeros((1, 59), dtype=np.float32),
        "actions": np.zeros((1, 9), dtype=np.float32),
        "next_observations": np.zeros((1, 59), dtype=np.float32),
        "rewards": np.zeros((1,), dtype=np.float32),
        "terminated": np.zeros((1,), dtype=np.float32),
        "truncated": np.ones((1,), dtype=np.float32),
    })

    import sys
    monkeypatch.setitem(sys.modules, "minari", FakeMinari)

    env, eval_env, raw = world_mod._load("minari", "D4RL/kitchen/mixed-v2", "./.ogbench")
    assert len(seen) == 2
    for _, kwargs in seen:
        assert kwargs["remove_task_when_completed"] is False
        assert kwargs["terminate_on_tasks_completed"] is False
        assert kwargs["tasks_to_complete"][2] == "bottom burner"
        assert kwargs["max_episode_steps"] == 450
    assert raw["observations"].shape[-1] == 59
    env.close()
    eval_env.close()


def _set_object(obs: np.ndarray, name: str, qpos: np.ndarray) -> None:
    obs[OBS_ELEMENT_INDICES[name] + 9] = qpos


def test_imix_zero_on_approach_irest_positive():
    deficits = {"light switch": 0.11, "bottom burner": 0.25}
    rest = np.zeros(59, dtype=np.float64)
    # Unused light sits about 0.69 from its goal.
    _set_object(rest, "light switch", OBS_ELEMENT_GOALS["light switch"] + np.array([0.69, 0.0]))
    _set_object(rest, "bottom burner", OBS_ELEMENT_GOALS["bottom burner"] + np.array([0.88, 0.0]))
    assert kitchen_goal_distance(rest, "light switch") == np.float64(0.69)
    assert float(kitchen_rest_gap(rest, "light switch")) == 0.0
    assert float(kitchen_imix_weight(rest, deficits)) == 0.0
    assert float(kitchen_irest_weight(rest, deficits)) == 0.0

    approach = rest.copy()
    _set_object(approach, "light switch", OBS_ELEMENT_GOALS["light switch"] + np.array([0.50, 0.0]))
    assert kitchen_goal_distance(approach, "light switch") == np.float64(0.50)
    assert kitchen_goal_distance(approach, "light switch") > BONUS_THRESH
    assert float(kitchen_imix_weight(approach, deficits)) == 0.0
    assert float(kitchen_rest_gap(approach, "light switch")) == pytest.approx(0.19)
    assert float(kitchen_irest_weight(approach, deficits)) == pytest.approx(0.11 * 0.19)

    done = rest.copy()
    _set_object(done, "light switch", OBS_ELEMENT_GOALS["light switch"])
    assert float(kitchen_imix_weight(done, deficits)) == 0.11
    assert float(kitchen_irest_weight(done, deficits)) == np.float64(0.11 * KITCHEN_REST_DIST["light switch"])


def _hold_obs(*, kettle_offset: float = 0.406, arm=None) -> np.ndarray:
    obs = np.zeros(59, dtype=np.float64)
    obs[:9] = KITCHEN_HOLD_QPOS if arm is None else np.asarray(arm, dtype=np.float64)
    _set_object(obs, "kettle", OBS_ELEMENT_GOALS["kettle"] + np.array([kettle_offset, 0, 0, 0, 0, 0, 0]))
    return obs


def test_ihold_positive_on_rest_hold_zero_on_burner_and_open():
    hold = _hold_obs()
    closed = np.zeros(9, dtype=np.float64)
    closed[-1] = -0.16
    opened = closed.copy()
    opened[-1] = 0.05
    assert kitchen_goal_distance(hold, "kettle") == pytest.approx(0.406)
    assert float(kitchen_ihold_gate(hold, closed)) == 1.0
    assert float(kitchen_ihold_weight(hold, closed, streak=8)) == 1.0
    assert float(kitchen_ihold_weight(hold, closed, streak=4)) == 0.5
    assert float(kitchen_ihold_weight(hold, closed)) == 0.125
    assert float(kitchen_ihold_gate(hold, opened)) == 0.0

    in_ball = _hold_obs(kettle_offset=0.10)
    assert kitchen_goal_distance(in_ball, "kettle") < BONUS_THRESH
    assert float(kitchen_ihold_gate(in_ball, closed)) == 0.0

    burner_arm = KITCHEN_HOLD_QPOS + 3.0
    away = _hold_obs(arm=burner_arm)
    assert float(kitchen_ihold_gate(away, closed)) == 0.0


def test_ihold_torch_matches_numpy():
    import torch

    hold = _hold_obs()
    closed = np.zeros(9, dtype=np.float32)
    closed[-1] = -0.16
    obs_t = torch.as_tensor(np.stack([hold, hold], axis=0), dtype=torch.float32)
    act_t = torch.as_tensor(np.stack([closed, closed], axis=0), dtype=torch.float32)
    np_g = kitchen_ihold_gate(hold, closed)
    torch_g = kitchen_ihold_gate(obs_t, act_t)
    assert float(np_g) == 1.0
    assert torch_g.tolist() == [1.0, 1.0]
    streak_col = torch.tensor([[8.0], [4.0]], dtype=torch.float32)
    torch_w = kitchen_ihold_weight(obs_t, act_t, streak=streak_col)
    assert torch_w.tolist() == [1.0, 0.5]


def test_next_hold_streak_increments_on_close_resets_on_open():
    closed = np.zeros(9, dtype=np.float64)
    closed[-1] = -0.16
    opened = closed.copy()
    opened[-1] = 0.05
    assert kitchen_next_hold_streak(closed, 0.0) == 1.0
    assert kitchen_next_hold_streak(closed, 7.0) == 8.0
    assert kitchen_next_hold_streak(opened, 8.0) == 0.0
    assert kitchen_next_hold_streak(np.zeros(0), 3.0) == 0.0


def test_hold_streak_from_actions_resets_on_open_and_done():
    act = np.zeros((6, 9), dtype=np.float64)
    act[:, -1] = [-0.16, -0.16, 0.10, -0.16, -0.16, -0.16]
    done = np.array([0, 0, 0, 0, 1, 0], dtype=np.float64)
    st = kitchen_hold_streak_from_actions(act, done, np.zeros(6))
    assert st.reshape(-1).tolist() == [1.0, 2.0, 0.0, 1.0, 2.0, 1.0]
