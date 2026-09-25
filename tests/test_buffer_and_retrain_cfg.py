"""Buffer dump/load and retrain-budget helper. No env required."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from buffer import Buffer
from train_utils import resolve_retrain_updates, set_seed


def test_buffer_npz_roundtrip(tmp_path):
    obs = np.zeros(3, dtype=np.float32)
    act = np.zeros(2, dtype=np.float32)
    buf = Buffer(obs, act, size=16, buffer_device="cpu", train_device="cpu")
    for i in range(5):
        buf.append(
            np.full(3, i, dtype=np.float32),
            np.full(2, 0.1 * i, dtype=np.float32),
            np.full(3, i + 1, dtype=np.float32),
            float(i),
            i == 4,
            False,
        )
    path = tmp_path / "on.npz"
    buf.save_npz(path)
    loaded = Buffer.load_npz(path, train_device="cpu", buffer_device="cpu")
    assert loaded.size == 5
    orig = buf.to_numpy_dict()
    got = loaded.to_numpy_dict()
    for k in orig:
        assert np.allclose(orig[k], got[k])
    batch = loaded.sample(4)
    assert batch["observations"].shape == (4, 3)
    assert batch["actions"].shape == (4, 2)
    assert batch["hold_streak"].shape == (4, 1)


def test_buffer_old_npz_without_hold_streak_loads_zeros(tmp_path):
    n = 3
    path = tmp_path / "old.npz"
    np.savez_compressed(
        path,
        observations=np.zeros((n, 3), dtype=np.float32),
        actions=np.zeros((n, 2), dtype=np.float32),
        next_observations=np.ones((n, 3), dtype=np.float32),
        rewards=np.ones((n, 1), dtype=np.float32),
        terminated=np.zeros((n, 1), dtype=np.float32),
        truncated=np.zeros((n, 1), dtype=np.float32),
    )
    loaded = Buffer.load_npz(path, train_device="cpu", buffer_device="cpu")
    assert np.allclose(loaded.to_numpy_dict()["hold_streak"], 0.0)
    batch = loaded.sample(2)
    assert "hold_streak" in batch
    assert int(torch.count_nonzero(batch["hold_streak"])) == 0


def test_buffer_kitchen_npz_without_hold_streak_reconstructs(tmp_path):
    n = 4
    act = np.zeros((n, 9), dtype=np.float32)
    act[:, -1] = [-0.16, -0.16, 0.20, -0.16]
    path = tmp_path / "kitchen_old.npz"
    np.savez_compressed(
        path,
        observations=np.zeros((n, 59), dtype=np.float32),
        actions=act,
        next_observations=np.zeros((n, 59), dtype=np.float32),
        rewards=np.ones((n, 1), dtype=np.float32),
        terminated=np.zeros((n, 1), dtype=np.float32),
        truncated=np.zeros((n, 1), dtype=np.float32),
    )
    loaded = Buffer.load_npz(path, train_device="cpu", buffer_device="cpu")
    assert loaded.to_numpy_dict()["hold_streak"].reshape(-1).tolist() == [1.0, 2.0, 0.0, 1.0]


def test_buffer_hold_streak_roundtrip(tmp_path):
    obs = np.zeros(3, dtype=np.float32)
    act = np.zeros(2, dtype=np.float32)
    buf = Buffer(obs, act, size=8, buffer_device="cpu", train_device="cpu")
    buf.append(obs, act, obs, 0.0, False, False, hold_streak=8.0)
    buf.append(obs, act, obs, 0.0, False, False, hold_streak=1.0)
    got = buf.to_numpy_dict()["hold_streak"].reshape(-1)
    assert float(got[0]) == 8.0
    assert float(got[1]) == 1.0
    path = tmp_path / "st.npz"
    buf.save_npz(path)
    loaded = Buffer.load_npz(path, train_device="cpu", buffer_device="cpu")
    assert np.allclose(loaded.to_numpy_dict()["hold_streak"].reshape(-1)[:2], [8.0, 1.0])


def test_resolve_retrain_updates():
    cfg = SimpleNamespace(retrain_updates=0, offline_updates=100, online_frames=50, rev_utd_ratio=1)
    assert resolve_retrain_updates(cfg, exploit_updates=77) == 77
    cfg.retrain_updates = 12
    assert resolve_retrain_updates(cfg, exploit_updates=77) == 12
    cfg.retrain_updates = 0
    assert resolve_retrain_updates(cfg) == 150


def test_parse_tyro_bool_flags():
    from config import OOOConfig, parse

    cfg = parse(
        OOOConfig,
        [
            "--config",
            "configs/ooo/iql-ooo/mujoco_halfcheetah_medium-v0.yaml",
            "--train.no-offline-bonus",
            "--train.stop-after-offline",
            "--train.seed",
            "0",
        ],
    )
    assert cfg.train.offline_bonus is False
    assert cfg.train.stop_after_offline is True
    assert cfg.train.seed == 0


def test_set_seed_reproduces_torch():
    set_seed(7)
    a = torch.randn(4)
    set_seed(7)
    b = torch.randn(4)
    assert torch.allclose(a, b)


def test_ooo_lab_status_parses_tqdm(tmp_path):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "ooo_lab_status", Path(__file__).resolve().parents[1] / "scripts" / "ooo_lab_status.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    log = tmp_path / "job.log"
    log.write_text(
        "wandb: View run at https://wandb.ai/org/oorl/runs/abc\n"
        "ooo offline pretrain:   2%|▏         | 19586/1000000 [03:17<2:41:38, 101.08it/s]\n"
    )
    info = mod.summarize(log)
    assert info["progress"]["step"] == 19586
    assert info["progress"]["total"] == 1_000_000
    assert "abc" in info["wandb"]


def test_launch_ooo_retrain_refuses_without_gpu_or_buffer():
    import subprocess
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "launch_ooo_retrain.sh"
    no_gpu = subprocess.run(["bash", str(script), "--buffer", "x.npz"], capture_output=True, text=True)
    assert no_gpu.returncode != 0
    assert "CUDA_VISIBLE_DEVICES" in no_gpu.stderr
    env = {"CUDA_VISIBLE_DEVICES": "3"}
    no_buf = subprocess.run(["bash", str(script)], capture_output=True, text=True, env={**env})
    assert no_buf.returncode != 0
    assert "--buffer" in no_buf.stderr


def test_analyze_ooo_buffers_tiny_npz(tmp_path):
    import json
    import subprocess
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "analyze_ooo_buffers.py"
    rng = np.random.default_rng(0)
    for name, shift in [("a.npz", 0.0), ("b.npz", 2.0)]:
        n = 80
        np.savez_compressed(
            tmp_path / name,
            observations=rng.normal(shift, 1.0, size=(n, 3)).astype(np.float32),
            actions=rng.normal(shift, 0.5, size=(n, 2)).astype(np.float32),
            next_observations=rng.normal(shift, 1.0, size=(n, 3)).astype(np.float32),
            rewards=np.full((n, 1), shift, dtype=np.float32),
            terminated=np.zeros((n, 1), dtype=np.float32),
            truncated=(np.arange(n) % 10 == 9).astype(np.float32).reshape(n, 1),
        )
    out = tmp_path / "cmp.json"
    proc = subprocess.run(
        ["python3", str(script), str(tmp_path / "a.npz"), str(tmp_path / "b.npz"), "--json", str(out)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "a.npz" in proc.stdout
    payload = json.loads(out.read_text())
    assert len(payload["summaries"]) == 2
    pair = payload["pairs"][0]
    assert pair["obs_mmd2"] > 0.0
    assert pair["act_mean_l2"] > 0.5
    assert payload["summaries"][0]["action_nan_rows"] == 0
    assert payload["summaries"][0]["action_first_nan_row"] == -1


def test_analyze_ooo_buffers_reports_first_nan_action_row(tmp_path):
    import json
    import subprocess
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "analyze_ooo_buffers.py"
    n = 20
    act = np.zeros((n, 2), dtype=np.float32)
    act[7] = np.nan
    np.savez_compressed(
        tmp_path / "poison.npz",
        observations=np.zeros((n, 3), dtype=np.float32),
        actions=act,
        next_observations=np.zeros((n, 3), dtype=np.float32),
        rewards=np.ones((n, 1), dtype=np.float32),
        terminated=np.zeros((n, 1), dtype=np.float32),
        truncated=np.ones((n, 1), dtype=np.float32),
    )
    out = tmp_path / "cmp.json"
    subprocess.run(
        ["python3", str(script), str(tmp_path / "poison.npz"), "--json", str(out)],
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads(out.read_text())["summaries"][0]
    assert summary["action_nan_rows"] == 1
    assert summary["action_first_nan_row"] == 7
    assert summary["obs_nan_rows"] == 0


def test_setup_kitchen_ext_refuses_lightyear():
    from pathlib import Path

    text = Path("scripts/setup_kitchen_ext.sh").read_text()
    assert "lightyear" in text
    assert "FORCE_KITCHEN_EXT" in text


def test_kitchen_rnd_yaml_parses():
    from config import OOOConfig, parse

    cfg = parse(OOOConfig, ["--config", "configs/ooo/iql-ooo/D4RL_kitchen_mixed-v2_rnd.yaml"])
    assert cfg.world.task_name == "D4RL/kitchen/mixed-v2"
    assert cfg.algo.explore_bonus == "rnd"
    assert cfg.train.seed == 0
    assert cfg.world.obs_clip == 10.0


def test_kitchen_ioe_hold_yaml_parses():
    from config import OOOConfig, parse

    cfg = parse(OOOConfig, ["--config", "configs/ooo/iql-ooo/D4RL_kitchen_mixed-v2_ioe_hold.yaml"])
    assert cfg.algo.explore_bonus == "ioe_hold"
    assert cfg.algo.ioe_hold_coef == 0.25
    assert cfg.world.obs_clip == 10.0
    assert cfg.train.data_schedule == "natural"


def test_data_out_keeps_raw_obs_for_hold_gate():
    from world import World, WorldCfg

    w = World.__new__(World)
    w.cfg = WorldCfg(state_normalization=True, obs_norm_eps=1e-6, obs_clip=10.0)
    w._obs_mean_np = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    w._obs_std_np = np.array([2.0, 1.0, 1.0], dtype=np.float32)
    w._obs_mean = torch.as_tensor(w._obs_mean_np)
    w._obs_std = torch.as_tensor(w._obs_std_np)
    raw = np.array([[5.0, 2.0, 3.0]], dtype=np.float32)
    batch = w.data_out({"observations": raw, "actions": np.zeros((1, 2), dtype=np.float32)})
    assert np.allclose(batch["observations_raw"], raw)
    assert not np.allclose(batch["observations"], raw)


def test_obs_norm_clips_exploding_kitchen_dims():
    from world import World, WorldCfg

    w = World.__new__(World)
    w.cfg = WorldCfg(state_normalization=True, obs_norm_eps=1e-6, obs_clip=10.0)
    w._obs_mean_np = np.zeros(3, dtype=np.float32)
    w._obs_std_np = np.array([1.0, 1e-5, 1.0], dtype=np.float32)
    w._obs_mean = torch.zeros(3)
    w._obs_std = torch.tensor([1.0, 1e-5, 1.0])
    raw = np.array([[0.0, 0.3, 0.0]], dtype=np.float32)
    out = w._norm_obs(raw)
    assert float(np.max(np.abs(out))) <= 10.0 + 1e-5
    w.cfg.obs_clip = 0.0
    raw_z = w._norm_obs(raw)
    assert float(np.abs(raw_z[0, 1])) > 1000.0


def test_empty_buffer_save_raises(tmp_path):
    buf = Buffer(np.zeros(1, dtype=np.float32), np.zeros(1, dtype=np.float32), size=4)
    try:
        buf.save_npz(tmp_path / "empty.npz")
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError")
