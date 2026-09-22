"""Buffer dump/load and retrain-budget helper. No env required."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from buffer import Buffer
from train_utils import resolve_retrain_updates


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


def test_resolve_retrain_updates():
    cfg = SimpleNamespace(retrain_updates=0, offline_updates=100, online_frames=50, rev_utd_ratio=1)
    assert resolve_retrain_updates(cfg, exploit_updates=77) == 77
    cfg.retrain_updates = 12
    assert resolve_retrain_updates(cfg, exploit_updates=77) == 12
    cfg.retrain_updates = 0
    assert resolve_retrain_updates(cfg) == 150


def test_empty_buffer_save_raises(tmp_path):
    buf = Buffer(np.zeros(1, dtype=np.float32), np.zeros(1, dtype=np.float32), size=4)
    try:
        buf.save_npz(tmp_path / "empty.npz")
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError")
