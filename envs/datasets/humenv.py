"""Read flat HumEnv HDF5 transitions independently of World and Buffer."""

from pathlib import Path

import h5py
import numpy as np

_FIELDS = (
    "observation",
    "action",
    "next_observation",
    "qpos",
    "qvel",
    "next_qpos",
    "next_qvel",
)
_OPTIONAL = ("reward", "terminated", "truncated")


def load_humenv_dataset(
    path: str | Path, *, rows: slice = slice(None)
) -> dict[str, np.ndarray]:
    """Read aligned rows, preserving native field names and physics precision.

    Optional scalars are returned as (N, 1) only when present in the file.
    Use a positive-stride slice to limit memory use on large files.
    """
    with h5py.File(Path(path).expanduser(), "r") as f:
        missing = [key for key in _FIELDS if key not in f]
        if missing:
            raise ValueError(f"{path}: missing fields {missing}")

        fields = _FIELDS + tuple(key for key in _OPTIONAL if key in f)
        for key in fields:
            field = f[key]
            if not isinstance(field, h5py.Dataset) or field.dtype.kind not in "biuf":
                raise ValueError(f"{key} must be a numeric dataset")
            if key in _FIELDS:
                if field.ndim != 2 or not all(field.shape):
                    raise ValueError(
                        f"{key}: expected nonempty (N, D), got {field.shape}"
                    )
            elif field.ndim != 1 and not (field.ndim == 2 and field.shape[1] == 1):
                raise ValueError(f"{key}: expected (N,) or (N, 1), got {field.shape}")
            if len(field) != len(f["observation"]):
                raise ValueError(f"{key}: row count differs from observation")

        for key in ("observation", "qpos", "qvel"):
            if f[key].shape != f[f"next_{key}"].shape:
                raise ValueError(f"{key} and next_{key} shapes differ")

        data = {key: f[key][rows] for key in fields}
        for key in _OPTIONAL:
            if key in data:
                data[key] = data[key].reshape(-1, 1)
        return data
