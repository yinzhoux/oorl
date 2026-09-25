from pathlib import Path

import numpy as np
import torch

TRANSITION_KEYS = (
    "observations",
    "actions",
    "next_observations",
    "rewards",
    "terminated",
    "truncated",
)


class Buffer:
    """Circular replay. Core keys stay in TRANSITION_KEYS so old npz still load.

    Optional column ``hold_streak``: consecutive close-gripper steps for
    kitchen ``ioe_hold``. Missing on load → zeros (D_off / old dumps).
    """

    def __init__(
        self,
        observation_example: np.ndarray,
        action_example: np.ndarray,
        size: int = 1000000,
        buffer_device: str = "cpu",
        train_device: str = "cuda",
    ):
        self.buffer_device = buffer_device
        self.train_device = train_device

        def zeros_from_example(example, size):
            example = np.asarray(example)
            return torch.zeros((size, *example.shape), dtype=torch.float32, device=self.buffer_device)

        self._observations = zeros_from_example(observation_example, size)
        self._next_observations = zeros_from_example(observation_example, size)
        self._actions = zeros_from_example(action_example, size)
        self._rewards = torch.zeros((size, 1), dtype=torch.float32, device=self.buffer_device)
        self._terminated = torch.zeros((size, 1), dtype=torch.float32, device=self.buffer_device)
        self._truncated = torch.zeros((size, 1), dtype=torch.float32, device=self.buffer_device)
        self._hold_streak = torch.zeros((size, 1), dtype=torch.float32, device=self.buffer_device)

        self._ptr = 0
        self._curr_size = 0
        self._size = size
        self._frozen = False

    @classmethod
    def from_dataset(cls, dataset: dict, *, train_device: str, buffer_device: str = "cpu"):
        n = int(dataset["observations"].shape[0])
        buf = cls(
            dataset["observations"][0],
            dataset["actions"][0],
            size=n,
            buffer_device=buffer_device,
            train_device=train_device,
        )
        buf._load_all(dataset)
        buf._frozen = True
        return buf

    @property
    def size(self) -> int:
        return self._curr_size

    @property
    def observation_example(self):
        return self._observations[0].detach().cpu().numpy()

    @property
    def action_example(self):
        return self._actions[0].detach().cpu().numpy()

    def __len__(self):
        return self._curr_size

    def _put_row(self, dst, value, idx):
        t = torch.as_tensor(value, dtype=torch.float32, device=self.buffer_device)
        dst[idx] = t.reshape(dst[idx].shape)

    def _load_all(self, dataset: dict):
        n = int(dataset["observations"].shape[0])
        if n > self._size:
            raise ValueError(f"dataset length {n} exceeds buffer size {self._size}")

        def put(dst, src):
            t = torch.as_tensor(np.asarray(src, dtype=np.float32), device=self.buffer_device)
            if t.ndim == 1:
                t = t.unsqueeze(-1)
            dst[:n] = t

        put(self._observations, dataset["observations"])
        put(self._next_observations, dataset["next_observations"])
        put(self._actions, dataset["actions"])
        put(self._rewards, dataset["rewards"])
        put(self._terminated, dataset["terminated"])
        put(self._truncated, dataset["truncated"])
        if "hold_streak" in dataset:
            put(self._hold_streak, dataset["hold_streak"])
        else:
            obs = np.asarray(dataset["observations"])
            if obs.ndim >= 2 and obs.shape[-1] == 59:
                from kitchen import kitchen_hold_streak_from_actions

                put(
                    self._hold_streak,
                    kitchen_hold_streak_from_actions(
                        dataset["actions"],
                        dataset["terminated"],
                        dataset["truncated"],
                    ),
                )
        self._curr_size = n
        self._ptr = 0 if n == self._size else n

    def append(self, observation, action, next_observation, reward, terminated, truncated, hold_streak=0.0):
        if self._frozen:
            raise RuntimeError("Cannot append to a frozen dataset buffer")
        i = self._ptr
        self._put_row(self._observations, observation, i)
        self._put_row(self._next_observations, next_observation, i)
        self._put_row(self._actions, action, i)
        self._put_row(self._rewards, reward, i)
        self._put_row(self._terminated, terminated, i)
        self._put_row(self._truncated, truncated, i)
        self._put_row(self._hold_streak, hold_streak, i)
        self._ptr = (self._ptr + 1) % self._size
        self._curr_size = min(self._size, self._curr_size + 1)

    def to_numpy_dict(self) -> dict:
        """Export occupied rows. Order is storage order, not episode order."""
        n = self._curr_size
        if n == 0:
            raise RuntimeError("Cannot export an empty buffer")

        def cpu(t):
            return t[:n].detach().cpu().numpy()

        return {
            "observations": cpu(self._observations),
            "actions": cpu(self._actions),
            "next_observations": cpu(self._next_observations),
            "rewards": cpu(self._rewards),
            "terminated": cpu(self._terminated),
            "truncated": cpu(self._truncated),
            "hold_streak": cpu(self._hold_streak),
        }

    def save_npz(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.to_numpy_dict())
        return path

    @classmethod
    def load_npz(cls, path, *, train_device: str, buffer_device: str = "cpu"):
        with np.load(path) as data:
            missing = [k for k in TRANSITION_KEYS if k not in data.files]
            if missing:
                raise ValueError(f"npz missing {missing}: {path}")
            dataset = {k: data[k] for k in TRANSITION_KEYS}
            if "hold_streak" in data.files:
                dataset["hold_streak"] = data["hold_streak"]
        return cls.from_dataset(dataset, train_device=train_device, buffer_device=buffer_device)

    def sample(self, batch_size: int = 256):
        if self._curr_size == 0:
            raise RuntimeError("Cannot sample from an empty buffer")
        idx = torch.randint(low=0, high=self._curr_size, size=(batch_size,), device=self.buffer_device)
        terminated = self._terminated[idx].to(self.train_device)
        truncated = self._truncated[idx].to(self.train_device)
        return {
            "observations": self._observations[idx].to(self.train_device),
            "actions": self._actions[idx].to(self.train_device),
            "next_observations": self._next_observations[idx].to(self.train_device),
            "rewards": self._rewards[idx].to(self.train_device),
            "terminated": terminated,
            "truncated": truncated,
            "done": (terminated.bool() | truncated.bool()).float(),
            "hold_streak": self._hold_streak[idx].to(self.train_device),
        }


def resolve_offline_ratio(
    mode: str,
    *,
    offline_size: int,
    online_size: int,
    offline_ratio: float = 0.5,
    t: int = 0,
    T: int = 1,
    ratio_start: float = 1.0,
    ratio_end: float = 0.5,
) -> float:
    """Compute offline fraction for one mixed batch.

    Modes:
      fixed:        use `offline_ratio`
      natural:      |D_off| / (|D_off| + |D_on|)  (1.0 if online empty)
      online_only:  0.0
      linear_decay: lerp(ratio_start, ratio_end) by online progress t/T
    """
    mode = (mode or "fixed").lower()
    if mode == "fixed":
        ratio = float(offline_ratio)
    elif mode == "natural":
        total = int(offline_size) + int(online_size)
        ratio = 1.0 if total == 0 or online_size <= 0 else offline_size / total
    elif mode == "online_only":
        ratio = 0.0
    elif mode == "linear_decay":
        if T <= 1:
            frac = 1.0
        else:
            frac = min(max(float(t) / float(T - 1), 0.0), 1.0)
        ratio = float(ratio_start) + (float(ratio_end) - float(ratio_start)) * frac
    else:
        raise ValueError(
            f"Unknown data_schedule {mode!r}. "
            "Use 'fixed', 'natural', 'online_only', or 'linear_decay'."
        )
    return min(max(ratio, 0.0), 1.0)


def schedule_offline_ratio(
    train_cfg,
    offline: Buffer,
    online: Buffer,
    *,
    t: int,
    T: int | None = None,
    for_retrain: bool = False,
) -> float:
    """Resolve ratio from O2OTrainCfg fields.

    During online, pass frame index `t` and total frames `T` (defaults to online_frames).
    For final retrain, `for_retrain=True` freezes linear_decay at `offline_ratio_end`.
    """
    mode = getattr(train_cfg, "data_schedule", "fixed")
    if for_retrain and str(mode).lower() == "linear_decay":
        mode = "fixed"
        offline_ratio = float(train_cfg.offline_ratio_end)
    else:
        offline_ratio = float(train_cfg.offline_ratio)
    total = int(T) if T is not None else int(train_cfg.online_frames)
    return resolve_offline_ratio(
        mode,
        offline_size=offline.size,
        online_size=online.size,
        offline_ratio=offline_ratio,
        t=t,
        T=total,
        ratio_start=float(getattr(train_cfg, "offline_ratio_start", 1.0)),
        ratio_end=float(getattr(train_cfg, "offline_ratio_end", 0.5)),
    )


def sample_mixed(offline: Buffer, online: Buffer, batch_size: int, offline_ratio: float):
    """Draw `offline_ratio` of the batch from `offline`, the rest from `online`."""
    ratio = min(max(float(offline_ratio), 0.0), 1.0)
    n_off = int(round(batch_size * ratio))
    n_on = batch_size - n_off

    if n_on > 0 and online.size < n_on:
        if n_off == 0:
            return None
        return offline.sample(batch_size)

    batches = []
    if n_off > 0:
        batches.append(offline.sample(n_off))
    if n_on > 0:
        batches.append(online.sample(n_on))
    if not batches:
        return None
    if len(batches) == 1:
        return batches[0]

    out = {k: torch.cat([b[k] for b in batches], dim=0) for k in batches[0]}
    perm = torch.randperm(out["observations"].shape[0], device=out["observations"].device)
    return {k: v[perm] for k, v in out.items()}
