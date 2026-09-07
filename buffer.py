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
    """Circular replay. Keys: observations, actions, next_observations, rewards, terminated, truncated."""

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
        self._curr_size = n
        self._ptr = 0 if n == self._size else n

    def append(self, observation, action, next_observation, reward, terminated, truncated):
        if self._frozen:
            raise RuntimeError("Cannot append to a frozen dataset buffer")
        i = self._ptr
        self._put_row(self._observations, observation, i)
        self._put_row(self._next_observations, next_observation, i)
        self._put_row(self._actions, action, i)
        self._put_row(self._rewards, reward, i)
        self._put_row(self._terminated, terminated, i)
        self._put_row(self._truncated, truncated, i)
        self._ptr = (self._ptr + 1) % self._size
        self._curr_size = min(self._size, self._curr_size + 1)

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
        }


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
