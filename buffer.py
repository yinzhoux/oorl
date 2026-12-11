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
        
        self._observations = zero_tensor_from_example(observation_example, size, self.buffer_device)
        self._next_observations = zero_tensor_from_example(observation_example, size, self.buffer_device)
        self._actions = zero_tensor_from_example(action_example, size, self.buffer_device)
        self._rewards = torch.zeros(
            (size, 1), dtype=torch.float32, device=self.buffer_device
        )
        self._terminated = torch.zeros(
            (size, 1), dtype=torch.float32, device=self.buffer_device
        )
        self._truncated = torch.zeros(
            (size, 1), dtype=torch.float32, device=self.buffer_device
        )

        self.dict_map = {
            "observations": self._observations,
            "next_observations": self._next_observations,
            "actions": self._actions,
            "rewards": self._rewards,
            "terminated": self._terminated,
            "truncated": self._truncated
        }

        self._ptr = 0
        self._curr_size = 0
        self._size = size
        self._frozen = False
        self._has_physics = False

    def attach_physics_info(self, dataset):
        if "physics" in dataset and "next_physics" in dataset:
            n, pdim = dataset["physics"].shape
            assert n == self._size
            p_example = dataset["physics"][0]

            self._physics = zero_tensor_from_example(p_example, n, self.buffer_device)
            self._next_physics = zero_tensor_from_example(p_example, n, self.buffer_device)
            self.dict_map["physics"] = self._physics
            self.dict_map["next_physics"] = self._next_physics
            self.dict_map["physics"][:n] = to_tensor_and_unsqueeze_last_dim(
                dataset["physics"], device=self.buffer_device
            )
            self.dict_map["next_physics"][:n] = to_tensor_and_unsqueeze_last_dim(
                dataset["next_physics"][:n], device=self.buffer_device
            )
            self._has_physics = True

    @classmethod
    def from_dataset(
        cls, dataset: dict, *, train_device: str, buffer_device: str = "cpu", size: int = None
    ):
        curr_size = int (dataset["observations"].shape[0])
        n = curr_size if not size else size
        if size: assert curr_size <= size, f"Given size {size} is smaller than dataset size {curr_size}"

        buf = cls(
            dataset["observations"][0],
            dataset["actions"][0],
            size=n,
            buffer_device=buffer_device,
            train_device=train_device,
        )

        for key, tensor in buf.dict_map.items():
            assert key in dataset, f"dataset do not have field {key}."
            tensor[:curr_size] = to_tensor_and_unsqueeze_last_dim(
                dataset[key], device=buffer_device
                )

        buf._curr_size = curr_size
        buf._ptr = curr_size % buf._size    
        buf._frozen = True
        return buf

    @classmethod
    def from_ckpt(
        cls, path, *, train_device: str, buffer_device: str = "cpu"
    ):
        dataset = torch.load(path, map_location="cpu", weights_only=True)
        buf = cls.from_dataset(
            dataset, 
            train_device=train_device, 
            buffer_device=buffer_device,
            size=dataset["size"]
        )

        if "physics" in dataset and "next_physics" in dataset:
            buf.attach_physics_info(dataset)

        buf._ptr = dataset["ptr"]
        buf._curr_size = dataset["curr_size"]
        buf._frozen = dataset["frozen"]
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

    def append(
        self, observation, action, next_observation, reward, terminated, truncated
    ):
        if self._frozen:
            raise RuntimeError("Cannot append to a frozen dataset buffer")
        if self._has_physics:
            raise RuntimeError("Append to a buffer with physics is undefined.")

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
        idx = torch.randint(
            low=0, high=self._curr_size, size=(batch_size,), device=self.buffer_device
        )
        terminated = self._terminated[idx].to(self.buffer_device)
        truncated = self._truncated[idx].to(self.buffer_device)

        next_idx = (idx + 1) % self._size
        latest_idx = (self._ptr - 1) % self._size
        
        done = terminated.bool() | truncated.bool()
        not_valid = done.squeeze() | ((idx == latest_idx).bool())
        safe_next_idx = torch.where(not_valid, idx, next_idx)
        
        next_actions = self._actions[safe_next_idx]
        next_actions[not_valid, :] = 0
        
        batch = {
            "observations": self._observations[idx].to(self.train_device),
            "actions": self._actions[idx].to(self.train_device),
            "next_observations": self._next_observations[idx].to(self.train_device),
            "next_actions": next_actions.to(self.train_device),
            "rewards": self._rewards[idx].to(self.train_device),
            "terminated": terminated.to(self.train_device),
            "truncated": truncated.to(self.train_device),
            "done": done.float().to(self.train_device),
            "next_action_not_valid": not_valid.float().to(self.train_device),
        }

        if self._has_physics:
            batch["physics"] = self._physics[idx].to(self.train_device)
            batch["next_physics"] = self._next_physics[idx].to(self.train_device)

        return batch

    def excellent_sample(self, batch_size):
        assert batch_size <= self._curr_size
        scores = self._rewards[: self._curr_size, 0]
        idx = torch.topk(scores, batch_size, largest=True).indices

        return {
            "observations": self._observations[idx].to(self.train_device),
            "actions": self._actions[idx].to(self.train_device),
            "rewards": self._rewards[idx].to(self.train_device),
        }

    def save(self, path):
        """
        Save buffer to file, zero data included.
        """
        data = self.dict_map.copy() # not modify the original buffer.
        data.update({
            "ptr": self._ptr,
            "curr_size": self._curr_size,
            "size": self._size,
            "frozen": self._frozen,
            "has_physics": self._has_physics
        })

        torch.save(data, path)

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

def sample_mixed(
    offline: Buffer, online: Buffer, batch_size: int, offline_ratio: float
):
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
    perm = torch.randperm(
        out["observations"].shape[0], device=out["observations"].device
    )
    return {k: v[perm] for k, v in out.items()}

def to_tensor_and_unsqueeze_last_dim(data, device):
    t = torch.as_tensor(
        np.asarray(data, dtype=np.float32), device=device 
    )
    if t.ndim == 1:
        t = t.unsqueeze(-1)
    return t

def zero_tensor_from_example(example, size, device):
    example = np.asarray(example)
    return torch.zeros(
        (size, *example.shape), dtype=torch.float32, device=device
    )