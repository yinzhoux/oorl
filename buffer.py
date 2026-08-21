import numpy as np
import torch

class Buffer:
    def __init__(    
        self,
        observation_example: np.ndarray,
        action_example: np.ndarray,
        size: int = 1000000,
        buffer_device: str = "cpu",
        train_device: str = "cuda"
    ):
        self.buffer_device = buffer_device
        self.train_device = train_device
        def zeros_from_example(example: np.ndarray, size):
            return torch.zeros(size=(size,*(example.shape))).to(self.buffer_device)
        self._observations = zeros_from_example(observation_example, size)
        self._next_observations = zeros_from_example(observation_example, size)
        self._actions = zeros_from_example(action_example, size)
        self._terminated = torch.zeros(size=(size,1))
        self._truncated = torch.zeros(size=(size,1))
        self._reward = torch.zeros(size=(size,1))
        self._done = torch.zeros(size=(size,1))

        self._ptr = 0
        self._curr_size = 0
        self._size = size


    def append(self, observation, action, next_observation, reward, terminated, truncated):
        self._observations[self._ptr]       = torch.from_numpy(observation).to(self.buffer_device)
        self._next_observations[self._ptr]  = torch.from_numpy(next_observation).to(self.buffer_device)
        self._actions[self._ptr]            = torch.from_numpy(action).to(self.buffer_device)
        self._terminated[self._ptr]         = terminated
        self._truncated[self._ptr]          = truncated
        self._reward[self._ptr]             = reward
        self._done[self._ptr]               = terminated or truncated

        self._ptr += 1
        self._ptr %= self._size
        self._curr_size = min(self._size, self._curr_size + 1)


    def sample(self, batch_size: int = 256):
        idx = torch.randint(low=0, high=self._curr_size, size=(batch_size,))
        batch = {
            "observations": self._observations[idx].to(self.train_device),
            "actions": self._actions[idx].to(self.train_device),
            "next_observations": self._next_observations[idx].to(self.train_device),
            "rewards": self._reward[idx].to(self.train_device),
            "terminated": self._terminated[idx].to(self.train_device),
            "truncated": self._truncated[idx].to(self.train_device),
            "done": self._done[idx].to(self.train_device)
        }
        return batch
