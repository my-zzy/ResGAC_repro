"""Vectorized per-environment replay with explicit next/terminal observations."""

import torch


class ReplayBuffer:
    def __init__(self, envs, capacity, actor_dim, critic_dim, action_dim, device):
        self.envs, self.capacity, self.device = envs, capacity, device
        widths = {
            "obs": actor_dim,
            "critic": critic_dim,
            "action": action_dim,
            "next_obs": actor_dim,
            "next_critic": critic_dim,
            "reward": 1,
            "bootstrap": 1,
        }
        self.storage = {name: torch.empty(capacity, envs, width, device=device) for name, width in widths.items()}
        self.pointer = 0
        self.size = 0

    @property
    def bytes(self):
        return sum(x.numel() * x.element_size() for x in self.storage.values())

    @torch.no_grad()
    def add(self, obs, action, reward, next_obs, terminated, truncated, terminal_obs):
        done = terminated | truncated
        values = {
            "obs": obs["policy"],
            "critic": obs["critic"],
            "action": action,
            "reward": reward[:, None],
            "bootstrap": (~terminated).float()[:, None],
            "next_obs": torch.where(done[:, None], terminal_obs["policy"], next_obs["policy"]),
            "next_critic": torch.where(done[:, None], terminal_obs["critic"], next_obs["critic"]),
        }
        for key, value in values.items():
            self.storage[key][self.pointer].copy_(value)
        self.pointer = (self.pointer + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def sample(self, batch_size, updates=1):
        if batch_size % self.envs or self.size == 0:
            raise ValueError("Batch size must be divisible by environments and replay nonempty")
        # Every update gets exactly batch_size/envs samples from each environment.
        samples = batch_size // self.envs
        time = torch.randint(self.size, (updates, samples, self.envs), device=self.device)
        environment = torch.arange(self.envs, device=self.device).expand_as(time)
        return {key: value[time, environment].reshape(updates, batch_size, -1) for key, value in self.storage.items()}
