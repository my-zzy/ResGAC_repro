# SPDX-License-Identifier: Apache-2.0
# Architecture and distributional SAC conventions adapted from Amazon FAR's
# Holosoma FastSAC. See third_party/HOLOSOMA_LICENSE and method_sources.json.
# Modifications: compact local interfaces, explicit normalization, CPU tests,
# stable tanh correction, and standalone export without Holosoma dependencies.
"""Published MLP sizes and distributional critics."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def trunk(n_input, hidden):
    layers = []
    for width in (hidden, hidden // 2, hidden // 4):
        layers.extend((nn.Linear(n_input, width), nn.LayerNorm(width), nn.SiLU()))
        n_input = width
    return nn.Sequential(*layers)


class RunningNormalization(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("variance", torch.ones(width))
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))

    @torch.no_grad()
    def update(self, x):
        batch_mean = x.mean(0)
        batch_variance = x.var(0, unbiased=False)
        count = x.shape[0]
        total = self.count + count
        delta = batch_mean - self.mean
        fraction = (count / total).float()
        self.variance.copy_(
            (self.count / total).float() * self.variance
            + fraction * batch_variance
            + delta.square() * (self.count * count / total.square()).float()
        )
        self.mean.add_(fraction * delta)
        self.count.copy_(total)

    def forward(self, x):
        return (x - self.mean) / (self.variance + 1e-5).sqrt()


class Actor(nn.Module):
    def __init__(self, observations=198, actions=29, hidden=512, action_scales=None):
        super().__init__()
        self.scaled_actions = action_scales is not None
        scales = torch.ones(actions) if action_scales is None else torch.tensor(action_scales, dtype=torch.float32)
        if scales.shape != (actions,) or not torch.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError("Expected one positive finite action scale per joint")
        # Stored in SACConfig; nonpersistent preserves legacy checkpoint loading.
        self.register_buffer("action_scales", scales, persistent=False)
        self.net = trunk(observations, hidden)
        self.mean_head = nn.Linear(hidden // 4, actions)
        self.std_head = nn.Linear(hidden // 4, actions)
        nn.init.zeros_(self.mean_head.weight)
        nn.init.zeros_(self.mean_head.bias)
        nn.init.zeros_(self.std_head.weight)
        nn.init.zeros_(self.std_head.bias)

    def distribution(self, obs):
        hidden = self.net(obs)
        mean = self.mean_head(hidden)
        # Upstream smooth bounds, rather than hard-clipping saturated log std.
        log_std = -5 + 2.5 * (self.std_head(hidden).tanh() + 1)
        return mean, log_std

    def forward(self, obs):
        action = self.distribution(obs)[0].tanh()
        return action * self.action_scales if self.scaled_actions else action

    def sample(self, obs):
        mean, log_std = self.distribution(obs)
        noise = torch.randn_like(mean)
        unsquashed = mean + log_std.exp() * noise
        action = unsquashed.tanh()
        log_prob = -0.5 * noise.square() - log_std - 0.5 * math.log(2 * math.pi)
        correction = 2 * (math.log(2) - unsquashed - F.softplus(-2 * unsquashed))
        if self.scaled_actions:
            return (
                action * self.action_scales,
                (log_prob - correction - self.action_scales.log()).sum(-1),
                mean.tanh() * self.action_scales,
            )
        return action, (log_prob - correction).sum(-1), mean.tanh()


class Critic(nn.Module):
    def __init__(self, observations=219, actions=29, hidden=768, atoms=101):
        super().__init__()
        self.networks = nn.ModuleList(
            nn.Sequential(trunk(observations + actions, hidden), nn.Linear(hidden // 4, atoms)) for _ in range(2)
        )
        self.register_buffer("support", torch.linspace(-20, 20, atoms))

    def forward(self, obs, action):
        x = torch.cat((obs, action), -1)
        return torch.stack([network(x) for network in self.networks])

    def values(self, logits):
        return (logits.float().softmax(-1) * self.support).sum(-1)


@torch.compiler.disable
def categorical_projection(probabilities, rewards, bootstrap, gamma, support):
    """C51 projection; equal lower/upper indices retain their full mass.

    Deliberately eager: upstream reports incorrect fused softmax/scatter kernels
    under some torch.compile configurations. Inputs/outputs use float32.
    """
    probabilities = probabilities.float()
    atoms = support.numel()
    spacing = (support[-1] - support[0]) / (atoms - 1)
    target = (rewards[..., None] + gamma * bootstrap[..., None] * support).clamp(support[0], support[-1])
    location = ((target - support[0]) / spacing).clamp(0, atoms - 1)
    lower = location.floor().long()
    upper = location.ceil().long()
    lower_mass = upper - location + (upper == lower)
    upper_mass = location - lower
    result = torch.zeros_like(probabilities)
    result.scatter_add_(-1, lower.expand_as(result), probabilities * lower_mass)
    result.scatter_add_(-1, upper.expand_as(result), probabilities * upper_mass)
    return result


class ExportedPolicy(nn.Module):
    def __init__(self, actor, normalization):
        super().__init__()
        self.actor = actor
        self.normalization = normalization

    def forward(self, observations):
        return self.actor(self.normalization(observations))
