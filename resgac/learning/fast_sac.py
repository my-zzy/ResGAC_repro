# SPDX-License-Identifier: Apache-2.0
# FastSAC conventions adapted from amazon-far/holosoma (Apache-2.0).
# Modified into a standalone agent with ResGAC symmetry, terminal-state replay,
# explicit checkpoint contracts, and no Holosoma or AGILE runtime imports.
"""Asymmetric twin distributional SAC with sagittal augmentation/regularization."""

import copy
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from resgac.tasks.observations import ObservationReflection, action_size, mirror_actions, observation_size

from .networks import Actor, Critic, ExportedPolicy, RunningNormalization, categorical_projection


@dataclass
class SACConfig:
    method: str = "resgac"
    gamma: float = 0.97
    tau: float = 0.125
    learning_rate: float = 3e-4
    batch_size: int = 8192
    buffer_steps: int = 1024
    updates: int = 8
    policy_delay: int = 4
    learning_starts: int = 10
    weight_decay: float = 0.001
    initial_alpha: float = 0.001
    target_entropy_ratio: float = 0.0
    actor_symmetry: float = 5.0
    critic_symmetry: float = 0.5
    mixed_precision: bool = True
    compile: bool = True
    symmetry_augmentation: bool = True
    action_scales: list[float] | None = None
    optimizer_beta2: float = 0.999


class FastSAC:
    def __init__(self, cfg: SACConfig, device="cuda:0"):
        self.cfg, self.device = cfg, device
        self.actor_dim = observation_size(cfg.method)
        self.critic_dim = observation_size(cfg.method, True)
        self.action_dim = action_size(cfg.method)
        self.actor = Actor(self.actor_dim, self.action_dim, action_scales=cfg.action_scales).to(device)
        self.critic = Critic(self.critic_dim, self.action_dim).to(device)
        self.target = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_norm = RunningNormalization(self.actor_dim).to(device)
        self.critic_norm = RunningNormalization(self.critic_dim).to(device)
        self.actor_mirror = ObservationReflection(cfg.method, device=device)
        self.critic_mirror = ObservationReflection(cfg.method, critic=True, device=device)
        self.log_alpha = torch.tensor(math.log(cfg.initial_alpha), device=device, requires_grad=True)
        self.actor_optimizer = torch.optim.AdamW(
            self.actor.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            betas=(0.9, cfg.optimizer_beta2),
        )
        self.critic_optimizer = torch.optim.AdamW(
            self.critic.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            betas=(0.9, cfg.optimizer_beta2),
        )
        self.alpha_optimizer = torch.optim.Adam(
            [self.log_alpha], lr=cfg.learning_rate, betas=(0.9, cfg.optimizer_beta2)
        )
        self.update_count = 0
        self._critic_call = self.critic
        self._target_call = self.target
        self._sample = self.actor.sample
        self._mean = self.actor.forward
        if cfg.compile:
            # Compile tensor-heavy forward/backward graphs without CUDA graph
            # lifetime constraints across simulator and optimizer calls.
            options = {"triton.cudagraphs": False}
            self._critic_call = torch.compile(self.critic, options=options)
            self._target_call = torch.compile(self.target, options=options)
            self._sample = torch.compile(self.actor.sample, options=options)
            self._mean = torch.compile(self.actor.forward, options=options)

    def amp(self):
        enabled = self.cfg.mixed_precision and str(self.device).startswith("cuda")
        return torch.autocast(
            "cuda" if str(self.device).startswith("cuda") else "cpu", dtype=torch.bfloat16, enabled=enabled
        )

    @torch.no_grad()
    def act(self, observation, deterministic=False):
        # Eager rollout avoids compiling a second batch shape for 4096 envs.
        with self.amp():
            normalized = self.actor_norm(observation)
            if deterministic:
                mean = self.actor(normalized).float()
                return mean, mean
            action, _, mean = self.actor.sample(normalized)
            return action.float(), mean.float()

    def prepare(self, batch):
        mirrored = {}
        for key, value in batch.items():
            if not self.cfg.symmetry_augmentation:
                mirrored[key] = value
                continue
            if key in ("obs", "next_obs"):
                mirror = self.actor_mirror(value)
            elif key in ("critic", "next_critic"):
                mirror = self.critic_mirror(value)
            elif key == "action":
                mirror = mirror_actions(value)
            else:
                mirror = value
            mirrored[key] = torch.cat((value, mirror), 0)
        # Normalize only after reflection, using the same running statistics.
        self.actor_norm.update(torch.cat((mirrored["obs"], mirrored["next_obs"])))
        self.critic_norm.update(torch.cat((mirrored["critic"], mirrored["next_critic"])))
        for key in ("obs", "next_obs"):
            mirrored[key] = self.actor_norm(mirrored[key])
        for key in ("critic", "next_critic"):
            mirrored[key] = self.critic_norm(mirrored[key])
        return mirrored

    def update(self, batch):
        cfg = self.cfg
        batch = self.prepare(batch)
        half = batch["action"].shape[0] // 2
        reward = batch["reward"].squeeze(-1)
        bootstrap = batch["bootstrap"].squeeze(-1)
        with self.amp():
            with torch.no_grad():
                next_action, next_logp, _ = self._sample(batch["next_obs"])
                next_logits = self._target_call(batch["next_critic"], next_action)
                target = categorical_projection(
                    next_logits.float().softmax(-1),
                    reward - cfg.gamma * bootstrap * self.log_alpha.exp() * next_logp.float(),
                    bootstrap,
                    cfg.gamma,
                    self.target.support,
                )
            logits = self._critic_call(batch["critic"], batch["action"])
            q_values = self.critic.values(logits)
            symmetry_q = (
                F.mse_loss(q_values[:, half:], q_values[:, :half])
                if cfg.symmetry_augmentation
                else q_values.new_zeros(())
            )
            critic_loss = -(target * logits.float().log_softmax(-1)).sum(-1).mean(-1).sum()
            critic_loss += cfg.critic_symmetry * symmetry_q
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()
        target_entropy = -self.action_dim * cfg.target_entropy_ratio
        alpha_loss = (-self.log_alpha.exp() * (next_logp.detach().float() + target_entropy)).mean()
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()
        self.update_count += 1
        metrics = {
            "critic_loss": critic_loss.detach(),
            "critic_symmetry": symmetry_q.detach(),
            "alpha": self.log_alpha.exp().detach(),
            "target_q_mean": (target * self.target.support).sum(-1).mean(),
            "target_edge_mass": (target[..., 0] + target[..., -1]).mean(),
        }
        if self.update_count % cfg.policy_delay == 0:
            self.critic.requires_grad_(False)
            with self.amp():
                action, logp, _ = self._sample(batch["obs"])
                value = self.critic.values(self._critic_call(batch["critic"], action)).mean(0)
                mean = self._mean(batch["obs"])
                symmetry_actor = (
                    F.mse_loss(mean[half:].float(), mirror_actions(mean[:half].float()))
                    if cfg.symmetry_augmentation
                    else mean.new_zeros(())
                )
                actor_loss = (
                    self.log_alpha.exp().detach() * logp.float() - value
                ).mean() + cfg.actor_symmetry * symmetry_actor
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimizer.step()
            self.critic.requires_grad_(True)
            metrics.update(
                actor_loss=actor_loss.detach(), actor_symmetry=symmetry_actor.detach(), entropy=-logp.detach().mean()
            )
        with torch.no_grad():
            for target_parameter, parameter in zip(self.target.parameters(), self.critic.parameters(), strict=True):
                target_parameter.lerp_(parameter, cfg.tau)
        return metrics

    def save(self, path, metadata=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "format": 1,
            "config": asdict(self.cfg),
            "metadata": metadata or {},
            "updates": self.update_count,
            "log_alpha": self.log_alpha.detach(),
            "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }
        for key in (
            "actor",
            "critic",
            "target",
            "actor_norm",
            "critic_norm",
            "actor_optimizer",
            "critic_optimizer",
            "alpha_optimizer",
        ):
            checkpoint[key] = getattr(self, key).state_dict()
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(path)

    def load(self, path, *, optimizers=True):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        if checkpoint["format"] != 1 or checkpoint["config"]["method"] != self.cfg.method:
            raise ValueError("Incompatible checkpoint format or method")
        stored_scales = checkpoint["config"].get("action_scales") or [1.0] * self.action_dim
        configured_scales = self.cfg.action_scales or [1.0] * self.action_dim
        if stored_scales != configured_scales:
            raise ValueError("Checkpoint and actor action scales differ")
        if optimizers and checkpoint["config"].get("optimizer_beta2", 0.999) != self.cfg.optimizer_beta2:
            raise ValueError("Checkpoint and configured optimizer beta2 differ")
        for key in ("actor", "critic", "target", "actor_norm", "critic_norm"):
            getattr(self, key).load_state_dict(checkpoint[key])
        if optimizers:
            for key in ("actor_optimizer", "critic_optimizer", "alpha_optimizer"):
                getattr(self, key).load_state_dict(checkpoint[key])
            torch.set_rng_state(checkpoint["rng_cpu"].cpu())
            if str(self.device).startswith("cuda") and len(checkpoint["rng_cuda"]) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["rng_cuda"]])
        with torch.no_grad():
            self.log_alpha.copy_(checkpoint["log_alpha"])
        self.update_count = checkpoint["updates"]
        return checkpoint["metadata"]

    def export(self, path):
        module = ExportedPolicy(copy.deepcopy(self.actor).cpu().eval(), copy.deepcopy(self.actor_norm).cpu().eval())
        example = torch.zeros(1, self.actor_dim)
        traced = torch.jit.trace(module, example)
        traced.save(str(path))
        return traced
