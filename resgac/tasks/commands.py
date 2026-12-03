"""Reproducible FK-sampled task trajectories (original trajectory data unavailable)."""

import torch

from resgac.controllers.se3 import so3_exp, so3_log
from resgac.tasks.command_profiles import sample_velocity_commands


class Commands:
    def __init__(
        self,
        fixed_pose,
        workspace,
        stage,
        *,
        dt=0.02,
        gait_period=1.0,
        randomize_phase=True,
        command_profile="baseline",
    ):
        self.fixed = fixed_pose.clone()
        self.workspace = workspace
        self.stage = stage
        self.dt, self.gait_period = dt, gait_period
        self.randomize_phase = randomize_phase
        self.command_profile = command_profile
        self.n, self.device = fixed_pose.shape[0], fixed_pose.device
        self.desired = fixed_pose.clone()
        self.start = fixed_pose.clone()
        self.end = fixed_pose.clone()
        self.rotation_delta = torch.zeros(self.n, 2, 3, device=self.device)
        self.velocity = torch.zeros(self.n, 3, device=self.device)
        self.height = torch.full((self.n, 1), 0.73, device=self.device)
        self.phase = torch.zeros(self.n, 2, device=self.device)
        self.phase_clock = torch.zeros_like(self.phase)
        self.elapsed = torch.zeros(self.n, device=self.device)
        self.duration = torch.ones(self.n, device=self.device) * 4
        self.average = torch.zeros(self.n, 2, device=self.device)
        self.previous_average = torch.zeros_like(self.average)
        self.count = torch.zeros(self.n, 1, device=self.device)
        self.enabled = True

    def reset(self, ids, parameters):
        self.desired[ids] = self.fixed[ids]
        self.start[ids] = self.fixed[ids]
        self.end[ids] = self.fixed[ids]
        self.elapsed[ids] = 0
        first = (
            (2 * torch.rand(len(ids), device=self.device) - 1) * torch.pi
            if self.randomize_phase
            else torch.zeros(len(ids), device=self.device)
        )
        self.phase_clock[ids, 0] = first
        self.phase_clock[ids, 1] = (first + 2 * torch.pi) % (2 * torch.pi) - torch.pi
        self.average[ids] = self.previous_average[ids] = 0
        self.count[ids] = 0
        self.resample(ids, parameters)

    def resample(self, ids, p):
        n = len(ids)
        v = sample_velocity_commands(n, p, self.velocity, self.command_profile)
        self.velocity[ids] = v
        self.phase[ids] = torch.where(v.norm(dim=-1, keepdim=True) > 0.03, self.phase_clock[ids], torch.pi)
        self.height[ids, 0] = p["height"][0] + torch.rand(n, device=self.device) * (p["height"][1] - p["height"][0])
        self.start[ids] = self.desired[ids]
        if p["trajectory"]:
            if self.workspace is None:
                raise ValueError("Trajectory stages require a generated FK workspace")
            bank = self.workspace
            index = torch.randint(bank.shape[0], (n,), device=self.device)
            target = bank[index].clone()
            # The unpublished bound-weight semantics are interpreted as an
            # interpolation fraction from the rest pose to feasible FK endpoints.
            weight = p["bound_weight"]
            rest = self.fixed[ids]
            target[..., :3, 3] = rest[..., :3, 3] + weight * (target[..., :3, 3] - rest[..., :3, 3])
            delta = so3_log(rest[..., :3, :3].transpose(-1, -2) @ target[..., :3, :3])
            target[..., :3, :3] = rest[..., :3, :3] @ so3_exp(weight * delta)
            self.end[ids] = target
        else:
            self.end[ids] = self.fixed[ids]
        self.rotation_delta[ids] = so3_log(self.start[ids, :, :3, :3].transpose(-1, -2) @ self.end[ids, :, :3, :3])
        self.elapsed[ids] = 0
        # Chosen reproduction parameter, not a published duration range.
        self.duration[ids] = 3 + 3 * torch.rand(n, device=self.device)

    def update_gait_average(self, velocity, omega):
        moving = self.velocity.norm(dim=-1) > 0.03
        next_phase = self.phase[:, 0] + 2 * torch.pi * self.dt / self.gait_period
        crossing = moving & (self.phase[:, 0] < 0) & (next_phase >= 0)
        self.previous_average[crossing] = self.average[crossing]
        self.count[crossing] = 0
        self.average[crossing] = 0
        speed = self.velocity[:, :2].norm(dim=-1).clamp_min(1e-6)
        lateral = (self.velocity[:, 0] * velocity[:, 1] - self.velocity[:, 1] * velocity[:, 0]) / speed
        sample = torch.stack((omega[:, 2], lateral), -1)
        self.count += moving[:, None]
        self.average += moving[:, None] * (sample - self.average) / self.count.clamp_min(1)

    @property
    def penalty_average(self):
        return torch.where(self.count < 5, self.previous_average, self.average)

    @property
    def gait_state(self):
        return torch.cat((self.average, self.previous_average, self.count / 50), -1)

    def advance(self, p):
        moving = self.velocity.norm(dim=-1) > 0.03
        self.phase_clock = (self.phase_clock + (2 * torch.pi * self.dt / self.gait_period) + torch.pi) % (
            2 * torch.pi
        ) - torch.pi
        # Holosoma uses a continuously advancing clock and a common standing
        # phase of pi, rather than freezing each foot at its last walking phase.
        self.phase = torch.where(moving[:, None], self.phase_clock, torch.pi)
        if not self.enabled:
            return
        self.elapsed += self.dt
        t = (self.elapsed / self.duration).clamp(0, 1)
        blend = t.pow(3) * (10 - 15 * t + 6 * t.square())
        self.desired[..., :3, 3] = self.start[..., :3, 3] + blend[:, None, None] * (
            self.end[..., :3, 3] - self.start[..., :3, 3]
        )
        self.desired[..., :3, :3] = self.start[..., :3, :3] @ so3_exp(blend[:, None, None] * self.rotation_delta)
        ids = (self.elapsed >= self.duration).nonzero().flatten()
        if len(ids):
            self.resample(ids, p)
