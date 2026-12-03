# SPDX-License-Identifier: Apache-2.0
"""G16 inference adapted from the user-provided Humanoid-Scanner exporter.

Provenance: third_party/g16_sources.json. The exported observation, history,
gait clock, action mapping and gains are preserved. No AGILE runtime imports.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

JOINTS_29 = [
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "waist_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "waist_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "waist_pitch_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
]


CONTROLLED = [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 17, 18]


DEFAULT_POS = [-0.1, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.3, -0.2, -0.2, 0.0, 0.0]


KP = [100.0, 100.0, 100.0, 100.0, 300.0, 100.0, 100.0, 300.0, 200.0, 200.0, 20.0, 20.0, 20.0, 20.0]


KD = [2.5, 2.5, 2.5, 2.5, 5.0, 2.5, 2.5, 5.0, 5.0, 5.0, 0.2, 0.2, 0.1, 0.1]


HISTORY = 5


STATES = [  # (name, per-step dim) in observation order
    ("base_ang_vel_history", 3),
    ("projected_gravity_history", 3),
    ("velocity_commands_history", 3),
    ("controlled_joint_pos_history", 14),
    ("controlled_joint_vel_history", 14),
    ("actions_history", 14),
]


INPUTS = ["root_link_quat_w", "root_ang_vel_b", "velocity_commands", "joint_pos", "joint_vel", "last_actions"] + [
    s for s, _ in STATES
]


OUTPUTS = ["action_joint_pos", "action_joint_pos_kp_gains", "action_joint_pos_kd_gains", "last_actions_out"] + [
    f"{s}_out" for s, _ in STATES
]


def mlp_from_layers(layers: list[tuple[np.ndarray, np.ndarray]]) -> nn.Sequential:
    """layers: (W [out, in], b [out]) per Linear; ELU between them, none after the last."""
    mods = []
    for i, (w, b) in enumerate(layers):
        lin = nn.Linear(w.shape[1], w.shape[0])
        lin.weight.data = torch.tensor(w.copy(), dtype=torch.float32)
        lin.bias.data = torch.tensor(b.copy(), dtype=torch.float32)
        mods.append(lin)
        if i < len(layers) - 1:
            mods.append(nn.ELU())
    return nn.Sequential(*mods)


def layers_from_onnx(path: str) -> list:
    import onnx
    from onnx import numpy_helper

    model = onnx.load(path)
    inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    layers = []
    for node in model.graph.node:
        if node.op_type == "Gemm":
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            w = inits[node.input[1]]
            layers.append((w if attrs.get("transB", 0) else w.T, inits[node.input[2]]))
    return layers


class E2E(nn.Module):
    def __init__(self, actor: nn.Sequential):
        super().__init__()
        self.actor = actor
        self.register_buffer("idx", torch.tensor(CONTROLLED, dtype=torch.long))
        self.register_buffer("default_pos", torch.tensor([DEFAULT_POS]))
        self.register_buffer("kp", torch.tensor([KP]))
        self.register_buffer("kd", torch.tensor([KD]))
        self.register_buffer("gravity", torch.tensor([[0.0, 0.0, -1.0]]))

    def forward(
        self,
        root_link_quat_w,
        root_ang_vel_b,
        velocity_commands,
        joint_pos,
        joint_vel,
        last_actions,
        base_ang_vel_history,
        projected_gravity_history,
        velocity_commands_history,
        controlled_joint_pos_history,
        controlled_joint_vel_history,
        actions_history,
    ):
        q = root_link_quat_w.reshape(-1, 4)
        w, xyz = q[:, :1], q[:, 1:]
        # quat_apply_inverse(q, g) = g - 2w (xyz x g) + 2 xyz x (xyz x g)
        t = 2.0 * torch.cross(xyz, self.gravity.expand_as(xyz), dim=-1)
        gravity_b = self.gravity - w * t + torch.cross(xyz, t, dim=-1)
        new = [
            root_ang_vel_b * 0.2,
            gravity_b,
            velocity_commands,
            joint_pos[:, self.idx] - self.default_pos,
            joint_vel[:, self.idx] * 0.05,
            last_actions,
        ]
        hist_in = [
            base_ang_vel_history,
            projected_gravity_history,
            velocity_commands_history,
            controlled_joint_pos_history,
            controlled_joint_vel_history,
            actions_history,
        ]
        hist_out = [torch.cat([h[:, 1:], n.unsqueeze(1)], dim=1) for h, n in zip(hist_in, new, strict=False)]
        obs = torch.cat([h.reshape(h.shape[0], -1) for h in hist_out], dim=-1)
        raw = self.actor(obs)
        target = torch.clamp(raw * 0.5 + self.default_pos, -10.0, 10.0)
        return (target, self.kp.expand_as(target), self.kd.expand_as(target), raw, *hist_out)


class E2EGait(E2E):
    """E2E plus the open-loop gait clock (Velocity-G1-OrbitGait-v0): phase for this call = the state value,
    advanced by dt / period for the next call, exactly as the env's frac(steps_since_reset * dt / period)."""

    def __init__(self, actor: nn.Sequential, period: float, dt: float = 0.02, gate: float = 0.0):
        super().__init__(actor)
        self.step = dt / period
        self.gate = gate

    def forward(
        self,
        root_link_quat_w,
        root_ang_vel_b,
        velocity_commands,
        joint_pos,
        joint_vel,
        last_actions,
        base_ang_vel_history,
        projected_gravity_history,
        velocity_commands_history,
        controlled_joint_pos_history,
        controlled_joint_vel_history,
        actions_history,
        gait_phase,
        gait_phase_history,
    ):
        q = root_link_quat_w.reshape(-1, 4)
        w, xyz = q[:, :1], q[:, 1:]
        t = 2.0 * torch.cross(xyz, self.gravity.expand_as(xyz), dim=-1)
        gravity_b = self.gravity - w * t + torch.cross(xyz, t, dim=-1)
        state = gait_phase
        if self.gate > 0.0:  # gated clock (gait_observations.py): use the state, then advance it; 0 while standing
            moving = (torch.linalg.vector_norm(velocity_commands, dim=-1, keepdim=True) > self.gate).float()
            gait_phase = gait_phase * moving
        angle = 2.0 * torch.pi * gait_phase
        clock = torch.cat([torch.sin(angle), torch.cos(angle)], dim=-1)
        new = [
            root_ang_vel_b * 0.2,
            gravity_b,
            velocity_commands,
            joint_pos[:, self.idx] - self.default_pos,
            joint_vel[:, self.idx] * 0.05,
            last_actions,
            clock * moving if self.gate > 0.0 else clock,
        ]
        hist_in = [
            base_ang_vel_history,
            projected_gravity_history,
            velocity_commands_history,
            controlled_joint_pos_history,
            controlled_joint_vel_history,
            actions_history,
            gait_phase_history,
        ]
        hist_out = [torch.cat([h[:, 1:], n.unsqueeze(1)], dim=1) for h, n in zip(hist_in, new, strict=False)]
        obs = torch.cat([h.reshape(h.shape[0], -1) for h in hist_out], dim=-1)
        raw = self.actor(obs)
        target = torch.clamp(raw * 0.5 + self.default_pos, -10.0, 10.0)
        phase_out = torch.remainder(state + self.step, 1.0)
        if self.gate > 0.0:
            phase_out = phase_out * moving
        return (
            target,
            self.kp.expand_as(target),
            self.kd.expand_as(target),
            raw,
            *hist_out[:6],
            phase_out,
            hist_out[6],
        )


GAIT_INPUTS = INPUTS + ["gait_phase", "gait_phase_history"]


GAIT_OUTPUTS = OUTPUTS + ["gait_phase_out", "gait_phase_history_out"]


G16_SHA256 = "0e314a90cbacfcfb473c4afdc6539c9ebf725464efbcee96932e9eda8384383b"


class G16Walker:
    """Frozen, batched G16 with explicit per-environment recurrent state.

    Inputs use the export's named joint order and wxyz quaternions. Outputs are
    absolute radians: do not apply another action scale, offset or tanh clip.
    """

    def __init__(self, path, num_envs, device="cpu", dt=0.02):
        if abs(dt - 0.02) > 1e-9:
            raise ValueError("G16 expects a 50 Hz control loop")
        self.sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if self.sha256 != G16_SHA256:
            raise ValueError("This adapter is validated only for the supplied g16 land10 d60 seed45 export")
        self.model = E2EGait(mlp_from_layers(layers_from_onnx(str(path))), period=0.7, dt=dt, gate=0.1)
        self.model.to(device).eval().requires_grad_(False)
        self.num_envs, self.device = num_envs, device
        self.state = {
            "last_actions": torch.zeros(num_envs, 14, device=device),
            **{name: torch.zeros(num_envs, HISTORY, width, device=device) for name, width in STATES},
            "gait_phase": torch.zeros(num_envs, 1, device=device),
            "gait_phase_history": torch.zeros(num_envs, HISTORY, 2, device=device),
        }

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        for value in self.state.values():
            value[ids] = 0

    @torch.no_grad()
    def step(self, quat_wxyz, omega_body, command, joint_pos, joint_vel):
        outputs = self.model(quat_wxyz, omega_body, command, joint_pos, joint_vel, *self.state.values())
        result = dict(zip(GAIT_OUTPUTS, outputs, strict=True))
        self.state = {key: result[f"{key}_out"] for key in self.state}
        return outputs[0]
