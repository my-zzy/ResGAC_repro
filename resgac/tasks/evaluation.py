"""Held-out analytic benchmarks and paper-compatible error metrics.

These are new trajectories with the paper's task structure, not the authors'
unreleased reference recordings. No paper score is used as a pass threshold.
"""

import math

import torch

from resgac.controllers.se3 import so3_exp, so3_log


def trajectory(name, time, rest):
    desired = rest.clone()
    p = torch.zeros_like(rest[..., :3, 3])
    rv = torch.zeros_like(p)
    if name == "sweep":
        w = 2 * math.pi * 0.15
        p[..., 0] = 0.06 * math.sin(w * time)
        p[..., 2] = 0.04 * math.sin(0.5 * w * time)
        rv[..., 1] = 0.15 * math.sin(w * time)
    elif name == "setpoint":
        # 25 deterministic, repeatable target intervals, 2 seconds each.
        index = min(24, int(time / 2))
        p[..., 0] = 0.045 * math.sin(index * 2.399963)
        p[..., 2] = 0.035 * math.cos(index * 1.716)
        rv[..., 1] = 0.15 * math.sin(index * 1.2)
    elif name == "infinity":
        u = 2 * math.pi * 0.12 * time
        p[..., 1] = 0.06 * math.sin(u)
        p[..., 2] = 0.04 * math.sin(2 * u)
        rv[..., 0] = 0.10 * math.sin(u)
        rv[..., 2] = 0.10 * math.cos(u)
    elif name == "pick_place":
        # Lift, transport, lower, return: continuous quintic segments.
        vertices = rest.new_tensor([[0, 0, 0], [0, 0, 0.06], [0.07, 0, 0.06], [0.07, 0, -0.03], [0, 0, 0]])
        phase = (time % 8) / 2
        index = min(3, int(phase))
        x = phase - index
        blend = x**3 * (10 - 15 * x + 6 * x * x)
        p[:] = vertices[index] + blend * (vertices[index + 1] - vertices[index])
        rv[..., 1] = 0.10 * math.sin(2 * math.pi * time / 8)
    elif name == "long_reach":
        # Distinct smooth frequencies give a long, non-repeating two-hand path.
        # Offsets remain within the arm training envelope; start at the rest pose.
        position_periods = ((23, 31, 17), (29, 19, 23))
        rotation_periods = ((29, 19, 37), (31, 23, 17))
        for hand in range(2):
            for axis, amplitude in enumerate((0.055, 0.04, 0.04)):
                sign = -1 if hand == 1 and axis == 1 else 1
                p[..., hand, axis] = sign * amplitude * math.sin(2 * math.pi * time / position_periods[hand][axis])
            for axis, amplitude in enumerate((0.12, 0.15, 0.12)):
                rv[..., hand, axis] = amplitude * math.sin(2 * math.pi * time / rotation_periods[hand][axis])
        u = min(1.0, max(0.0, time / 3))
        ramp = u**3 * (10 - 15 * u + 6 * u * u)
        p *= ramp
        rv *= ramp
    elif name == "camera_sweep":
        # A level +X optical axis, with smooth height changes and yaw pans.
        # H0 has an upright Z axis, so this command rejects pelvis roll/pitch.
        u = min(1.0, max(0.0, time / 10))
        blend = u**3 * (10 - 15 * u + 6 * u * u)
        elapsed = max(0.0, time - 10)
        u = min(1.0, elapsed / 4)
        motion = u**3 * (10 - 15 * u + 6 * u * u)
        center = rest.new_tensor(
            [
                0.28 + motion * 0.02 * math.sin(2 * math.pi * elapsed / 29),
                -0.23 + motion * 0.02 * math.sin(2 * math.pi * elapsed / 31),
                0.96 + motion * 0.06 * math.sin(2 * math.pi * elapsed / 18),
            ]
        )
        yaw = motion * 0.30 * math.sin(2 * math.pi * elapsed / 24)
        pitch = motion * 0.035 * math.sin(2 * math.pi * elapsed / 31)
        rotation = so3_exp(rest.new_tensor([0.0, 0.0, yaw])) @ so3_exp(rest.new_tensor([0.0, pitch, 0.0]))
        initial = rest[..., 1, :3, :3]
        desired[..., 1, :3, 3] += blend * (center - rest[..., 1, :3, 3])
        desired[..., 1, :3, :3] = initial @ so3_exp(blend * so3_log(initial.transpose(-1, -2) @ rotation))
        return desired
    elif name != "holding":
        raise ValueError(name)
    desired[..., :3, 3] += p
    desired[..., :3, :3] = rest[..., :3, :3] @ so3_exp(rv)
    return desired


def error_metrics(error, mask):
    """Errors shape [T,N,2,4,4]; mask [T,N], each arm counts as one sample."""
    position = error[..., :3, 3].norm(dim=-1) * 1000
    orientation = so3_log(error[..., :3, :3]).norm(dim=-1) * 180 / math.pi
    selected = mask[..., None].expand_as(position)
    count = selected.sum().item()
    if not count:
        return {
            "samples": 0,
            "position_mm_mean": None,
            "position_mm_std": None,
            "orientation_deg_mean": None,
            "orientation_deg_std": None,
        }
    return {
        "samples": count,
        "position_mm_mean": position[selected].mean().item(),
        "position_mm_std": position[selected].std(unbiased=False).item(),
        "orientation_deg_mean": orientation[selected].mean().item(),
        "orientation_deg_std": orientation[selected].std(unbiased=False).item(),
    }


def roll_pitch(rotation):
    return torch.stack(
        (torch.atan2(rotation[..., 2, 1], rotation[..., 2, 2]), torch.asin((-rotation[..., 2, 0]).clamp(-1, 1))), -1
    )


def holding_pose_mae(eef_world, initial_command_world, mask):
    """World roll/pitch/z MAE against the commanded pose at the start of holding.

    The robot's reset pose can differ from the command and is not a reference.
    Only complete surviving trials and their valid samples contribute.
    """
    selected = mask & mask[-1][None]
    if not selected.any():
        return None
    angles = roll_pitch(eef_world[..., :3, :3]) - roll_pitch(initial_command_world[..., :3, :3])[None]
    angles = torch.atan2(angles.sin(), angles.cos())
    height = eef_world[..., 2:3, 3] - initial_command_world[None, ..., 2:3, 3]
    error = torch.cat((angles, height), -1).abs()
    units = error.new_tensor([180 / math.pi, 180 / math.pi, 1000.0])
    return (error[selected].mean((0, 1)) * units).tolist()


def base_motion_metrics(pelvis_world, mask, dt=0.02, command_xy=None):
    """Finite-difference locomotion diagnostics; exclude warmup/reset transitions."""
    selected = mask[1:] & mask[:-1]
    if not selected.any():
        return {
            "base_motion_samples": 0,
            "mean_base_velocity_body_m_s": None,
            "mean_base_planar_speed_m_s": None,
            "mean_planar_velocity_error_m_s": None,
        }
    delta = pelvis_world[1:, :, :3, 3] - pelvis_world[:-1, :, :3, 3]
    local = (pelvis_world[:-1, :, :3, :3].transpose(-1, -2) @ (delta / dt)[..., None]).squeeze(-1)
    valid = local[selected]
    result = {
        "base_motion_samples": selected.sum().item(),
        "mean_base_velocity_body_m_s": valid.mean(0).tolist(),
        "mean_base_planar_speed_m_s": valid[:, :2].norm(dim=-1).mean().item(),
    }
    if command_xy is not None:
        command = torch.as_tensor(command_xy, dtype=local.dtype, device=local.device)
        result["mean_planar_velocity_error_m_s"] = (valid[:, :2] - command).norm(dim=-1).mean().item()
    return result


class ReferenceCompensator:
    """Optional causal second-order inverse-reference approximation on SE(3).

    Gains are user-specified: the paper does not publish fitted omega_n/zeta.
    No compensation is applied when natural_frequency is None.
    """

    def __init__(self, dt=0.02, natural_frequency=None, damping_ratio=1.0):
        if natural_frequency is not None and natural_frequency <= 0:
            raise ValueError("Natural frequency must be positive in rad/s")
        self.dt, self.wn, self.zeta = dt, natural_frequency, damping_ratio
        self.previous = self.previous_velocity = None

    def __call__(self, desired):
        if self.wn is None:
            return desired
        if self.previous is None:
            self.previous = desired.clone()
            self.previous_velocity = torch.zeros(*desired.shape[:-2], 6, device=desired.device)
            return desired
        linear = (desired[..., :3, 3] - self.previous[..., :3, 3]) / self.dt
        angular = so3_log(self.previous[..., :3, :3].transpose(-1, -2) @ desired[..., :3, :3]) / self.dt
        velocity = torch.cat((linear, angular), -1)
        acceleration = (velocity - self.previous_velocity) / self.dt
        correction = 2 * self.zeta / self.wn * velocity + acceleration / self.wn**2
        result = desired.clone()
        result[..., :3, 3] += correction[..., :3]
        result[..., :3, :3] = desired[..., :3, :3] @ so3_exp(correction[..., 3:])
        self.previous, self.previous_velocity = desired.clone(), velocity
        return result


def locomotion_pd(pelvis_world, velocity_world, target_xy, target_yaw, kp=1.5, kd=0.3, limit=0.7):
    yaw = torch.atan2(pelvis_world[:, 1, 0], pelvis_world[:, 0, 0])
    world = kp * (target_xy - pelvis_world[:, :2, 3]) - kd * velocity_world[:, :2]
    command = torch.zeros(len(yaw), 3, device=yaw.device)
    command[:, 0] = yaw.cos() * world[:, 0] + yaw.sin() * world[:, 1]
    command[:, 1] = -yaw.sin() * world[:, 0] + yaw.cos() * world[:, 1]
    yaw_error = torch.atan2((target_yaw - yaw).sin(), (target_yaw - yaw).cos())
    command[:, 2] = kp * yaw_error - kd * velocity_world[:, 5]
    return command.clamp(-limit, limit)
