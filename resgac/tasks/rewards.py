"""Published final reward terms. Inputs are physical, noise-free simulator state."""

import math

import torch
from torch import Tensor


def swing_height(phase: Tensor) -> Tensor:
    x = (phase + torch.pi) / (2 * torch.pi)
    t = torch.where(x <= 0.5, 2 * x, 2 * x - 1).clamp(0, 1)
    b = 3 * t.square() - 2 * t.pow(3)
    return 0.09 * torch.where(x <= 0.5, b, 1 - b)


def compute_rewards(s: dict[str, Tensor], p: dict, method="resgac") -> dict[str, Tensor]:
    """Return weighted rates; the environment multiplies the sum by control dt.

    Holosoma's RewardManager scales weights by dt, including termination. This
    keeps normal discounted returns within FastSAC's [-20,20] atom support.
    """
    pos = s["error"][..., :3, 3]
    exponent = pos.square().sum(-1).mean(-1) / p["position_sigma"]
    if p["position_l1"]:
        exponent += pos.abs().sum(-1).mean(-1) / (math.sqrt(3) * p["position_l1"])
    rotation_error = 3 - s["error"][..., :3, :3].diagonal(dim1=-2, dim2=-1).sum(-1)
    command, velocity, omega = s["command"], s["velocity"], s["omega"]
    cmd_speed = command[:, :2].norm(dim=-1)
    lateral = (command[:, 0] * velocity[:, 1] - command[:, 1] * velocity[:, 0]) / cmd_speed.clamp_min(1e-6)
    yaw_average, lateral_average = s["gait_penalty_average"].unbind(-1)
    rate = s["raw"] - s["previous_raw"]
    acceleration = s["mean"] - 2 * s["previous_mean"] + s["previous_previous_mean"]
    residual = s["processed"][:, 15:].square().sum(-1)
    if method == "e2e":
        weights = s["raw"].new_tensor([1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5] * 2)
        residual = (s["raw"][:, 15:].square() * weights).sum(-1)
    pose_weights = s["q"].new_tensor([0.01, 1.0, 5.0, 0.01, 5.0, 5.0] * 2 + [50.0] * 3 + [0.0] * 14)
    proximity = (s["foot_separation_lateral"].abs() < 0.15).float()
    active_touchdown = (s["foot_force"] < 5) & (s["foot_height"] < 0.05) & (cmd_speed[:, None] > 0.03)
    r = {
        "eef_position": 4 * (-exponent).exp(),
        "eef_rotation": p["rotation_weight"] * (-rotation_error.mean(-1) / p["rotation_sigma"]).exp(),
        "linear_velocity": 2 * (-(command[:, :2] - velocity[:, :2]).square().sum(-1) / p["velocity_sigma"]).exp(),
        "angular_velocity": 1.5 * (-(command[:, 2] - omega[:, 2]).square() / p.get("yaw_velocity_sigma", 0.25)).exp(),
        "swing_foot": 5 * (-(s["foot_height"] - s["foot_reference"]).square().sum(-1) / 0.008).exp(),
        "pelvis_orientation": (-s["gravity"][:, :2].square().sum(-1) / 0.04).exp(),
        "torso_orientation": (-s["torso_gravity"][:, :2].square().sum(-1) / 0.04).exp(),
        "base_height": (-(100 * s["height_error"]).square() / 3).exp(),
        "arm_residual": p["residual_weight"] * residual,
        "eef_twist": p["twist_weight"] * s["twist"].square().sum((-1, -2)),
        "arm_action_rate": -0.5 * rate[:, 15:].square().sum(-1),
        "other_action_rate": p.get("other_action_rate_weight", -1.0) * rate[:, :15].square().sum(-1),
        "arm_mean_acceleration": -0.1 * acceleration[:, 15:].square().sum(-1),
        "other_mean_acceleration": p.get("other_mean_acceleration_weight", -0.1)
        * acceleration[:, :15].square().sum(-1),
        "arm_velocity": p["arm_velocity_weight"] * s["qd"][:, 15:].square().sum(-1),
        "pose": p["pose_weight"] * (pose_weights * (s["q"] - s["default_q"]).square()).sum(-1),
        "joint_limit": -(
            (s["soft_limits"][..., 0] - s["q"]).clamp_min(0) + (s["q"] - s["soft_limits"][..., 1]).clamp_min(0)
        ).sum(-1),
        "foot_proximity": -10 * proximity,
        "foot_orientation": -5 * s["foot_gravity"][..., :2].norm(dim=-1).sum(-1),
        "heading_drift": -10
        * ((cmd_speed > 0.05) & (command[:, 2].abs() < 0.03))
        * (yaw_average.square() + 0.15 * omega[:, 2].square()),
        "lateral_drift": -2 * (cmd_speed > 0.03) * (lateral_average.square() + 0.15 * lateral.square()),
        "turn_drift": -2.5 * ((cmd_speed < 0.03) & (command[:, 2].abs() > 0.1)) * velocity[:, :2].square().sum(-1),
        "standing_yaw": -2.5 * ((cmd_speed < 0.03) & (command[:, 2].abs() < 0.03)) * omega[:, 2].square(),
        "foot_impact": -2 * ((s["foot_peak_force"] - 400).clamp_min(0) / 400).square().sum(-1),
        "pre_touchdown": -2 * (active_touchdown * (-s["foot_vertical_velocity"] - 0.15).clamp_min(0).square()).sum(-1),
        "alive": torch.full_like(cmd_speed, 10.0),
        "termination": -200 * s["failed"].float(),
    }
    if method == "e2e":
        r["pre_touchdown"] *= 0
    return r
