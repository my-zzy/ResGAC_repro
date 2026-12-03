"""Explicit task deviations for learning arms around a frozen G16 walker."""

import torch

from resgac.assets.joints import ACTION_JOINTS
from resgac.controllers.g16 import CONTROLLED, JOINTS_29
from resgac.controllers.se3 import so3_exp, so3_log
from resgac.tasks.commands import Commands
from resgac.tasks.curriculum import STAGES

LOWER_INDICES = tuple(ACTION_JOINTS.index(JOINTS_29[i]) for i in CONTROLLED)
REWARD_TERMS = (
    "eef_position",
    "eef_rotation",
    "linear_velocity",
    "angular_velocity",
    "arm_residual",
    "eef_twist",
    "arm_action_rate",
    "arm_mean_acceleration",
    "arm_velocity",
    "joint_limit",
    "alive",
    "termination",
)


def parameters():
    p = STAGES["E"].parameters()
    p.update(
        name="g16_residual",
        velocity=(0.3, 0.3, 0.3),
        height=(0.72, 0.72),
        initial_scale=(1.0, 1.0),
        stand_probability=0.25,
        turn_probability=0.10,
        # Use precision kernels from E, but small procedural targets around the
        # settled G16 posture. Pelvis height is not a controllable task variable.
        trajectory=True,
        bound_weight=1.0,
    )
    return p


def compose_g16_targets(default, lower, nominal, arm_action, residual_scale=0.25):
    """Keep G16's physical targets intact; add bounded residuals only to arms."""
    if arm_action.shape[-1] != 14 or lower.shape[-1] != 14:
        raise ValueError("Expected 14 arm residuals and 14 G16 targets")
    if not 0 < residual_scale <= 0.75:
        raise ValueError("Residual scale must be in (0, 0.75] radians")
    targets = default.clone()
    targets[..., list(LOWER_INDICES)] = lower
    offset = residual_scale * arm_action.clamp(-1, 1)
    targets[..., 15:] = nominal + offset
    processed = torch.zeros_like(default)
    processed[..., :15] = targets[..., :15]
    # Match the existing reward/history convention: residual radians / 0.25.
    processed[..., 15:] = offset / 0.25
    return targets, processed


class G16Commands(Commands):
    """Smooth, independent hand targets; no dependency on the old FK dataset."""

    def resample(self, ids, p):
        # Reuse velocity/height sampling and duration bookkeeping without the
        # original task's workspace requirement, then replace arm endpoints.
        super().resample(ids, {**p, "trajectory": False})
        n = len(ids)
        target = self.fixed[ids].clone()
        radius = target.new_tensor([0.06, 0.04, 0.04])
        target[..., :3, 3] += (2 * torch.rand(n, 2, 3, device=self.device) - 1) * radius
        rotation = (2 * torch.rand(n, 2, 3, device=self.device) - 1) * 0.15
        target[..., :3, :3] = target[..., :3, :3] @ so3_exp(rotation)
        self.end[ids] = target
        self.rotation_delta[ids] = so3_log(self.start[ids, :, :3, :3].transpose(-1, -2) @ target[..., :3, :3])


def compare_results(nominal, residual):
    """Pilot checks fixed before evaluating learned checkpoints, not paper criteria.

    A smaller hand error cannot compensate for losing survival or walking.
    """
    checks = {
        "all_trials_survive": nominal["survival_fraction"] == residual["survival_fraction"] == 1.0,
        "hand_position_improves_at_least_5_percent": (
            nominal["position_mm_mean"] is not None
            and residual["position_mm_mean"] is not None
            and residual["position_mm_mean"] <= 0.95 * nominal["position_mm_mean"]
        ),
        "orientation_within_0_25_degrees_of_nominal": (
            nominal["orientation_deg_mean"] is not None
            and residual["orientation_deg_mean"] is not None
            and residual["orientation_deg_mean"] <= nominal["orientation_deg_mean"] + 0.25
        ),
        "command_motion_retains_at_least_90_percent": True,
        "moving_trials_have_foot_liftoff": True,
    }
    if len(nominal["trials"]) != len(residual["trials"]):
        raise ValueError("Paired evaluations must have the same trials")
    for a, b in zip(nominal["trials"], residual["trials"], strict=True):
        if a["command"] != b["command"]:
            raise ValueError("Paired trials must have the same commands")
        x, y, yaw = a["command"]
        speed = (x * x + y * y) ** 0.5
        if speed > 0.1:
            va, vb = a["mean_base_velocity_body_m_s"], b["mean_base_velocity_body_m_s"]
            if va is None or vb is None:
                checks["command_motion_retains_at_least_90_percent"] = False
            else:
                ma, mb = (x * va[0] + y * va[1]) / speed, (x * vb[0] + y * vb[1]) / speed
                checks["command_motion_retains_at_least_90_percent"] &= ma > 0.05 and mb >= 0.9 * ma
        if abs(yaw) > 0.1:
            ma, mb = a.get("mean_yaw_rate_rad_s", 0) * yaw, b.get("mean_yaw_rate_rad_s", 0) * yaw
            checks["command_motion_retains_at_least_90_percent"] &= ma > 0.01 and mb >= 0.9 * ma
        if speed > 0.1 or abs(yaw) > 0.1:
            for row in (a, b):
                checks["moving_trials_have_foot_liftoff"] &= (
                    max(row.get("foot_contact_fraction", [1, 1])) < 0.95
                    and min(row.get("foot_height_peak_to_peak_m", [0, 0])) > 0.02
                )
    return {"passed": all(checks.values()), "checks": checks}
