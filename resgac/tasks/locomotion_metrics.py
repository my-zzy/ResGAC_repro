"""Measure actual stepping; surviving a trial is not a locomotion pass."""

import math

import torch

from .evaluation import base_motion_metrics

REQUIRED_COMMANDS = (
    (0.0, 0.0, 0.0),
    (0.3, 0.0, 0.0),
    (-0.3, 0.0, 0.0),
    (0.0, 0.3, 0.0),
    (0.0, -0.3, 0.0),
    (0.0, 0.0, 0.3),
    (0.0, 0.0, -0.3),
)


def locomotion_trial(trace, index, command, survived, dt=0.02):
    """Use pose differences and alternating single support, excluding invalid pairs.

    These are local debugging thresholds, not the paper's evaluation protocol.
    The caller must mask all samples at and after the first fall/reset.
    """
    mask = trace["mask"][:, index]
    pose = trace["pelvis_world"][:, index : index + 1]
    motion = base_motion_metrics(pose, mask[:, None], dt, command[:2])
    row = {"command": command, "survived": bool(survived), **motion}
    pair = mask[1:] & mask[:-1]
    if not pair.any():
        return {**row, "passed": False, "reason": "No valid consecutive samples"}
    yaw = torch.atan2(pose[:, 0, 1, 0], pose[:, 0, 0, 0])
    delta = yaw[1:] - yaw[:-1]
    yaw_rate = torch.atan2(delta.sin(), delta.cos()) / dt
    row["mean_yaw_rate_rad_s"] = yaw_rate[pair].mean().item()
    contact = trace["foot_force"][:, index] > 5
    feet = trace["foot_height"][mask, index]
    excursions = feet.amax(0) - feet.amin(0)
    fractions = contact[mask].float().mean(0)
    single = torch.stack((contact[:, 0] & ~contact[:, 1], contact[:, 1] & ~contact[:, 0]), -1)
    single_fractions = single[mask].float().mean(0)
    liftoffs = ((contact[:-1] & ~contact[1:]) & pair[:, None]).sum(0)
    row.update(
        foot_height_peak_to_peak_m=excursions.tolist(),
        foot_contact_fraction=fractions.tolist(),
        single_support_fraction=single_fractions.tolist(),
        foot_liftoff_count=liftoffs.tolist(),
    )
    x, y, turn = command
    speed = math.hypot(x, y)
    stepping = bool(
        (excursions >= 0.02).all()
        and (fractions <= 0.95).all()
        and (single_fractions >= 0.05).all()
        and (liftoffs >= 2).all()
    )
    checks = {"survived": bool(survived)}
    if speed > 0:
        v = motion["mean_base_velocity_body_m_s"]
        along = (x * v[0] + y * v[1]) / speed
        row["velocity_along_command_m_s"] = along
        checks.update(signed_velocity=along >= 0.15, alternating_steps=stepping)
    elif turn:
        checks.update(
            signed_yaw_rate=math.copysign(1, turn) * row["mean_yaw_rate_rad_s"] >= 0.15, alternating_steps=stepping
        )
    else:
        checks["standing_drift"] = math.hypot(*motion["mean_base_velocity_body_m_s"][:2]) < 0.05
    return {**row, "checks": checks, "passed": all(checks.values())}


def locomotion_acceptance(rows):
    by_command = {tuple(round(float(v), 3) for v in row["command"]): row for row in rows}
    missing = [command for command in REQUIRED_COMMANDS if command not in by_command]
    failed = [command for command in REQUIRED_COMMANDS if command in by_command and not by_command[command]["passed"]]
    return {
        "passed": not missing and not failed,
        "missing_commands": missing,
        "failed_commands": failed,
        "scope": "Debugging gate: stand, four translations and two turns; not paper reproduction criteria",
    }
