"""Per-trial reporting shared by the batched G16 experiment matrix."""

import torch

from .evaluation import base_motion_metrics, error_metrics


def summarize_trials(trace, commands, active, survival, pushes, dt):
    rows = []
    for i, command in enumerate(commands):
        mask = trace["mask"][:, i : i + 1]
        row = {
            "command": command,
            "survived": bool(active[i]),
            "survival_seconds": float(survival[i]) * dt,
            "push_count": int(pushes[i]),
        }
        row.update(error_metrics(trace["error"][:, i : i + 1], mask))
        row.update(base_motion_metrics(trace["pelvis_world"][:, i : i + 1], mask, dt, command[:2]))
        valid = mask[:, 0]
        if valid.any():
            feet = trace["foot_z"][valid, i]
            row["foot_height_peak_to_peak_m"] = (feet.amax(0) - feet.amin(0)).tolist()
            row["foot_contact_fraction"] = trace["foot_contact"][valid, i].float().mean(0).tolist()
            row["arm_residual_rms_rad"] = trace["arm_residual"][valid, i].square().mean().sqrt().item()
            pose = trace["pelvis_world"][:, i]
            yaw = torch.atan2(pose[:, 1, 0], pose[:, 0, 0])
            delta = yaw[1:] - yaw[:-1]
            rate = torch.atan2(delta.sin(), delta.cos()) / dt
            pair = valid[1:] & valid[:-1]
            row["mean_yaw_rate_rad_s"] = rate[pair].mean().item() if pair.any() else 0.0
        rows.append(row)
    result = error_metrics(trace["error"], trace["mask"])
    result.update(trials=rows, survival_fraction=active.float().mean().item(), horizon_seconds=len(trace["mask"]) * dt)
    return result
