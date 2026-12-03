#!/usr/bin/env python3
"""Compare frozen-controller traces and reward scales; no training or policy edits."""

import hashlib
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from resgac.assets.joints import ACTION_JOINTS
from resgac.tasks.evaluation import base_motion_metrics, roll_pitch

ROOT = Path("outputs/walking_quality")
COMMON_JOINTS = list(range(12)) + [13, 14]


def avg(value):
    return float(value.mean()) if value.numel() else None


def analyze(name):
    path = ROOT / f"{name}.json"
    report = json.loads(path.read_text())
    trace = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
    extra = torch.load(path.with_suffix(".quality.pt"), map_location="cpu", weights_only=True)
    rows = []
    for i, trial in enumerate(report["trials"]):
        command = trial["command"]
        mask = trace["mask"][:, i]
        pair = mask[1:] & mask[:-1]
        triple = pair[1:] & pair[:-1]
        pose = trace["pelvis_world"][:, i]
        motion = base_motion_metrics(pose[:, None], mask[:, None], 0.02, command[:2])
        yaw = torch.atan2(pose[:, 1, 0], pose[:, 0, 0])
        dyaw = yaw[1:] - yaw[:-1]
        contact = extra["foot_force_world"][:, i, :, 2] > 5
        foot_height = extra["foot_point_world"][:, i, :, 2]
        slip = extra["foot_point_velocity_world"][:, i, :, :2].norm(dim=-1)
        target = extra["joint_target"][:, i, COMMON_JOINTS]
        rate_sq = target.diff(dim=0).square().sum(-1)[pair]
        acceleration_sq = target.diff(n=2, dim=0).square().sum(-1)[triple]
        velocity = extra["velocity_body"][mask, i, :2]
        cmd = velocity.new_tensor(command[:2])
        squared_error = (velocity - cmd).square().sum(-1)
        centered_error = (velocity - velocity.mean(0)).square().sum(-1)
        heights, durations, landing = [], [], []
        for foot in range(2):
            start = None
            for tick in range(1, len(mask)):
                if not pair[tick - 1]:
                    start = None
                    continue
                if contact[tick - 1, foot] and not contact[tick, foot]:
                    start = tick
                if not contact[tick - 1, foot] and contact[tick, foot] and start is not None:
                    heights.append(float(foot_height[start:tick, foot].max()))
                    durations.append((tick - start) * 0.02)
                    landing.append(max(0.0, -float(extra["foot_point_velocity_world"][tick - 1, i, foot, 2])))
                    start = None
        torque_ratio = extra["reported_applied_torque"][mask, i, :15].abs() / extra["joint_effort_limit"][mask, i, :15]
        row = {
            "command": command,
            "survived": trial["survived"],
            **motion,
            "yaw_rate_rad_s": avg(torch.atan2(dyaw.sin(), dyaw.cos())[pair] / 0.02),
            "double_support_fraction": avg(contact[mask].all(-1).float()),
            "flight_fraction": avg((~contact[mask].any(-1)).float()),
            "contact_fraction": contact[mask].float().mean(0).tolist(),
            "foot_liftoffs": ((contact[:-1] & ~contact[1:]) & pair[:, None]).sum(0).tolist(),
            "swing_apex_median_m": float(np.median(heights)) if heights else None,
            "swing_duration_median_s": float(np.median(durations)) if durations else None,
            "precontact_downward_speed_median_m_s": float(np.median(landing)) if landing else None,
            "stance_point_speed_proxy_m_s": avg(slip[mask][contact[mask]]),
            "pelvis_height_mean_m": avg(pose[mask, 2, 3]),
            "pelvis_height_std_m": float(pose[mask, 2, 3].std(unbiased=False)),
            "pelvis_roll_pitch_rms_deg": float(roll_pitch(pose[mask, :3, :3]).square().mean().sqrt() * 180 / math.pi),
            "target_delta_squared_mean_rad2": avg(rate_sq),
            "target_second_difference_squared_mean_rad2": avg(acceleration_sq),
            "common_joint_target_rate_cost_stage_c": -16 * avg(rate_sq),
            "common_joint_target_rate_cost_g16_family": -avg(rate_sq),
            "reported_torque_limit_fraction": avg((torque_ratio >= 0.95).float()),
            "reported_torque_ratio_max": float(torque_ratio.max()),
            "joint_means_rad": extra["joint_position"][mask, i, :15].mean(0).tolist(),
            "velocity_rewards": {
                "stage_c": avg(2 * (-squared_error / 0.25).exp()),
                "g16_family": avg(5 * (-squared_error / 0.04).exp()),
                "stage_c_mean_bias_removed": avg(2 * (-centered_error / 0.25).exp()),
                "g16_family_mean_bias_removed": avg(5 * (-centered_error / 0.04).exp()),
            },
        }
        if name == "stage_c":
            row["actual_reward_terms"] = trial["mean_reward_terms"]
            row["stance_reference_above_2cm_fraction"] = avg(
                (trace["foot_reference"][mask, i][contact[mask]] > 0.02).float()
            )
        rows.append(row)
    return rows, trace, extra


def main():
    results, traces, extras = {}, {}, {}
    for name in ("stage_c", "g16"):
        results[name], traces[name], extras[name] = analyze(name)
        for row in results[name]:
            row["velocity_plus_target_rate"] = {
                "stage_c_weights": row["velocity_rewards"]["stage_c"] + row["common_joint_target_rate_cost_stage_c"],
                "g16_family_weights": row["velocity_rewards"]["g16_family"]
                + row["common_joint_target_rate_cost_g16_family"],
            }
    cp_path = Path("outputs/stage_c_investigation/joint_range_contact_point/stage_C.pt")
    cp = torch.load(cp_path, map_location="cpu", weights_only=True)
    scales = torch.tensor(cp["config"]["action_scales"][:15])
    for i, row in enumerate(results["stage_c"]):
        m = traces["stage_c"]["mask"][:, i]
        ratios = traces["stage_c"]["raw"][m, i, :15].abs() / scales
        row["action_bound_ratio_max"] = float(ratios.max())
        row["action_bound_fraction_95pct"] = avg((ratios >= 0.95).float())
    config = json.loads((ROOT / "g16_family_config.json").read_text())
    result = {
        "scope": "Read-only frozen-policy audit; native actuator/pose settings differ between controllers. No reward retraining was performed.",
        "g16_provenance_limit": config["provenance_limit"],
        "counterfactual_limit": "Rescoring or removing velocity mean bias holds other state fixed; it is not the return of a physically realized faster gait.",
        "physical_metric_limits": "Contact at Fz>5N; foot point offset is rotated local (0,0,-0.037). Stance-point speed can include rolling/contact deformation, so is a slip proxy. Torques are actuator-reported estimates, not direct force-sensor joint torques.",
        "joint_order": ACTION_JOINTS,
        "source_hashes": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [cp_path, ROOT / "stage_c.json", ROOT / "g16.json"]
        },
        "cases": results,
        "velocity_reward_at_0p3_command_standing": {
            "stage_c": 2 * math.exp(-(0.3**2) / 0.25),
            "g16_family": 5 * math.exp(-(0.3**2) / 0.04),
        },
    }
    (ROOT / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    columns = [
        "command",
        "mean_base_velocity_body_m_s",
        "yaw_rate_rad_s",
        "double_support_fraction",
        "swing_apex_median_m",
        "swing_duration_median_s",
        "stance_point_speed_proxy_m_s",
        "pelvis_height_std_m",
        "target_delta_squared_mean_rad2",
        "reported_torque_limit_fraction",
    ]
    for name, rows in results.items():
        print(name)
        for row in rows:
            if row["command"] not in ([0.3, 0, 0], [0, 0.3, 0], [0, 0, 0.3]):
                continue
            print(json.dumps({k: row[k] for k in columns}))
    plot(results, traces, extras)


def plot(results, traces, extras):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    commands = [[0.3, 0, 0], [-0.3, 0, 0], [0, 0.3, 0], [0, -0.3, 0]]
    colors = {"stage_c": "#2870a8", "g16": "#c16c22"}
    for offset, name in enumerate(("stage_c", "g16")):
        speeds = []
        for command in commands:
            row = next(r for r in results[name] if r["command"] == command)
            speeds.append(
                sum(c * v for c, v in zip(command[:2], row["mean_base_velocity_body_m_s"], strict=False)) / 0.3
            )
        axes[0, 0].bar(
            np.arange(4) + (offset - 0.5) * 0.35,
            speeds,
            0.35,
            color=colors[name],
            label="Stage C" if name == "stage_c" else "G16 + GAC",
        )
    axes[0, 0].axhline(0.3, color="gray", ls="--", label="Command")
    axes[0, 0].set(
        xticks=np.arange(4),
        xticklabels=["Forward", "Backward", "Left", "Right"],
        ylabel="Signed speed (m/s)",
        title="Measured directional tracking",
    )
    axes[0, 0].legend(fontsize=8)
    error = np.linspace(0, 0.5, 200)
    axes[0, 1].plot(error, 2 * np.exp(-(error**2) / 0.25), label="Stage C: 2 exp(-e² / 0.25)", color=colors["stage_c"])
    axes[0, 1].plot(error, 5 * np.exp(-(error**2) / 0.04), label="G16-family: 5 exp(-e² / 0.04)", color=colors["g16"])
    axes[0, 1].set(
        xlabel="Instantaneous planar speed error (m/s)",
        ylabel="Reward rate",
        title="Velocity incentive is much weaker in Stage C",
    )
    axes[0, 1].legend(fontsize=8)
    delta = np.linspace(0, 0.15, 200)
    axes[1, 0].plot(delta, 16 * delta**2, color=colors["stage_c"], label="Stage C")
    axes[1, 0].plot(delta, delta**2, color=colors["g16"], label="G16-family")
    axes[1, 0].set(
        xlabel="One joint's target change per 20 ms (rad)",
        ylabel="Action-change penalty magnitude",
        title="Same physical motion costs 16× more",
    )
    axes[1, 0].legend(fontsize=8)
    for name in ("stage_c", "g16"):
        i = next(i for i, r in enumerate(results[name]) if r["command"] == [0, 0.3, 0])
        time = np.arange(1000) * 0.02
        select = (time >= 5) & (time <= 8)
        axes[1, 1].plot(
            time[select],
            extras[name]["foot_point_world"][select, i, 0, 2] * 100,
            color=colors[name],
            label="Stage C" if name == "stage_c" else "G16",
        )
    axes[1, 1].set(
        xlabel="Trial time (s)",
        ylabel="Left-foot point height (cm)",
        title="Sideways gait: different cadence and stance duration",
    )
    axes[1, 1].legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=0.15)
    fig.suptitle("Walking-quality audit — frozen policies; G16-family reward config is seed 44", fontsize=14)
    fig.savefig(ROOT / "comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
