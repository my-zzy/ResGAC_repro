#!/usr/bin/env python3
"""Review saved reward experiments and frozen-policy evaluations without training."""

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
from resgac.tasks.evaluation import error_metrics, roll_pitch
from resgac.tasks.locomotion_metrics import REQUIRED_COMMANDS, locomotion_acceptance, locomotion_trial

ROOT = Path(__file__).resolve().parents[1] / "outputs/stage_c_reward_ablations"
NAMES = ("baseline", "tracking", "smoothing", "combined")
COLORS = ("#64748b", "#157f6e", "#d28a22", "#8b5daf")
TRANSLATIONS = ((0.3, 0, 0), (-0.3, 0, 0), (0, 0.3, 0), (0, -0.3, 0))
TURNS = ((0, 0, 0.3), (0, 0, -0.3))


def mean(values):
    return float(np.mean(values))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(rows):
    by_command = {tuple(row["command"]): row for row in rows}
    required = [by_command[c] for c in REQUIRED_COMMANDS]
    translations = [by_command[c] for c in TRANSLATIONS]
    turns = [by_command[c] for c in TURNS]
    moving = [r for r in required if any(r["command"])]
    return {
        "required_passes": sum(r["passed"] for r in required),
        "survived_trials": sum(r["survived"] for r in rows),
        "directional_speeds_m_s": [r["velocity_along_command_m_s"] for r in translations],
        "signed_turn_rates_rad_s": [math.copysign(1, r["command"][2]) * r["mean_yaw_rate_rad_s"] for r in turns],
        "translation_uncommanded_yaw_abs_mean_rad_s": mean([abs(r["mean_yaw_rate_rad_s"]) for r in translations]),
        "translation_mean_bias_norm_m_s": mean(
            [math.dist(r["command"][:2], r["mean_base_velocity_body_m_s"][:2]) for r in translations]
        ),
        "translation_instantaneous_error_mean_m_s": mean([r["mean_planar_velocity_error_m_s"] for r in translations]),
        "moving_hand_position_mm": mean([r["hand_tracking"]["position_mm_mean"] for r in moving]),
        "moving_hand_orientation_deg": mean([r["hand_tracking"]["orientation_deg_mean"] for r in moving]),
        "moving_pelvis_roll_pitch_rms_deg": mean([r["pelvis_roll_pitch_rms_deg"] for r in moving]),
        "moving_pelvis_height_std_mm": mean([r["pelvis_height_std_mm"] for r in moving]),
        "moving_joint_target_delta_rms_rad": mean([r["joint_target_delta_rms_rad"] for r in moving]),
        "moving_stance_speed_proxy_m_s": mean([r["stance_speed_proxy_m_s"] for r in moving]),
        "moving_flight_fraction": mean([r["flight_fraction"] for r in moving]),
        "max_reported_torque_limit_ratio": max(r["max_reported_torque_limit_ratio"] for r in moving),
    }


def analyze(path, checkpoint):
    report = json.loads(path.read_text())
    assert report["state"] == "completed"
    assert report["checkpoint_sha256"] == sha256(checkpoint)
    trace = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
    extra = torch.load(path.with_suffix(".quality.pt"), map_location="cpu", weights_only=True)
    assert all(torch.isfinite(v).all() for v in extra.values())
    rows, late_rows = [], []
    for i, trial in enumerate(report["trials"]):
        mask = trace["mask"][:, i]
        assert mask.any(), (path, i)
        row = locomotion_trial(trace, i, trial["command"], trial["survived"])
        saved = report["locomotion_trials"][i]
        assert row["passed"] == saved["passed"]
        assert np.allclose(row["mean_base_velocity_body_m_s"], saved["mean_base_velocity_body_m_s"], atol=1e-7)
        contact = extra["foot_force_world"][:, i, :, 2] > 5
        speed = extra["foot_point_velocity_world"][:, i, :, :2].norm(dim=-1)
        pose = trace["pelvis_world"][mask, i]
        pair = mask[1:] & mask[:-1]
        targets = extra["joint_target"][:, i, :15]
        ratios = extra["reported_applied_torque"][mask, i, :15].abs() / extra["joint_effort_limit"][mask, i, :15]
        row.update(
            hand_tracking=error_metrics(trace["eef_error"][:, i : i + 1], trace["mask"][:, i : i + 1]),
            heading_change_deg=row["mean_yaw_rate_rad_s"] * int(pair.sum()) * 0.02 * 180 / math.pi,
            pelvis_roll_pitch_rms_deg=float(roll_pitch(pose[:, :3, :3]).square().mean().sqrt() * 180 / math.pi),
            pelvis_height_std_mm=float(pose[:, 2, 3].std(unbiased=False) * 1000),
            joint_target_delta_rms_rad=float(targets.diff(dim=0)[pair].square().mean().sqrt()),
            stance_speed_proxy_m_s=float(speed[mask][contact[mask]].mean()),
            flight_fraction=float((~contact[mask].any(-1)).float().mean()),
            double_support_fraction=float(contact[mask].all(-1).float().mean()),
            max_reported_torque_limit_ratio=float(ratios.max()),
            torque_saturation_fraction=float((ratios >= 0.95).float().mean()),
        )
        rows.append(row)
        if len(mask) > 1000:
            late = dict(trace)
            late["mask"] = trace["mask"].clone()
            late["mask"][:-1000] = False
            late_rows.append(locomotion_trial(late, i, trial["command"], trial["survived"]))
    return {
        "source": str(path.relative_to(ROOT)),
        "source_sha256": sha256(path),
        "checkpoint_sha256": report["checkpoint_sha256"],
        "duration_s": len(trace["mask"]) * 0.02,
        "metadata": report["checkpoint_metadata"],
        "acceptance": locomotion_acceptance(rows),
        "summary": summarize(rows),
        "rows": rows,
        "last_20s_rows": late_rows,
        "last_20s_acceptance": locomotion_acceptance(late_rows) if late_rows else None,
    }


def plot(results, logs):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 2, figsize=(12, 11), layout="constrained")
    for k, (name, color) in enumerate(zip(NAMES, COLORS, strict=True)):
        summary = results[name]["30000_60s"]["summary"]
        offset = (k - 1.5) * 0.19
        axes[0, 0].bar(np.arange(4) + offset, summary["directional_speeds_m_s"], 0.19, color=color, label=name)
        axes[0, 1].bar(np.arange(2) + offset, summary["signed_turn_rates_rad_s"], 0.19, color=color)
        axes[1, 0].bar(name, summary["moving_hand_position_mm"], color=color)
        axes[1, 1].bar(name, summary["moving_hand_orientation_deg"], color=color)
        rows = {tuple(r["command"]): r for r in results[name]["30000_60s"]["rows"]}
        axes[2, 0].bar(
            np.arange(2) + offset,
            [rows[c]["heading_change_deg"] for c in TRANSLATIONS[2:]],
            0.19,
            color=color,
        )
        axes[2, 1].bar(name, summary["moving_joint_target_delta_rms_rad"], color=color)
    for ax in axes[0]:
        ax.axhline(0.3, color="#475569", ls="--", lw=1, label="Command")
        ax.axhline(0.15, color="#be123c", ls=":", lw=1, label="Debug threshold")
        ax.set_ylim(0, 0.34)
    axes[0, 0].set(
        xticks=np.arange(4),
        xticklabels=["Forward", "Backward", "Left", "Right"],
        ylabel="Speed along command (m/s)",
        title="Translation",
    )
    axes[0, 1].set(
        xticks=np.arange(2), xticklabels=["Left turn", "Right turn"], ylabel="Signed yaw rate (rad/s)", title="Turning"
    )
    axes[1, 0].set(ylabel="Mean position error (mm)", title="Wrist position during the six required moving trials")
    axes[1, 1].set(ylabel="Mean orientation error (degrees)", title="Wrist orientation during the same trials")
    axes[2, 0].axhline(0, color="#475569", lw=1)
    axes[2, 0].set(
        xticks=np.arange(2),
        xticklabels=["Left sidestep", "Right sidestep"],
        ylabel="Accumulated yaw over scored 59 s (degrees)",
        title="Unwanted heading drift; commanded yaw rate is zero",
    )
    axes[2, 1].set(
        ylabel="Joint-target step RMS (rad per 20 ms)",
        title="Non-arm target changes during required moving trials",
    )
    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=6, frameon=False)
    fig.suptitle("Stage C reward comparison — 30,000 iterations; 60-second frozen-policy trials", fontsize=14)
    fig.savefig(ROOT / "review/comparison.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    specs = [
        ("moving_velocity_error", 1, "Moving velocity error (m/s)"),
        ("mean_episode_length", 0.02, "Mean training episode length (s)"),
        ("alpha", 1, "SAC entropy coefficient"),
        ("target_edge_mass", 1, "Critic target probability at support edges"),
    ]
    for ax, (key, scale, title) in zip(axes.flat, specs, strict=True):
        for name, color in zip(NAMES, COLORS, strict=True):
            valid = [row for row in logs[name] if key in row and row["stage_iteration"] > 20000]
            x = np.array([r["stage_iteration"] for r in valid])
            y = np.array([r[key] * scale for r in valid])
            ax.plot(x[4:], np.convolve(y, np.ones(5) / 5, mode="valid"), label=name, color=color)
        ax.set(xlabel="Stage C iteration", title=title)
        ax.grid(alpha=0.15)
    axes[1, 1].set_yscale("log")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Training diagnostics — trailing mean over five logged samples; one seed per branch", fontsize=14)
    fig.savefig(ROOT / "review/training_curves.png", dpi=160)
    plt.close(fig)


def main():
    study = json.loads((ROOT / "study.json").read_text())
    assert study["state"] == "completed"
    assert sha256(ROOT / "initial.pt") == study["initial_sha256"]
    results, logs, validation = {}, {}, {}
    arguments = []
    for name in NAMES:
        config = json.loads((ROOT / name / "resume_config.json").read_text())
        assert config["resume_checkpoint_sha256"] == study["initial_sha256"]
        args = {k: v for k, v in config["arguments"].items() if k not in ("run_dir", "reward_profile")}
        arguments.append(args)
        cp = torch.load(ROOT / name / "stage_C.pt", map_location="cpu", weights_only=True)
        numbered = torch.load(ROOT / name / "checkpoint_C_30000.pt", map_location="cpu", weights_only=True)
        assert cp["metadata"]["stage_iteration"] == 30000
        assert cp["metadata"]["reward_profile"] == name
        for component in ("actor", "critic", "target", "actor_norm", "critic_norm"):
            assert all(torch.isfinite(v).all() for v in cp[component].values() if isinstance(v, torch.Tensor))
            for key, value in cp[component].items():
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(value, numbered[component][key], rtol=0, atol=0)
        logs[name] = [json.loads(line) for line in (ROOT / name / "metrics.jsonl").read_text().splitlines()]
        assert all(math.isfinite(v) for row in logs[name] for v in row.values() if isinstance(v, float))
        results[name] = {
            "30000_20s": analyze(ROOT / name / "diagnostic_30000.json", ROOT / name / "stage_C.pt"),
            "25000_20s": analyze(ROOT / "review" / f"{name}_25000_20s.json", ROOT / name / "checkpoint_C_25000.pt"),
            "30000_60s": analyze(ROOT / "review" / f"{name}_30000_60s.json", ROOT / name / "checkpoint_C_30000.pt"),
            "last_1000_training_iterations": {
                k: mean([r[k] for r in logs[name][-10:]])
                for k in ("moving_velocity_error", "mean_episode_length", "target_edge_mass", "alpha")
            },
        }
        if name == "tracking":
            results[name]["25000_60s"] = analyze(
                ROOT / "review/tracking_25000_60s.json", ROOT / name / "checkpoint_C_25000.pt"
            )
        validation[name] = {
            "final_checkpoint_finite": True,
            "training_metrics_finite": True,
            "evaluation_hashes_verified": True,
        }
    assert all(a == arguments[0] for a in arguments)
    output = {
        "scope": "One training seed; deterministic fixed commands and fixed hand targets; nominal simulation without observation noise or randomization. No new training.",
        "metric_limits": "Foot contact Fz>5N. Stance-point speed is a slip proxy that includes rolling/contact deformation. Reported torque is an actuator estimate. Wrist metrics average both hands. Moving summaries use the six required nonzero commands.",
        "gate_limits": "Seven-command debugging gate; movement threshold 0.15 m/s or rad/s plus alternating steps and survival. The optional 0.15 m/s trial uses the same absolute threshold and is not part of the full gate. Passing does not imply accurate tracking of the 0.3 command.",
        "shared_arguments_verified": True,
        "initial_checkpoint_sha256": study["initial_sha256"],
        "validation": validation,
        "cases": results,
    }
    (ROOT / "review/analysis.json").write_text(json.dumps(output, indent=2) + "\n")
    plot(results, logs)
    for name, result in results.items():
        print(name)
        for label in ("25000_20s", "30000_20s", "30000_60s"):
            print(label, json.dumps(result[label]["summary"]))
            if result[label]["last_20s_acceptance"] is not None:
                print("last_20s_gate", result[label]["last_20s_acceptance"])


if __name__ == "__main__":
    main()
