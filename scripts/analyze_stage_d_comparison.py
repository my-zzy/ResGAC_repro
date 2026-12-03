#!/usr/bin/env python3
"""Audit completed Stage D evaluations and compare final policies without training."""

import hashlib
import json
import math
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_stage_c_command_ablations import finite_tree, inspect_evaluation

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "outputs/stage_d_comparison"
OUT = ROOT / "review"
CASES = ("original_25000", "original_50000", "adapted_25000", "adapted_50000")
LABELS = ("Original D25k", "Original D50k", "Adapted D25k", "Adapted D50k")
COLORS = ("#94b8cf", "#176c99", "#e6ba8a", "#b85d15")
COMMANDS = ((0.3, 0, 0), (-0.3, 0, 0), (0, 0.3, 0), (0, -0.3, 0), (0, 0, 0.3), (0, 0, -0.3))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plot(cases):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 2, figsize=(12, 11), layout="constrained")
    for index, (name, label, color) in enumerate(zip(CASES, LABELS, COLORS, strict=True)):
        s = cases[f"{name}_sweep"]["summary"]
        offset = (index - 1.5) * 0.19
        axes[0, 0].bar(np.arange(4) + offset, s["directional_speeds_m_s"], 0.19, color=color, label=label)
        axes[0, 1].bar(np.arange(2) + offset, s["signed_turn_rates_rad_s"], 0.19, color=color)
        axes[1, 0].bar(np.arange(4) + offset, s["translation_peak_heading_deg"], 0.19, color=color)
        axes[1, 1].bar(label.replace(" ", "\n", 1), s["moving_hand_position_mm"], color=color)
        axes[2, 0].bar(label.replace(" ", "\n", 1), s["moving_hand_orientation_deg"], color=color)
        axes[2, 1].bar(label.replace(" ", "\n", 1), s["translation_instantaneous_error_mean_m_s"], color=color)
    for ax in axes[0]:
        ax.axhline(0.3, color="#475569", ls="--", label="Command: 0.3")
        ax.axhline(0.24, color="#be123c", ls=":", label="80% speed target")
        ax.set_ylim(0, 0.33)
    axes[0, 0].set(
        xticks=range(4),
        xticklabels=["Forward", "Backward", "Left", "Right"],
        ylabel="Body-relative speed (m/s)",
        title="Translation speed along command",
    )
    axes[0, 1].set(
        xticks=range(2), xticklabels=["Left", "Right"], ylabel="Signed yaw rate (rad/s)", title="Commanded turning"
    )
    axes[1, 0].axhline(10, color="#be123c", ls=":")
    axes[1, 0].set(
        xticks=range(4),
        xticklabels=["Forward", "Backward", "Left", "Right"],
        ylabel="Peak unwrapped heading excursion (deg)",
        title="Unwanted heading drift; yaw command = 0",
    )
    axes[1, 1].set(ylabel="Mean position error (mm)", title="Wrist position, six required moving trials")
    axes[2, 0].set(ylabel="Mean orientation error (deg)", title="Wrist orientation, same trials")
    axes[2, 1].set(ylabel="Mean instantaneous planar error (m/s)", title="Velocity error, four translation trials")
    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle(
        "Stage D: matched 60-second moving-wrist trials\nOne seed per training recipe; nominal deterministic evaluation",
        fontsize=14,
    )
    fig.savefig(OUT / "comparison.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    for name, label, color in zip(CASES, LABELS, COLORS, strict=True):
        branch, iteration = name.split("_")
        trace = torch.load(ROOT / branch / f"sweep_{iteration}_60s.pt", map_location="cpu", weights_only=True)
        rows = cases[f"{name}_sweep"]["rows"]
        for col, command in enumerate(COMMANDS[2:4]):
            i = next(i for i, row in enumerate(rows) if tuple(row["command"]) == command)
            pose = trace["pelvis_world"][trace["mask"][:, i], i].numpy()
            yaw = np.unwrap(np.arctan2(pose[:, 1, 0], pose[:, 0, 0]))
            heading = np.rad2deg(yaw - yaw[0])
            axes[0, col].plot(np.arange(len(yaw)) * 0.02, heading, color=color, label=label)
            delta = pose[:, :2, 3] - pose[0, :2, 3]
            c, s = math.cos(yaw[0]), math.sin(yaw[0])
            forward = c * delta[:, 0] + s * delta[:, 1]
            lateral = -s * delta[:, 0] + c * delta[:, 1]
            axes[1, col].plot(lateral, forward, color=color, label=label)
            axes[1, col].scatter(lateral[-1], forward[-1], color=color, s=35)
    for col, direction in enumerate(("Left", "Right")):
        axes[0, col].axhspan(-10, 10, color="#64748b", alpha=0.12)
        axes[0, col].set(
            title=f"{direction} sidestep: heading versus time",
            xlabel="Seconds after scoring begins (1 s warmup omitted)",
            ylabel="Unwrapped heading change (deg)",
        )
        axes[1, col].axhline(0, color="#64748b", ls="--", lw=1)
        axes[1, col].scatter(0, 0, marker="x", color="black", s=60)
        axes[1, col].set(
            title=f"{direction} sidestep: ground path",
            xlabel="Displacement along initial left axis (m)",
            ylabel="Displacement along initial forward axis (m)",
            aspect="equal",
        )
    for ax in axes.flat:
        ax.grid(alpha=0.18)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle(
        "Moving-wrist sidesteps: surviving while drifting off heading\nPaths translated and yaw-aligned at the first scored sample; dots mark endpoints",
        fontsize=14,
    )
    fig.savefig(OUT / "sidestep_paths.png", dpi=160)
    plt.close(fig)


def write_report(cases, validation):
    lines = [
        "# Final Stage D evaluation",
        "",
        "**Original D50k is the stronger final checkpoint in this experiment.** Both recipes learned to survive the moving-wrist tests, but the proposed gradual adaptation did not improve overall locomotion. It has substantially worse sidestep heading control, slower lateral/turn responses, and slightly larger final wrist errors. Its forward speed is slightly better.",
        "",
        "Both trainings completed 50,000 new D iterations, and all scheduled evaluations completed. This review recomputes metrics from existing simulation traces; it does not launch new training or claim a new robustness test. Original means this repository's original D schedule on the corrected G1 setup, not the paper's exact setup.",
        "",
        "## Final checkpoints",
        "",
        "Each condition consists of nine 60-second trials: standing, forward at 0.15/0.3/0.5 m/s, backward/left/right at 0.3 m/s, and two turns at 0.3 rad/s. Scoring omits the first second. All 18 trials per final checkpoint survive; all eight moving trials in each condition show alternating steps.",
        "",
        "| Checkpoint | Wrists | Survived | Wrist position / orientation | Left / right sidestep peak heading | Engineering passes |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name in ("original_50000", "adapted_50000"):
        for wrist in ("holding", "sweep"):
            s = cases[f"{name}_{wrist}"]["summary"]
            h = s["translation_peak_heading_deg"][2:]
            lines.append(
                f"| {name.replace('_', ' D')} | {wrist} | {s['survived_trials']}/9 | {s['moving_hand_position_mm']:.2f} mm / {s['moving_hand_orientation_deg']:.2f}° | {h[0]:.1f}° / {h[1]:.1f}° | {s['engineering_passes']}/7 |"
            )
    lines.extend(
        [
            "",
            "Wrist summaries average both wrists over the six required moving trials. Holding means fixed targets in H0, which follows pelvis XY/yaw. Sweep means smooth 6 cm X / 4 cm Z offsets and 0.15 rad pitch. Engineering checks require survival, alternating steps, at least 80% of commanded speed, and at most 10° peak heading drift during translation. These are project diagnostics, not paper benchmarks.",
            "",
            "## Moving-wrist speed and heading",
            "",
            "| Command | Original D50k speed | Adapted D50k speed | Original peak heading | Adapted peak heading |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    final = [{tuple(r["command"]): r for r in cases[f"{name}_50000_sweep"]["rows"]} for name in ("original", "adapted")]
    for command, label in zip(
        COMMANDS, ("Forward", "Backward", "Left sidestep", "Right sidestep", "Left turn", "Right turn"), strict=True
    ):
        rows = [r[command] for r in final]
        translation = bool(command[0] or command[1])
        speeds = [
            r["velocity_along_command_m_s"] if translation else r["mean_yaw_rate_rad_s"] * math.copysign(1, command[2])
            for r in rows
        ]
        unit = "m/s" if translation else "rad/s"
        heading = [f"{r['peak_heading_excursion_deg']:.1f}°" if translation else "commanded turn" for r in rows]
        lines.append(
            f"| {label}, command 0.3 {unit} | {speeds[0]:.3f} {unit} | {speeds[1]:.3f} {unit} | {heading[0]} | {heading[1]} |"
        )
    lines.extend(
        [
            "",
            "Translation speeds are projections in the robot's moving body frame, derived from successive pelvis poses. They do not guarantee a straight ground path. The adapted policy accumulates about +168° / −152° net yaw on left/right sidesteps despite a zero yaw command. The same problem occurs with held wrists (167° / 152° peak), so it is not specific to the moving-wrist benchmark. [Heading and ground paths](sidestep_paths.png) make the distinction visible.",
            "",
            "Original D50k passes standing and backward motion under the stricter checks. Its forward speed reaches about 74% of command, sidesteps 55–56%, and turns 42%. Adapted D50k passes standing only. Staying upright and stepping are successful; accurate velocity tracking and lateral heading control remain unfinished.",
            "",
            "## D25k to D50k",
            "",
            "| Checkpoint, moving wrists | Wrist position / orientation | Left / right sidestep peak heading |",
            "|---|---:|---:|",
        ]
    )
    for name, label in zip(CASES, LABELS, strict=True):
        s = cases[f"{name}_sweep"]["summary"]
        h = s["translation_peak_heading_deg"][2:]
        lines.append(
            f"| {label} | {s['moving_hand_position_mm']:.2f} mm / {s['moving_hand_orientation_deg']:.2f}° | {h[0]:.1f}° / {h[1]:.1f}° |"
        )
    lines.extend(
        [
            "",
            "Original improves wrist precision, backward speed (0.197→0.283 m/s), and sidestep speed, but left sidestep heading gets worse (18.8°→43.1°). Adapted improves wrist precision while lateral heading deteriorates sharply (86.3°/69.0°→169.4°/151.6°). More D iterations did not uniformly improve walking. The starting C35k survived 9/9 fixed-wrist tests but 0/9 moving-wrist tests; both final D policies survive 9/9 under each condition. Pre-failure C35k wrist errors are not used for a percentage comparison against complete D trials.",
            "",
            "## Recommendation and limits",
            "",
            "Use **original D50k** as the main combined wrist/locomotion checkpoint from these two runs. Retain **original D25k** when preserving lateral heading matters more than millimeter-level wrist precision; it still undershoots lateral speed and exceeds the 10° heading target. For the user's priority of straight sidestepping, the next useful selection step is to evaluate original D30k/35k/40k/45k on the same tests before choosing a continuation checkpoint. Those intermediate checkpoints have not been ranked here. Advancing stages alone should not be assumed to fix velocity tracking.",
            "",
            "The proposed adaptation changed the task-range schedule and tracking denominators together. This single-seed result cannot isolate which change caused the regression. All checkpoint tests use nominal physics, no observation noise, and a fixed 0.73 m pelvis command. They do not establish performance over the full ±0.7 training range, changing heights, starts/stops, mixed commands, disturbances, or hardware.",
            "",
            "## Audit",
            "",
            "Checkpoint/source hashes, common resume settings, finite checkpoint tensors and training logs were verified. Metrics for both conditions at D25k and D50k, plus the fixed-wrist starting reference, were recomputed from saved 3,000-step traces and matched the saved reviews. All nine reviewed evaluations have 2,950 valid scored samples per trial. Wrist errors, pose-derived velocities, heading accumulation, and reward-term means were cross-checked. Detailed physical metrics and last-20-second speed ratios are saved in the machine-readable analysis.",
            "",
            f"Final 1,000-iteration training mean episode lengths: original {validation['original']['last_1000']['mean_episode_length'] * 0.02:.2f} s; adapted {validation['adapted']['last_1000']['mean_episode_length'] * 0.02:.2f} s. These randomized training diagnostics are separate from the nominal 60-second survival tests. Raw training returns are not used to rank policies because the reward settings differ.",
            "",
            "[Comparison chart](comparison.png) · [Heading and ground paths](sidestep_paths.png) · [Full analysis and audit](analysis.json) · [Study report](../REPORT.md)",
            "",
        ]
    )
    (OUT / "REPORT.md").write_text("\n".join(lines))


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    study = json.loads((ROOT / "study.json").read_text())
    assert study["state"] == "completed"
    assert digest(ROOT / "initial.pt") == study["initial_sha256"]
    # Verify historical source snapshots after introducing new experiments.
    for branch in ("original", "adapted"):
        with zipfile.ZipFile(ROOT / branch / "resume_source.zip") as archive:
            assert all(hashlib.sha256(archive.read(p)).hexdigest() == h for p, h in study["source_sha256"].items())
    configs, cases, validation = [], {}, {}
    for branch in ("original", "adapted"):
        config = json.loads((ROOT / branch / "resume_config.json").read_text())
        assert config["resume_checkpoint_sha256"] == study["initial_sha256"]
        configs.append({k: v for k, v in config["arguments"].items() if k not in ("run_dir", "curriculum_profile")})
        checkpoint = torch.load(ROOT / branch / "checkpoint_D_50000.pt", map_location="cpu", weights_only=True)
        assert finite_tree(checkpoint)
        assert checkpoint["metadata"]["stage_iteration"] == 50000 and checkpoint["metadata"]["total_steps"] == 85000
        assert checkpoint["metadata"]["curriculum_profile"] == study["jobs"][branch]["curriculum_profile"]
        logs = [json.loads(line) for line in (ROOT / branch / "metrics.jsonl").read_text().splitlines()]
        assert finite_tree(logs) and logs[-1]["stage_iteration"] == 50000
        last = [r for r in logs if r["stage_iteration"] > 49000]
        validation[branch] = {
            "checkpoint_finite": True,
            "training_logs_finite": True,
            "common_start_verified": True,
            "checkpoint_sha256": digest(ROOT / branch / "checkpoint_D_50000.pt"),
            "last_1000": {
                k: float(np.mean([r[k] for r in last]))
                for k in ("mean_episode_length", "moving_velocity_error", "target_edge_mass", "critic_loss")
            },
        }
        for iteration in (25000, 50000):
            for wrist in ("holding", "sweep"):
                path = ROOT / branch / f"{wrist}_{iteration}_60s.json"
                saved = json.loads(path.with_name(path.stem + "_review.json").read_text())
                key = f"{branch}_{iteration}_{wrist}"
                cases[key] = inspect_evaluation(path, ROOT / branch / f"checkpoint_D_{iteration}.pt", saved)
                assert all(r["checks"]["alternating_steps"] for r in cases[key]["rows"] if any(r["command"]))
    assert configs[0] == configs[1]
    path = ROOT / "initial/holding_0_60s.json"
    saved = json.loads(path.with_name(path.stem + "_review.json").read_text())
    cases["initial_holding"] = inspect_evaluation(path, ROOT / "initial.pt", saved)
    output = {
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "scope": "CPU reanalysis of completed nominal evaluations; one training seed per recipe; no new simulation or training.",
        "archived_training_sources_verified": True,
        "shared_training_arguments_verified": True,
        "study_sha256": digest(ROOT / "study.json"),
        "analysis_script_sha256": digest(Path(__file__)),
        "validation": validation,
        "cases": cases,
    }
    (OUT / "analysis.json").write_text(json.dumps(output, indent=2) + "\n")
    plot(cases)
    write_report(cases, validation)
    print(
        json.dumps(
            {
                "report": str(OUT / "REPORT.md"),
                "validation": validation,
                "final_sweep": {b: cases[f"{b}_50000_sweep"]["summary"] for b in ("original", "adapted")},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
