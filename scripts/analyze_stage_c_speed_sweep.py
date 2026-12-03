#!/usr/bin/env python3
"""Verify and summarize a saved lower-speed evaluation, without simulation."""

import argparse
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
from resgac.tasks.directional_evaluation import heading_drift
from resgac.tasks.evaluation import error_metrics
from resgac.tasks.locomotion_metrics import locomotion_trial

DIRECTIONS = ("forward", "backward", "left", "right", "turn_left", "turn_right")
LABELS = ("Forward", "Backward", "Left", "Right", "Turn left", "Turn right")
COLORS = ("#1976a3", "#d17a25", "#228b64", "#8b5daf")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fmt(value, places=3):
    return "n/a" if value is None else f"{value:.{places}f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    path = args.report
    out = path.parent
    data = json.loads(path.read_text())
    assert data["state"] == "completed"
    assert sha256(data["checkpoint"]) == data["checkpoint_sha256"]
    assert sha256(path.with_suffix(".pt")) == data["trace_sha256"]
    trace = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
    for value in trace.values():
        if isinstance(value, dict):
            assert all(torch.isfinite(v).all() for v in value.values())
        else:
            assert torch.isfinite(value).all()
    for i, row in enumerate(data["rows"]):
        recomputed = locomotion_trial(trace, i, row["command"], row["survived"])
        for key in ("mean_base_velocity_body_m_s", "mean_yaw_rate_rad_s"):
            if row[key] is not None:
                np.testing.assert_allclose(row[key], recomputed[key], atol=1e-7, rtol=0)
        drift = heading_drift(trace["pelvis_world"][:, i], trace["mask"][:, i])
        assert all(row[k] == v for k, v in drift.items())
        hands = error_metrics(trace["eef_error"][:, i : i + 1], trace["mask"][:, i : i + 1])
        assert hands == row["hand_tracking"]
        if row["survived"]:
            assert row["first_failure_step"] == -1
            assert int(trace["mask"][:, i].sum()) == len(trace["mask"]) - 50
    rows = {(r["magnitude"], r["direction"]): r for r in data["rows"]}
    speeds = sorted(data["arguments"]["magnitudes"])
    summary = []
    for speed in speeds:
        selected = [rows[speed, d] for d in DIRECTIONS]
        summary.append(
            {
                "command_magnitude": speed,
                "actual_translation_m_s": [r.get("actual_along_command") for r in selected[:4]],
                "actual_turning_rad_s": [r.get("actual_along_command") for r in selected[4:]],
                "command_ratios": [r["command_ratio"] for r in selected],
                "translation_peak_heading_deg": [r["peak_heading_excursion_deg"] for r in selected[:4]],
                "translation_net_heading_deg": [r["heading_change_deg"] for r in selected[:4]],
                "wrist_position_mm_mean": float(np.mean([r["hand_tracking"]["position_mm_mean"] for r in selected])),
                "wrist_orientation_deg_mean": float(
                    np.mean([r["hand_tracking"]["orientation_deg_mean"] for r in selected])
                ),
                "survived": sum(r["survived"] for r in selected),
                "alternating_steps": sum(bool(r["alternating_steps"]) for r in selected),
            }
        )
    old = Path("outputs/stage_c_command_ablations/control/review_35000.json")
    reference_difference = None
    if data["checkpoint_metadata"]["stage_iteration"] == 35000 and old.exists():
        original = json.loads(old.read_text())
        differences = []
        for row in data["rows"]:
            if row["magnitude"] == 0.3:
                previous = next(r for r in original["rows"] if r["command"] == row["command"])
                differences.append(
                    {
                        "direction": row["direction"],
                        "speed_difference": row["actual_along_command"]
                        - (
                            previous["mean_yaw_rate_rad_s"] * math.copysign(1, row["command"][2])
                            if row["command"][2]
                            else previous["velocity_along_command_m_s"]
                        ),
                        "peak_heading_difference_deg": row["peak_heading_excursion_deg"]
                        - previous["peak_heading_excursion_deg"],
                    }
                )
        reference_difference = differences
    validation = {
        "checkpoint_and_trace_hashes_verified": True,
        "trace_tensors_finite": True,
        "pose_velocity_heading_wrist_metrics_recomputed": True,
        "survived_trials": sum(r["survived"] for r in data["rows"]),
        "total_trials": len(data["rows"]),
        "reference_0p3_difference_from_previous_control35k": reference_difference,
    }
    (out / "analysis.json").write_text(json.dumps({"validation": validation, "by_magnitude": summary}, indent=2) + "\n")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for direction, label, color in zip(DIRECTIONS[:4], LABELS[:4], COLORS, strict=True):
        axes[0, 0].plot(
            speeds, [rows[v, direction]["actual_along_command"] for v in speeds], "o-", color=color, label=label
        )
        axes[1, 0].plot(
            speeds, [rows[v, direction]["peak_heading_excursion_deg"] for v in speeds], "o-", color=color, label=label
        )
    for direction, label, color in zip(DIRECTIONS[4:], LABELS[4:], COLORS[:2], strict=True):
        axes[0, 1].plot(
            speeds, [rows[v, direction]["actual_along_command"] for v in speeds], "o-", color=color, label=label
        )
    for ax in axes[0]:
        ax.plot([0, max(speeds)], [0, max(speeds)], "--", color="#64748b", label="Exact tracking")
        ax.axhline(0, color="#64748b", lw=0.6)
        ax.legend(frameon=False)
    axes[0, 0].set(xlabel="Command magnitude (m/s)", ylabel="Actual speed along command (m/s)", title="Translation")
    axes[0, 1].set(xlabel="Command magnitude (rad/s)", ylabel="Actual signed yaw rate (rad/s)", title="Turning")
    axes[1, 0].axhline(10, color="#be123c", ls=":", label="10 degree engineering target")
    axes[1, 0].set(
        xlabel="Command magnitude (m/s)",
        ylabel="Peak heading excursion (degrees)",
        title="Zero-yaw translation over scored 59 seconds",
    )
    axes[1, 0].legend(frameon=False)
    axes[1, 1].plot(speeds, [r["wrist_position_mm_mean"] for r in summary], "o-", color=COLORS[0])
    axes[1, 1].set(
        xlabel="Command magnitude (m/s or rad/s)",
        ylabel="Mean wrist position error (mm)",
        title="Both wrists; mean over six directions",
    )
    for ax in axes.flat:
        ax.grid(alpha=0.15)
    fig.suptitle(
        f"Control 35k speed sweep: {validation['survived_trials']}/{len(data['rows'])} trials survived 60 seconds",
        fontsize=14,
    )
    fig.savefig(out / "speed_sweep.png", dpi=160)
    plt.close(fig)

    lines = [
        "# Control 35k lower-speed evaluation",
        "",
        "Training samples planar commands within ±0.3 m/s and yaw within ±0.5 rad/s; 0.3 is a fixed diagnostic command, not the only training speed.",
        "",
        f"Frozen checkpoint: `{data['checkpoint']}`. SHA256: `{data['checkpoint_sha256']}`.",
        "",
        data["description"],
        "",
        f"Survived: **{validation['survived_trials']}/{validation['total_trials']}** trials, each {data['duration_s']:.0f} seconds. Magnitudes use m/s for translation and rad/s for turns. Values below are positive along the commanded direction; negative values indicate wrong-way motion.",
        "",
        "## Actual speeds",
        "",
        "| Command | Forward | Backward | Left | Right | Turn left | Turn right |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            "| "
            + " | ".join(
                [fmt(row["command_magnitude"], 2)]
                + [fmt(v) for v in row["actual_translation_m_s"] + row["actual_turning_rad_s"]]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Actual / commanded speed",
            "",
            "| Command | Forward | Backward | Left | Right | Turn left | Turn right |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary:
        lines.append(
            "| "
            + " | ".join(
                [fmt(row["command_magnitude"], 2)]
                + ["n/a" if v is None else f"{100 * v:.1f}%" for v in row["command_ratios"]]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Heading and wrist tracking",
            "",
            "Heading is peak excursion from the heading after the one-second warmup; zero yaw is commanded during translations. Wrist metrics average both hands and the six moving directions at each magnitude.",
            "",
            "| Command | Forward heading (deg) | Backward heading | Left heading | Right heading | Wrist mm | Wrist deg | Stepping trials |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary:
        lines.append(
            "| "
            + " | ".join(
                [fmt(row["command_magnitude"], 2)]
                + [fmt(v, 1) for v in row["translation_peak_heading_deg"]]
                + [
                    fmt(row["wrist_position_mm_mean"], 2),
                    fmt(row["wrist_orientation_deg_mean"], 2),
                    f"{row['alternating_steps']}/6",
                ]
            )
            + " |"
        )
    stand = rows[0.0, "stand"]
    lines.extend(
        [
            "",
            f"Standing mean planar speed: {stand['mean_base_planar_speed_m_s']:.6f} m/s; peak heading excursion: {stand['peak_heading_excursion_deg']:.2f}°.",
            "",
            "The original absolute 0.15 m/s or rad/s debugging gate is not applied to these lower-speed commands. Inspect actual/command ratios and absolute speed errors together. This nominal sweep does not establish robustness, transition performance, or Stage D readiness.",
            "",
            "![Speed sweep](speed_sweep.png)",
            "",
            "All saved pose-derived velocities, heading excursions and wrist errors were recomputed and verified; checkpoint and trace hashes match. Full per-trial results and final-20-second speeds: [sweep.json](sweep.json). Verification and compact summaries: [analysis.json](analysis.json). Process outcome: [execution.json](execution.json).",
            "",
        ]
    )
    (out / "REPORT.md").write_text("\n".join(lines))
    print(json.dumps({"validation": validation, "by_magnitude": summary}, indent=2))


if __name__ == "__main__":
    main()
