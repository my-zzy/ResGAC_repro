#!/usr/bin/env python3
"""Recompute the fresh paper-setting retry diagnostics and write a final review."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analyze_stage_d_refinement import inspect_evaluation

from resgac.tasks.stage_d_selection import assess_candidate, condition_summary

ORDER = ("C_end", "D25000", "D_end", "E30000", "E_end", "F30000", "F_end")
LABELS = ("C20k", "D25k", "D50k", "E30k", "E60k", "F30k", "F60k")
COUNTERS = (40000, 65000, 90000, 120000, 150000, 180000, 210000)


def main():
    root = ROOT / "outputs/paper_setting_retry"
    study = json.loads((root / "study.json").read_text())
    audit = json.loads((root / "audit.json").read_text())
    assert study["state"] == audit["state"] == "completed"
    assert all(audit[k] for k in ("configuration_verified", "source_archive_verified", "finite_metrics"))
    reviews, checked = {}, {}
    for name in ORDER:
        reviews[name] = {}
        for wrist in ("holding", "sweep"):
            key = f"{name}_{wrist}"
            reviews[name][wrist], checked[key] = inspect_evaluation(study["evaluations"][key])
            print(f"Audited {key}", flush=True)
    previous = json.loads((ROOT / "outputs/stage_e_60k/study.json").read_text())
    baseline = {}
    for wrist, record in previous["baseline_evaluations"].items():
        baseline[wrist], checked[f"adapted_D25k_{wrist}"] = inspect_evaluation(record)
    comparison = assess_candidate(reviews["F_end"], baseline)
    data = {
        "state": "completed",
        "source_run": str(root / "study.json"),
        "trace_audits": checked,
        "final_vs_existing_D25k": comparison,
        "stage_summaries": {
            name: {w: condition_summary(r) for w, r in conditions.items()} for name, conditions in reviews.items()
        },
    }
    (root / "evaluation_review.json").write_text(json.dumps(data, indent=2) + "\n")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    x = np.arange(len(ORDER))
    for wrist, label, color in (("holding", "Held wrists", "#1579a5"), ("sweep", "Moving wrists", "#c76b25")):
        summaries = [condition_summary(reviews[n][wrist]) for n in ORDER]
        heading = [s["worst_sidestep_heading_deg"] for s in summaries]
        position = [s["wrist_position_mm"] for s in summaries]
        # C moving-wrist trials terminate early; do not plot their partial scores as full-trial quality.
        if wrist == "sweep":
            heading[0] = position[0] = np.nan
        axes[0, 0].plot(x, heading, "o-", color=color, label=label)
        axes[0, 1].plot(x, position, "o-", color=color, label=label)
        survival = [sum(r["survived"] for r in reviews[n][wrist]["rows"]) for n in ORDER]
        axes[1, 0].plot(x, survival, "o-", color=color, label=label)
    axes[0, 0].axhline(24.794086, ls="--", color="#6f7781", label="Existing adapted D25k (worst)")
    axes[0, 1].axhline(
        condition_summary(baseline["sweep"])["wrist_position_mm"],
        ls="--",
        color="#6f7781",
        label="Existing adapted D25k (moving)",
    )
    for ax, title in zip(
        (axes[0, 0], axes[0, 1], axes[1, 0]),
        (
            "Worst sidestep heading excursion (deg)",
            "Mean wrist position error (mm)",
            "60-second trials survived (of 9)",
        ),
        strict=True,
    ):
        ax.set(title=title, xticks=x, xticklabels=LABELS)
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=9)
    axes[0, 1].legend(fontsize=9)
    axes[1, 0].set(ylim=(-0.5, 9.7), yticks=(0, 3, 6, 9))
    commands = ((0.3, 0, 0), (-0.3, 0, 0), (0, 0.3, 0), (0, -0.3, 0), (0, 0, 0.3), (0, 0, -0.3))
    for offset, conditions, label, color in (
        (-0.18, baseline, "Existing adapted D25k", "#8795a4"),
        (0.18, reviews["F_end"], "Fresh F60k", "#c76b25"),
    ):
        rows = {tuple(r["command"]): r for r in conditions["sweep"]["rows"]}
        axes[1, 1].bar(
            np.arange(6) + offset, [rows[c]["command_ratio"] for c in commands], width=0.35, label=label, color=color
        )
    axes[1, 1].axhline(1, color="#555555", ls=":")
    axes[1, 1].set(
        title="Actual / commanded speed or turn rate, moving wrists",
        xticks=np.arange(6),
        xticklabels=("Forward", "Back", "Left", "Right", "Turn L", "Turn R"),
        ylim=(0, 1.1),
    )
    axes[1, 1].legend(fontsize=9)
    axes[1, 1].grid(axis="y", alpha=0.2)
    fig.suptitle(
        "Fresh A–F paper-setting retry: 210k iterations completed\nNominal diagnostics, seed 104729; survival is separate from tracking quality",
        fontsize=14,
    )
    fig.savefig(root / "evaluation_summary.png", dpi=170)
    plt.close(fig)

    lines = [
        "# Fresh paper-setting retry: final evaluation",
        "",
        "Evaluated **2026-12-02 (Asia/Shanghai)**. The independent A→F run completed all **210,000 iterations / 860.16 million transitions** in **6 h 47 min 23 s**, including the diagnostic/audit overhead. It started 2026-12-01 18:42 and finished 2026-12-02 01:29. None of A/B/C's early-stop criteria triggered.",
        "",
        "**It learned walking, but the final checkpoint still has substantial lateral heading drift and undertracks lateral speed and turns.** F60k survives 18/18 fixed-command trials. It is not a successful exact reproduction of the paper, nor a qualified replacement for the existing adapted D25k policy.",
        "",
        "Final checkpoint: [training/stage_F.pt](training/stage_F.pt), stage F60,000, cumulative 210,000. SHA-256: `"
        + audit["stages"]["F"]["sha256"]
        + "`.",
        "",
        "![Evaluation summary](evaluation_summary.png)",
        "",
        "## Protocol and verification",
        "",
        "Seven snapshots × two wrist conditions × nine commands = **126 trials**. Each nominal trial lasts 60 s, with the first second omitted from metrics. The command set is stand; forward 0.15/0.30/0.50 m/s; backward 0.30 m/s; left/right 0.30 m/s; left/right turn 0.30 rad/s. Wrists either hold fixed H0 targets or follow the existing analytic sweep. Seed 104729, pelvis height command 0.73 m, observation noise and domain randomization disabled for evaluation.",
        "",
        "This review recomputed all 14 saved evaluations from their traces and rechecked their checkpoint hashes, finite values, survival masks, wrist metrics, rewards and pose-derived velocity. It also recomputed the two saved adapted-D25k reference evaluations. The completed training audit verifies source archives, configuration, stage budgets and finite metrics. These are single-seed nominal diagnostics, not hardware tests or the authors' original task recordings.",
        "",
        "Wrist table entries average both wrists over the six principal moving commands (four translations and two turns). Survival includes all nine commands. Heading is the largest unwrapped yaw excursion during either zero-yaw sidestep, omitting warmup; it is not the intended rotation during a turn.",
        "",
        "## Progress across stages",
        "",
        "| Checkpoint | Cumulative iterations | Survival held / moving | Worst side heading held / moving | Wrist held mm / deg | Wrist moving mm / deg | Strict passes held / moving |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, label, counter in zip(ORDER, LABELS, COUNTERS, strict=True):
        h, s = (condition_summary(reviews[name][w]) for w in ("holding", "sweep"))
        survival = [sum(r["survived"] for r in reviews[name][w]["rows"]) for w in ("holding", "sweep")]
        passes = [reviews[name][w]["engineering_acceptance"]["passed_commands"] for w in ("holding", "sweep")]
        side = (
            f"{h['worst_sidestep_heading_deg']:.2f}° / {s['worst_sidestep_heading_deg']:.2f}°"
            if name != "C_end"
            else f"{h['worst_sidestep_heading_deg']:.2f}° / incomplete"
        )
        moving = f"{s['wrist_position_mm']:.2f} / {s['wrist_orientation_deg']:.2f}" if name != "C_end" else "incomplete"
        lines.append(
            f"| {label} | {counter:,} | {survival[0]}/9 / {survival[1]}/9 | {side} | {h['wrist_position_mm']:.2f} / {h['wrist_orientation_deg']:.2f} | {moving} | {passes[0]}/7 / {passes[1]}/7 |"
        )
    lines += [
        "",
        "Strict passes use the existing engineering checks: full survival, alternating steps, ≥80% commanded speed/turn rate, ≤10° heading excursion for translation, and standing-drift check. These are local targets, not paper success thresholds. The denominator is seven required commands; forward 0.15/0.50 are additional diagnostics.",
        "",
        "C20k survives every held-wrist test; moving wrists are outside C's training task and all nine transfer probes terminate early, so their partial heading/wrist errors are not ranked. D25k, D50k and E30k each fail **standing with moving wrists**; their other 17 trials survive. E60k, F30k and F60k survive all 18. Total survival across checkpoints is 114/126.",
        "",
        "E increases worst sidestep heading to 196.41°. F60k reduces it to 119.41° (39% below E60k), but that is still excessive. Moving-wrist error worsens from D50k's 3.11 mm to E60k's 8.77 mm and stays at 8.55 mm in F60k. D50k's better moving-wrist precision does not erase its standing-sweep failure. Completing F does not automatically fix command tracking.",
        "",
        "## Final F60k command tracking with moving wrists",
        "",
        "| Command | Actual along-command speed / yaw rate | Fraction of command | Heading excursion for translations |",
        "|---|---:|---:|---:|",
    ]
    for r in reviews["F_end"]["sweep"]["rows"]:
        c = r["command"]
        if not any(c):
            continue
        turning = bool(c[2])
        actual = r["mean_yaw_rate_rad_s"] if turning else r["velocity_along_command_m_s"]
        unit = "rad/s" if turning else "m/s (along command)"
        head = "n/a: intentional turn" if turning else f"{r['peak_heading_excursion_deg']:.2f}°"
        lines.append(f"| `{c}` | {actual:.3f} {unit} | {r['command_ratio']:.1%} | {head} |")
    lines += [
        "",
        "Forward tracking is close to the requested speed; backwards reaches about 81%, sidesteps 56–57%, and turns 51–52%. Both turning directions undertrack; the large total heading change during a commanded turn must not be mistaken for unintended drift.",
        "",
        "## Comparison with the existing adapted D25k",
        "",
        "The existing selected checkpoint is a different lineage with changed C rewards/history, smaller environment/batch settings and beta2 0.999; it is not the fresh D25k row above. This is a policy-performance comparison, not a controlled causal ablation.",
        "",
        "| Metric | Existing adapted D25k | Fresh F60k |",
        "|---|---:|---:|",
    ]
    for label, conditions in (("Existing", baseline), ("Fresh", reviews["F_end"])):
        data[label] = {w: condition_summary(r) for w, r in conditions.items()}
    lines.append("| Survival | 18/18 | 18/18 |")
    for metric, w, title in (
        ("worst_sidestep_heading_deg", None, "Worst side heading, degrees"),
        ("wrist_position_mm", "holding", "Held-wrist position, mm"),
        ("wrist_position_mm", "sweep", "Moving-wrist position, mm"),
    ):
        values = [
            max(v[metric] for v in data[label].values()) if w is None else data[label][w][metric]
            for label in ("Existing", "Fresh")
        ]
        lines.append(f"| {title} | {values[0]:.2f} | {values[1]:.2f} |")
    lines += [
        "",
        "Fresh F60k improves speed/turn response and held-wrist precision, while the existing D25k remains markedly better on lateral heading and moving-wrist position. F60k does not satisfy the existing D25k regression/promotion rule. **The selected working checkpoint is unchanged; no training was started by this evaluation.**",
        "",
        "Remaining regression reasons: " + "; ".join(comparison["failures"]) + ".",
        "",
        "## Videos",
        "",
        "These are separate one-environment recordings of the exact F60k checkpoint, with deterministic policy actions, the moving-wrist sweep, RGB target axes, a fixed-world-azimuth external camera and measured speed/yaw overlays. The wrist camera uses the measured right wrist, with no stabilization or physical camera payload. No heading controller is added. Native termination stops the recording immediately and preserves its terminal frame; no auto-reset is shown.",
        "",
    ]
    for scenario, label in (
        ("directions", "Four directions, starts/stops and both turns"),
        ("left_sidestep", "Sustained left sidestep, zero yaw command"),
    ):
        relative = f"videos/{scenario}"
        if scenario == "left_sidestep" and (root / "videos/open_area/left_sidestep/report.json").exists():
            relative = "videos/open_area/left_sidestep"
        report_path = root / relative / "report.json"
        if report_path.exists():
            r = json.loads(report_path.read_text())
            links = f"[external view]({relative}/inspection.mp4)"
            if r["wrist_camera"]:
                links += f" · [external + wrist camera]({relative}/with_wrist_camera.mp4)"
            lines += [
                f"- **{label}:** {links}. "
                f"{r['video_duration_s']:.2f} s, survived: {r['survived']}; peak command-relative heading error {r['peak_heading_error_deg']:.1f}°. "
                f"[Trace and recording details]({relative}/report.json)."
            ]
        else:
            lines.append(f"- {label}: recording pending.")
    lines += [
        "",
        "The changing-command video has 0.6 s smooth transitions; the sustained sidestep begins directly at +0.30 m/s, as in the fixed-command test. Video heading error includes the first second and is relative to integrated yaw commands; it is distinct from the warmup-masked fixed-command metric. Rendering and one-env physics can produce a different trajectory from the nine-env evaluation.",
        "",
        "The sustained sidestep uses an open scene to keep the robot visible throughout its path. The earlier recording with decorative walls is retained under `videos/left_sidestep/`; its last frames are obscured by those nonphysical walls. [Recording provenance](videos/provenance.json) records this framing change. The selected open-area video keeps the same policy, seed and command protocol.",
        "",
        "[Training settings and remaining paper differences](../../docs/PAPER_SETTING_RETRY.md) · [Training audit](audit.json) · [Recomputed evaluation audit](evaluation_review.json) · [Exact run commands](study.json).",
        "",
    ]
    (root / "EVALUATION_REPORT.md").write_text("\n".join(lines))
    print(json.dumps({"report": str(root / "EVALUATION_REPORT.md"), "final_vs_baseline": comparison}, indent=2))


if __name__ == "__main__":
    main()
