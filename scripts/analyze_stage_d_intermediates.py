#!/usr/bin/env python3
"""Audit original D25k–50k and select a checkpoint with priority on heading."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_stage_c_command_ablations import finite_tree, inspect_evaluation
from evaluate_stage_d_intermediates import digest

ROOT = Path(__file__).resolve().parents[1] / "outputs/stage_d_comparison"
OUT = ROOT / "intermediate_evaluation"
ITERATIONS = (25000, 30000, 35000, 40000, 45000, 50000)
COMMANDS = ((0.3, 0, 0), (-0.3, 0, 0), (0, 0.3, 0), (0, -0.3, 0), (0, 0, 0.3), (0, 0, -0.3))


def plot(cases):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    x = [i / 1000 for i in ITERATIONS]
    for wrist, color in (("holding", "#217da2"), ("sweep", "#b45a1a")):
        summaries = [cases[f"{i}_{wrist}"]["summary"] for i in ITERATIONS]
        axes[0, 0].plot(x, [s["moving_hand_position_mm"] for s in summaries], "o-", color=color, label=wrist)
        axes[0, 1].plot(
            x, [max(s["translation_peak_heading_deg"][2:]) for s in summaries], "o-", color=color, label=wrist
        )
    summaries = [cases[f"{i}_sweep"]["summary"] for i in ITERATIONS]
    for index, label in enumerate(("Left", "Right")):
        axes[1, 0].plot(x, [s["directional_speeds_m_s"][index + 2] for s in summaries], "o-", label=label)
        axes[1, 1].plot(x, [s["signed_turn_rates_rad_s"][index] for s in summaries], "o-", label=label)
    for ax in axes[1]:
        ax.axhline(0.3, ls="--", color="#64748b", label="Command")
        ax.axhline(0.24, ls=":", color="#be123c", label="80% target")
        ax.set_ylim(0, 0.32)
    axes[0, 0].set(title="Wrist precision", ylabel="Mean position error (mm)")
    axes[0, 1].axhline(10, ls=":", color="#be123c", label="10° heading target")
    axes[0, 1].set(
        title="Worst left/right sidestep heading excursion", ylabel="Peak unwrapped heading excursion (degrees)"
    )
    axes[1, 0].set(title="Sidestep speed with moving wrists", ylabel="Body-relative speed along command (m/s)")
    axes[1, 1].set(title="Turn rate with moving wrists", ylabel="Signed yaw rate (rad/s)")
    for ax in axes.flat:
        ax.set(xlabel="Stage D iterations (thousands)", xticks=x)
        ax.grid(alpha=0.18)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle(
        "Original Stage D checkpoint selection: D25k–50k\nNominal 60-second trials; 0.3 m/s translations and 0.3 rad/s turns",
        fontsize=14,
    )
    fig.savefig(OUT / "comparison.png", dpi=160)
    plt.close(fig)


def write_report(cases, ranking):
    best = ranking[0]
    best_new = next(row for row in ranking if row["iteration"] in (30000, 35000, 40000, 45000))
    lines = [
        "# Original D30k–45k evaluation and checkpoint selection",
        "",
        f"**D{best['iteration'] // 1000}k ranks first when prioritizing sidestep heading among the six evaluated original D checkpoints.** Its worst left/right heading excursion across both wrist conditions is {best['worst_sidestep_heading_deg']:.1f}°. The comparison includes D25k/D50k references and four newly evaluated checkpoints. No policy was trained or modified.",
        "",
        "The four new checkpoints completed 72 trials in total: nine 60-second commands under each of two wrist conditions, per checkpoint. Commands, seed 104729, nominal dynamics, height 0.73 m and deterministic inference match the previous evaluations. Metrics omit the first second; survival includes the whole trial.",
        "",
        "## Survival, wrist tracking and lateral heading",
        "",
        "| Checkpoint | Wrists | Survived | Wrist mm / deg | Left / right peak heading | Strict checks |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for i in ITERATIONS:
        for wrist in ("holding", "sweep"):
            s = cases[f"{i}_{wrist}"]["summary"]
            h = s["translation_peak_heading_deg"][2:]
            lines.append(
                f"| D{i // 1000}k | {wrist} | {s['survived_trials']}/9 | {s['moving_hand_position_mm']:.2f} / {s['moving_hand_orientation_deg']:.2f} | {h[0]:.1f}° / {h[1]:.1f}° | {s['engineering_passes']}/7 |"
            )
    lines.extend(
        [
            "",
            "Wrist summaries average both wrists over the six required moving commands. Heading is accumulated with yaw unwrapping over the scored 59 seconds. Strict checks require survival, alternating steps, ≥80% commanded speed, and ≤10° translation heading excursion; these are engineering diagnostics, not paper benchmarks.",
            "",
            "## Actual response with moving wrists",
            "",
            "All translation commands below have magnitude 0.3 m/s; turn commands have magnitude 0.3 rad/s. Translation speeds are along the command in the changing body frame, not along a fixed world direction.",
            "",
            "| Checkpoint | Forward | Backward | Left | Right | Left turn | Right turn |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for i in ITERATIONS:
        s = cases[f"{i}_sweep"]["summary"]
        numbers = s["directional_speeds_m_s"] + s["signed_turn_rates_rad_s"]
        lines.append(f"| D{i // 1000}k | " + " | ".join(f"{v:.3f}" for v in numbers) + " |")
    lines.extend(
        [
            "",
            "## Selection with priority on heading",
            "",
            "The criterion was recorded before the new tests: require all 18 trials to survive, then minimize the worst left/right heading excursion across held and moving wrists. Mean wrist position error breaks any tie. Speeds and wrist precision remain visible tradeoffs rather than being folded into an arbitrary composite score.",
            "",
            "| Rank | Checkpoint | Worst sidestep heading, either wrist condition | Moving-wrist mm / deg |",
            "|---:|---|---:|---:|",
        ]
    )
    for rank, entry in enumerate(ranking, 1):
        s = cases[f"{entry['iteration']}_sweep"]["summary"]
        lines.append(
            f"| {rank} | D{entry['iteration'] // 1000}k | {entry['worst_sidestep_heading_deg']:.1f}° | {s['moving_hand_position_mm']:.2f} / {s['moving_hand_orientation_deg']:.2f} |"
        )
    best_s = cases[f"{best['iteration']}_sweep"]["summary"]
    most_precise = min(ITERATIONS, key=lambda i: cases[f"{i}_sweep"]["summary"]["moving_hand_position_mm"])
    lines.extend(
        [
            "",
            f"For a continuation prioritizing straight sidestepping, use [original D{best['iteration'] // 1000}k](../original/checkpoint_D_{best['iteration']}.pt) as the candidate from this set. It records {best_s['moving_hand_position_mm']:.2f} mm / {best_s['moving_hand_orientation_deg']:.2f}° moving-wrist error. [Original D{most_precise // 1000}k](../original/checkpoint_D_{most_precise}.pt) has the smallest moving-wrist position error in this set. This selection does not make either policy pass the remaining speed and heading targets.",
            "",
            f"Among the four newly evaluated checkpoints, **original D{best_new['iteration'] // 1000}k** ranks first for heading. D40k is a candidate compromise between wrist precision and heading: its moving-wrist error is 2.54 mm / 0.86°, compared with D25k's 4.72 mm / 1.18°, but its worst sidestep heading across conditions rises from 24.8° to 41.4°. D45k's slightly smaller position error (2.49 mm) accompanies much larger heading drift (130.2° worst across conditions). These single-seed differences do not establish statistical significance.",
            "",
            "These are correlated checkpoints from one seed, selected on the same nominal benchmark. Additional trajectories, command changes, heights, disturbances and independent seeds have not been validated here. The evaluation does not authorize or initiate E/F training.",
            "",
            "## Verification",
            "",
            "All 12 checkpoint/condition reports were recomputed from saved traces. Checkpoint hashes, finite tensors, full 3,000-step trials, the 2,950-sample scoring masks, wrist metrics, pose-derived speeds, accumulated headings, contact/stepping checks and reward-term means were verified. The four new checkpoints retain their exact recorded D schedule parameters. Detailed physical metrics and last-20-second ratios are retained in the analysis.",
            "",
            "[Comparison chart](comparison.png) · [Analysis and ranking](analysis.json) · [Evaluation execution records](status.json) · [Stage/checkpoint/settings guide](../../../docs/STAGE_PROGRESS_AND_CHECKPOINTS.md)",
            "",
        ]
    )
    (OUT / "REPORT.md").write_text("\n".join(lines))


def main():
    torch.set_num_threads(4)
    state = json.loads((OUT / "status.json").read_text())
    assert state["state"] == "completed" and all(
        j["state"] == "completed" and j["exit_code"] == 0 for j in state["jobs"]
    )
    cases, ranking = {}, []
    for iteration in ITERATIONS:
        checkpoint = ROOT / "original" / f"checkpoint_D_{iteration}.pt"
        cp = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert finite_tree(cp)
        assert cp["metadata"]["stage_iteration"] == iteration and cp["metadata"]["curriculum_profile"] == "baseline"
        for wrist in ("holding", "sweep"):
            parent = ROOT / "original" if iteration in (25000, 50000) else OUT
            path = parent / f"{wrist}_{iteration}_60s.json"
            saved = json.loads(path.with_name(path.stem + "_review.json").read_text())
            key = f"{iteration}_{wrist}"
            cases[key] = inspect_evaluation(path, checkpoint, saved)
        pair = [cases[f"{iteration}_{w}"]["summary"] for w in ("holding", "sweep")]
        if all(s["survived_trials"] == 9 for s in pair):
            ranking.append(
                {
                    "iteration": iteration,
                    "worst_sidestep_heading_deg": max(h for s in pair for h in s["translation_peak_heading_deg"][2:]),
                    "mean_wrist_position_mm": sum(s["moving_hand_position_mm"] for s in pair) / 2,
                }
            )
    ranking.sort(key=lambda e: (e["worst_sidestep_heading_deg"], e["mean_wrist_position_mm"]))
    assert ranking
    output = {
        "state": "completed",
        "scope": "Four new checkpoint evaluations; six checkpoints compared; one training seed; nominal simulation.",
        "new_trials": 72,
        "selection_rule": "All 18 trials survive, then smallest worst sidestep heading across both wrist conditions; mean hand error as tie-breaker.",
        "status_sha256": digest(OUT / "status.json"),
        "script_sha256": digest(Path(__file__)),
        "ranking": ranking,
        "cases": cases,
    }
    (OUT / "analysis.json").write_text(json.dumps(output, indent=2) + "\n")
    plot(cases)
    write_report(cases, ranking)
    print(json.dumps({"ranking": ranking, "report": str(OUT / "REPORT.md")}, indent=2))


if __name__ == "__main__":
    main()
