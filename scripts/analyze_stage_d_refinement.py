#!/usr/bin/env python3
"""Audit the frozen-D25k study and preserve the best eligible Stage E candidate."""

import argparse
import hashlib
import json
import math
import shutil
import sys
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_stage_d_comparison import atomic_json, digest

from resgac.tasks.directional_evaluation import directional_review
from resgac.tasks.evaluation import error_metrics
from resgac.tasks.locomotion_metrics import REQUIRED_COMMANDS, locomotion_trial
from resgac.tasks.stage_d_selection import RULE, select_candidate


def finite_tree(value):
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite_tree(v) for v in value.values())
    if isinstance(value, list | tuple):
        return all(finite_tree(v) for v in value)
    return not isinstance(value, float) or math.isfinite(value)


def inspect_evaluation(record):
    assert record["state"] == "completed" and record["exit_code"] == 0
    path = Path(record["report"])
    report = json.loads(path.read_text())
    assert report["state"] == "completed" and report["policy_command_inputs_verified"]
    assert report["checkpoint_sha256"] == digest(record["checkpoint"])
    trace = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
    quality = torch.load(path.with_suffix(".quality.pt"), map_location="cpu", weights_only=True)
    assert finite_tree(trace) and finite_tree(quality)
    assert trace["mask"].shape == (3000, 9)
    review = directional_review(report, trace)
    assert review == json.loads(path.with_name(path.stem + "_review.json").read_text())
    for index, trial in enumerate(report["trials"]):
        mask = trace["mask"][:, index]
        assert int(mask.sum()) == trial["valid_samples"]
        if trial["survived"]:
            assert int(mask.sum()) == 2950
        if not mask.any():
            continue
        motion = locomotion_trial(trace, index, trial["command"], trial["survived"])
        saved = report["locomotion_trials"][index]
        for key in ("mean_base_velocity_body_m_s", "velocity_along_command_m_s", "mean_yaw_rate_rad_s"):
            if motion.get(key) is not None:
                assert np.allclose(motion[key], saved[key], atol=1e-7)
        hand = error_metrics(trace["eef_error"][:, index : index + 1], trace["mask"][:, index : index + 1])
        for key, value in hand.items():
            assert math.isclose(value, trial["hand_tracking"][key], abs_tol=1e-6)
        for key, values in trace["reward_terms"].items():
            assert math.isclose(float(values[mask, index].mean()), trial["mean_reward_terms"][key], abs_tol=1e-6)
    audit = {
        "checkpoint_sha256": report["checkpoint_sha256"],
        "trace_metrics_recomputed": True,
        "valid_samples": trace["mask"].sum(0).tolist(),
        "artifact_sha256": {suffix: digest(path.with_suffix(suffix)) for suffix in (".json", ".pt", ".quality.pt")},
    }
    return review, audit


def plot(root, candidates, selection, logs):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for branch, color in (("control", "#1976a3"), ("targeted", "#d17a25")):
        iterations = [25000, 27500, 30000, 32500, 35000]
        names = ["initial_D25000"] + [f"{branch}_D{i}" for i in iterations[1:]]
        heading, position, speed = [], [], []
        for name in names:
            a = selection["assessments"][name]
            heading.append(a["worst_sidestep_heading_deg"] if a["worst_sidestep_heading_deg"] is not None else np.nan)
            moving = [{tuple(r["command"]): r for r in candidates[name][w]["rows"]} for w in ("holding", "sweep")]
            hand = [r[c]["hand_tracking"].get("position_mm_mean") for r in moving for c in REQUIRED_COMMANDS if any(c)]
            ratios = [r[c]["command_ratio"] for r in moving for c in REQUIRED_COMMANDS if any(c)]
            position.append(float(np.mean(hand)) if all(v is not None for v in hand) else np.nan)
            speed.append(min(ratios) if all(v is not None for v in ratios) else np.nan)
        for ax, values in zip(axes[0], (heading, position, speed), strict=True):
            ax.plot(iterations, values, "o-", color=color, label=branch)
        for ax, key, scale in zip(
            axes[1], ("mean_episode_length", "moving_velocity_error", "critic_loss"), (0.02, 1, 1), strict=True
        ):
            records = [r for r in logs[branch] if key in r]
            values = np.array([r[key] * scale for r in records])
            window = min(5, len(values))
            ax.plot(
                [r["stage_iteration"] for r in records][window - 1 :],
                np.convolve(values, np.ones(window) / window, mode="valid"),
                color=color,
            )
    titles = (
        "Worst sidestep heading, both conditions (deg)",
        "Mean wrist position, both conditions (mm)",
        "Weakest moving command ratio, both conditions",
        "Training mean episode duration (s)",
        "Training velocity error (different mixtures)",
        "Training critic loss",
    )
    for ax, title in zip(axes.flat, titles, strict=True):
        ax.set(title=title, xlabel="Stage D counter (starts at 25k)")
        ax.grid(alpha=0.18)
    axes[0, 0].axhline(10, color="#be123c", ls=":")
    axes[0, 2].axhline(0.8, color="#be123c", ls=":")
    axes[0, 0].legend(frameon=False)
    fig.suptitle(
        f"Frozen D25k sampling experiment — selected: {selection['selected']}\nNominal tests; curve points may fail the selection constraints",
        fontsize=14,
    )
    fig.savefig(root / "comparison.png", dpi=160)
    plt.close(fig)


def write_report(root, selection, candidates):
    chosen = selection["selected"]
    lines = [
        "# Frozen-D25k experiment and Stage E checkpoint selection",
        "",
        f"**Selected: {chosen}.** Two matched continuations each completed 10,000 additional D iterations. All 18 checkpoint/condition evaluations completed; each contains nine 60-second trials. Stage E has not started.",
        "",
        "Both branches hold every task/reward parameter at original D25k. Control retains original command sampling; targeted increases straight forward/backward and lateral commands. The only configured training difference is command sampling. Network, optimizer, normalizers and RNG resume from identical D25k; simulation and replay restart.",
        "",
        "| Candidate | Eligible | Worst side heading (deg) | Holding wrist mm / deg | Moving wrist mm / deg |",
        "|---|---|---:|---:|---:|",
    ]

    def fmt(value):
        return "n/a" if value is None else f"{value:.2f}"

    for name, a in selection["assessments"].items():
        cells = []
        for wrist in ("holding", "sweep"):
            s = a["conditions"].get(wrist, {})
            cells.append(f"{fmt(s.get('wrist_position_mm'))} / {fmt(s.get('wrist_orientation_deg'))}")
        lines.append(
            f"| {name} | {'yes' if a['eligible'] else 'no'} | {fmt(a['worst_sidestep_heading_deg'])} | {cells[0]} | {cells[1]} |"
        )
    lines += [
        "",
        "Eligibility requires 18/18 full-duration survival, alternating steps in all moving trials, acceptable standing drift, every required moving speed/turn ratio at least 90% of the starting policy, mean wrist position ≤ max(5 mm, 110% of baseline) and orientation ≤ max(1.5°, 110% of baseline) per condition, and forward/backward peak heading ≤ max(10°, baseline + 5°). Rank eligible candidates by worst left/right heading across both wrist conditions, then mean position error. These rules were recorded before full training.",
        "",
        "The 90% speed criterion limits regression from the starting policy; it does not establish accurate velocity tracking. The stricter existing targets remain 80% of commanded speed and ≤10° translation heading. Wrist means cover both wrists and the six required moving commands; additional 0.15/0.5 m/s forward probes participate in survival/stepping checks.",
        "",
        "## Rejected candidates",
        "",
    ]
    for name, a in selection["assessments"].items():
        if not a["eligible"]:
            lines.append(f"- **{name}:** {'; '.join(a['failures'])}.")
    lines += ["", "## Selected policy", ""]
    if chosen:
        lines += [
            f"Exact weights copied to [selected_for_stage_e.pt](selected_for_stage_e.pt), SHA-256 `{selection['selected_checkpoint_sha256']}`.",
            "",
            f"Source: `{selection['selected_source']}`. D counter {selection['selected_stage_iteration']:,}; cumulative counter {selection['selected_total_steps']:,}.",
            "",
            "| Condition | Survived | Strict engineering checks | Forward / backward / left / right speed (m/s) | Left / right turn (rad/s) |",
            "|---|---:|---:|---:|---:|",
        ]
        for wrist, review in candidates[chosen].items():
            rows = {tuple(r["command"]): r for r in review["rows"]}
            speeds = [
                rows[c]["velocity_along_command_m_s"] for c in ((0.3, 0, 0), (-0.3, 0, 0), (0, 0.3, 0), (0, -0.3, 0))
            ]
            turns = [rows[c]["mean_yaw_rate_rad_s"] * math.copysign(1, c[2]) for c in ((0, 0, 0.3), (0, 0, -0.3))]
            lines.append(
                f"| {wrist} | {sum(r['survived'] for r in rows.values())}/9 | {review['engineering_acceptance']['passed_commands']}/7 | {' / '.join(f'{v:.3f}' for v in speeds)} | {' / '.join(f'{v:.3f}' for v in turns)} |"
            )
        if chosen == "initial_D25000":
            lines += [
                "",
                "Neither continuation produced an eligible improvement over the unchanged D25k under the prespecified rule. The original checkpoint is retained; newer does not mean better.",
            ]
        else:
            before = selection["assessments"]["initial_D25000"]["worst_sidestep_heading_deg"]
            after = selection["assessments"][chosen]["worst_sidestep_heading_deg"]
            lines += [
                "",
                f"Worst sidestep heading changes from {before:.2f}° to {after:.2f}° ({100 * (1 - after / before):.1f}% reduction) while meeting the regression limits.",
            ]
    lines += [
        "",
        "## Audit and handoff",
        "",
        "Source archives, common starting checkpoint, all checkpoint/optimizer tensors, fixed effective parameters, finite training metrics and final counters were verified. All 18 evaluation reviews were regenerated from traces; pose-derived speeds, wrist errors and reward means match saved reports. Full assessments, failures and hashes are in [selection.json](selection.json).",
        "",
        "This is one training seed and nominal, fixed-height, constant-command testing. It does not establish randomized robustness, hardware readiness, or success in Stage E. Selection identifies a starting candidate; Stage E itself requires separate authorization. [stage_e_handoff.json](stage_e_handoff.json) records the selected checkpoint and explicit baseline profile overrides needed to leave the D-only profiles.",
        "",
        "[Experiment protocol](../../docs/STAGE_D_REFINEMENT.md) · [Comparison chart](comparison.png) · [Study progress](REPORT.md)",
        "",
    ]
    (root / "SELECTION_REPORT.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/stage_d_refinement"))
    args = parser.parse_args()
    root = args.output.resolve()
    torch.set_num_threads(4)
    study = json.loads((root / "study.json").read_text())
    assert study["state"] == "completed" and study["selection_rule"] == RULE
    assert digest(root / "initial.pt") == study["initial_sha256"]
    for archive_path in (root / "source.zip", *(root / b / "resume_source.zip" for b in ("control", "targeted"))):
        with zipfile.ZipFile(archive_path) as archive:
            assert all(hashlib.sha256(archive.read(p)).hexdigest() == h for p, h in study["source_sha256"].items())
    candidates, evaluation_audit, checkpoints, logs, configs = {}, {}, {"initial_D25000": root / "initial.pt"}, {}, []
    candidates["initial_D25000"] = {}
    for wrist, record in study["initial_evaluations"].items():
        candidates["initial_D25000"][wrist], evaluation_audit[f"initial_{wrist}"] = inspect_evaluation(record)
    for branch in ("control", "targeted"):
        job = study["jobs"][branch]
        assert job["state"] == "completed" and job["exit_code"] == 0
        cfg = json.loads((root / branch / "resume_config.json").read_text())
        assert cfg["resume_checkpoint_sha256"] == study["initial_sha256"]
        configs.append({k: v for k, v in cfg["arguments"].items() if k not in ("run_dir", "command_profile")})
        logs[branch] = [json.loads(line) for line in (root / branch / "metrics.jsonl").read_text().splitlines()]
        assert finite_tree(logs[branch]) and logs[branch][-1]["stage_iteration"] == 35000
        assert all(r["effective_stage_parameters"] == study["frozen_parameters"] for r in logs[branch])
        for iteration in study["evaluation_iterations"]:
            name = f"{branch}_D{iteration}"
            checkpoint = root / branch / f"checkpoint_D_{iteration}.pt"
            checkpoints[name] = checkpoint
            cp = torch.load(checkpoint, map_location="cpu", weights_only=True)
            assert finite_tree(cp)
            meta = cp["metadata"]
            assert meta["stage_iteration"] == iteration and meta["total_steps"] == iteration + 35000
            assert meta["curriculum_profile"] == "frozen_d25k" and meta["command_profile"] == job["command_profile"]
            assert (
                json.loads(json.dumps(meta["effective_stage_parameters"])) == study["frozen_parameters"]
                and meta["reward_profile"] == "baseline"
            )
            candidates[name] = {}
            for wrist in ("holding", "sweep"):
                candidates[name][wrist], evaluation_audit[f"{name}_{wrist}"] = inspect_evaluation(
                    job["evaluations"][f"{iteration}_{wrist}"]
                )
        final = torch.load(root / branch / "stage_D.pt", map_location="cpu", weights_only=True)
        for component in ("actor", "critic", "target", "actor_norm", "critic_norm"):
            for key, value in cp[component].items():
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(value, final[component][key], rtol=0, atol=0)
    assert configs[0] == configs[1]
    selection = select_candidate(candidates, candidates["initial_D25000"])
    selection.update(
        evaluation_audit=evaluation_audit,
        source_archives_verified=True,
        training_configuration_verified=True,
        checkpoint_sha256={n: digest(p) for n, p in checkpoints.items()},
        stage_e_state="not_started",
    )
    chosen = selection["selected"]
    if chosen is None:
        atomic_json(root / "selection.json", selection)
        raise RuntimeError("No candidate satisfies the prespecified checks; no E checkpoint copied")
    source = checkpoints[chosen]
    target = root / "selected_for_stage_e.pt"
    temporary = target.with_suffix(".tmp")
    shutil.copy2(source, temporary)
    temporary.replace(target)
    assert digest(target) == digest(source)
    meta = torch.load(source, map_location="cpu", weights_only=True)["metadata"]
    selection.update(
        selected_source=str(source),
        selected_copy=str(target),
        selected_checkpoint_sha256=digest(target),
        selected_stage_iteration=meta["stage_iteration"],
        selected_total_steps=meta["total_steps"],
    )
    atomic_json(root / "selection.json", selection)
    atomic_json(
        root / "stage_e_handoff.json",
        {
            "state": "not_started",
            "checkpoint": str(target),
            "sha256": digest(target),
            "source": str(source),
            "selected_candidate": chosen,
            "source_stage_iteration": meta["stage_iteration"],
            "source_total_steps": meta["total_steps"],
            "required_resume_profile_arguments": [
                "--start-stage",
                "E",
                "--end-stage",
                "E",
                "--curriculum-profile",
                "baseline",
                "--command-profile",
                "baseline",
                "--reward-profile",
                "baseline",
            ],
            "reason": "The frozen curriculum and targeted sampler are restricted to D. Explicit baseline profiles allow the existing E regime; training has not been launched.",
        },
    )
    plot(root, candidates, selection, logs)
    write_report(root, selection, candidates)
    print(
        json.dumps(
            {
                "selected": chosen,
                "checkpoint": str(target),
                "worst_sidestep_heading_deg": selection["assessments"][chosen]["worst_sidestep_heading_deg"],
                "stage_e": "not_started",
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
