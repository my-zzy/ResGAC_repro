#!/usr/bin/env python3
"""Audit E checkpoints and determine whether the nominal continuation gate passes."""

import argparse
import hashlib
import json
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
from analyze_stage_d_refinement import finite_tree, inspect_evaluation
from run_stage_d_comparison import atomic_json, digest

from resgac.tasks.locomotion_metrics import REQUIRED_COMMANDS
from resgac.tasks.stage_d_selection import condition_summary
from resgac.tasks.stage_e_selection import RULE, select_stage_e


def response_metrics(conditions, baseline):
    relative = []
    for wrist, review in conditions.items():
        rows = {tuple(r["command"]): r for r in review["rows"]}
        original = {tuple(r["command"]): r for r in baseline[wrist]["rows"]}
        for command in REQUIRED_COMMANDS:
            if any(command) and rows[command]["command_ratio"] is not None:
                relative.append(rows[command]["command_ratio"] / original[command]["command_ratio"])
    return min(relative) if relative else None


def plot(root, candidates, baseline, decision):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    entries = [("D25k", 0, baseline)] + [(name, int(name[1:]), conditions) for name, conditions in candidates.items()]
    x = [it for _, it, _ in entries]
    for wrist, color in [("holding", "#1976a3"), ("sweep", "#d17a25")]:
        summaries = []
        for _, _, conditions in entries:
            try:
                summaries.append(condition_summary(conditions[wrist]))
            except (TypeError, KeyError):
                summaries.append({})
        for ax, key in [
            (axes[0, 0], "wrist_position_mm"),
            (axes[0, 1], "wrist_orientation_deg"),
            (axes[1, 0], "worst_sidestep_heading_deg"),
        ]:
            ax.plot(x, [s.get(key, np.nan) for s in summaries], "o-", color=color, label=wrist)
    ratios = [response_metrics(c, baseline) for _, _, c in entries]
    axes[1, 1].plot(x, ratios, "o-", color="#64748b")
    heading_limit = 1.1 * max(condition_summary(v)["worst_sidestep_heading_deg"] for v in baseline.values())
    axes[1, 0].axhline(heading_limit, ls=":", color="#be123c", label="Promotion limit")
    axes[1, 1].axhline(0.9, ls=":", color="#be123c")
    for ax, title in zip(
        axes.flat,
        [
            "Mean wrist position error (mm)",
            "Mean wrist orientation error (deg)",
            "Worst left/right heading excursion (deg)",
            "Weakest speed/turn response relative to D25k",
        ],
        strict=True,
    ):
        ax.set(title=title, xlabel="Stage E iteration (0 = D25k reference)")
        ax.grid(alpha=0.2)
    axes[0, 0].legend(frameon=False)
    axes[1, 0].legend(frameon=False)
    full_budget = max(x) == 60000
    fig.suptitle(
        f"Stage E {'60k budget completed' if full_budget else 'nominal pilot'} — selected: {decision['selected']}\n"
        + (
            "Diagnostic checkpoint comparison after full-budget training"
            if full_budget
            else "All gates must pass before extending training"
        ),
        fontsize=14,
    )
    fig.savefig(root / "comparison.png", dpi=160)
    plt.close(fig)


def report(root, study, decision, candidates, baseline):
    promote = decision["continue_stage_e"]
    chosen = decision["selected"]
    full_budget = study["target_stage_iteration"] == 60000
    lines = [
        "# Stage E continuation: evaluation after the full 60k budget"
        if full_budget
        else "# Stage E pilot: evaluation and continuation decision",
        "",
        f"**E60k budget complete. Selected checkpoint: {chosen}.**"
        if full_budget
        else f"**Decision: {'continue Stage E from ' + chosen if promote else 'retain original D25k; do not extend Stage E'}.**",
        "",
        f"The run advanced E{study['starting_stage_iteration']} → E{study['target_stage_iteration']}, adding {study['target_stage_iteration'] - study['starting_stage_iteration']:,} iterations. It used the repository's baseline E rewards and command sampling with the corrected G1 contract. Stage F was not launched.",
        "",
        "The reference consists of the previously verified D25k held/moving-wrist tests. Their checkpoint, traces and simulator/evaluator source hashes match; they were reused, not rerun. Each new E checkpoint received nine fresh 60-second tests in each wrist condition. No observation noise or domain randomization was applied during evaluation; training retained both.",
        "",
        "| Candidate | Promotion gate | Worst side heading | Minimum response / baseline | Holding wrist mm / deg | Moving wrist mm / deg |",
        "|---|---|---:|---:|---:|---:|",
    ]

    def fmt(x):
        return "n/a" if x is None else f"{x:.2f}"

    all_cases = {"initial_D25000": baseline, **candidates}
    for name, conditions in all_cases.items():
        if name == "initial_D25000":
            summaries = {w: condition_summary(v) for w, v in conditions.items()}
            eligible = "reference"
            peak = max(s["worst_sidestep_heading_deg"] for s in summaries.values())
        else:
            a = decision["assessments"][name]
            summaries = a["conditions"]
            eligible = "pass" if a["eligible"] else "fail"
            peak = a["worst_sidestep_heading_deg"]
        cells = []
        for w in ["holding", "sweep"]:
            s = summaries.get(w, {})
            cells.append(f"{fmt(s.get('wrist_position_mm'))} / {fmt(s.get('wrist_orientation_deg'))}")
        lines.append(
            f"| {name} | {eligible} | {fmt(peak)}° | {fmt(response_metrics(conditions, baseline))} | {cells[0]} | {cells[1]} |"
        )
    survived = sum(r["survived"] for c in candidates.values() for review in c.values() for r in review["rows"])
    total = sum(len(review["rows"]) for c in candidates.values() for review in c.values())
    lines += [
        "",
        f"Fresh E-checkpoint survival: **{survived}/{total} trials**. Wrist summaries average both wrists over the six required moving commands. The two extra forward-speed probes participate in survival/stepping checks.",
        "",
        "## Prespecified promotion rule",
        "",
        "Require full survival in both conditions, alternating steps, acceptable standing drift, every required moving speed/turn response ≥90% of D25k, and worst left/right heading across both conditions ≤110% of D25k (27.2735°). Mean wrist position must improve in each condition; mean orientation error may increase by no more than 10%. Retain the previous forward/backward heading guard: max(10°, D25k peak + 5°), separately per command and condition. Eligible checkpoints rank by average wrist position error, with worst side heading as a tie-breaker.",
        "",
        "These are relative promotion limits, not absolute walking success: D25k itself undershoots commands and exceeds the existing 10° heading target.",
        "",
        "## Checkpoint failures",
        "",
    ]
    for name, a in decision["assessments"].items():
        lines.append(f"- **{name}:** {'; '.join(a['failures']) or 'all checks pass'}.")
    lines += [
        "",
        "## Selection and next action",
        "",
        f"Selected bytes: [selected.pt](selected.pt), SHA-256 `{decision['selected_sha256']}`. Stored stage/counter: {decision['selected_metadata']['stage']}{decision['selected_metadata']['stage_iteration']}; cumulative {decision['selected_metadata']['total_steps']:,}.",
        "",
    ]
    if full_budget:
        lines += [
            "The requested E60k budget is complete. Interim gate failures did not stop training. Review the complete checkpoint history before choosing repairs or subsequent training; neither is launched automatically.",
            "",
        ]
    elif promote:
        lines += [
            "The nominal pilot gate passed. Continue from the selected E checkpoint toward the E60k target using the same settings and periodic evaluations. Preserve D25k and keep applying the regression checks; this pilot does not guarantee later improvement.",
            "",
        ]
    else:
        lines += [
            "No E checkpoint met all agreed checks. Keep D25k as the working policy and do not spend the remaining E budget on this recipe. The per-command failures above identify which walking/precision tradeoffs need a separate intervention. Finishing the E budget alone would not resolve this evidence of regression.",
            "",
        ]
    lines += [
        "## Audit and limits",
        "",
        "All checkpoint/optimizer tensors and training metrics are finite. Source archives, starting checkpoint, exact E parameters, numbered/final weights and counters were verified. Reports were regenerated from traces, cross-checking pose-derived speeds, wrist errors and reward means. Detailed hashes and failures are saved in [decision.json](decision.json).",
        "",
        "This is one training seed and nominal fixed-height, constant-command evaluation. It does not establish performance for command transitions, varied heights, disturbances or hardware. Training returns are not used to compare D and E because their reward definitions differ.",
        "",
        ("[Protocol](../../docs/STAGE_E_60K.md)" if full_budget else "[Protocol](../../docs/STAGE_E_PILOT.md)")
        + " · [Progress](REPORT.md) · [Comparison chart](comparison.png)",
        "",
    ]
    (root / "EVALUATION_REPORT.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/stage_e_pilot"))
    args = parser.parse_args()
    root = args.output.resolve()
    torch.set_num_threads(4)
    study = json.loads((root / "study.json").read_text())
    assert study["state"] == "completed" and study["selection_rule"] == RULE
    assert (
        digest(root / "initial.pt") == study["initial_sha256"]
        and digest(root / "baseline_D25000.pt") == study["baseline_sha256"]
    )
    for path in (root / "source.zip", root / "training/resume_source.zip"):
        with zipfile.ZipFile(path) as archive:
            assert all(hashlib.sha256(archive.read(p)).hexdigest() == h for p, h in study["source_sha256"].items())
    cfg = json.loads((root / "training/resume_config.json").read_text())
    assert cfg["resume_checkpoint_sha256"] == study["initial_sha256"]
    for key in ("command_profile", "curriculum_profile", "reward_profile"):
        assert cfg["arguments"][key] == "baseline"
    assert cfg["arguments"]["start_stage"] == ("E" if study["starting_stage"] != "E" else None)
    logs = [json.loads(line) for line in (root / "training/metrics.jsonl").read_text().splitlines()]
    assert finite_tree(logs) and logs[-1]["stage_iteration"] == study["target_stage_iteration"]
    assert logs[-1]["total_steps"] == study["target_total_steps"]
    assert all(r["effective_stage_parameters"] == study["effective_stage_parameters"] for r in logs)
    baseline, candidates, audit, checkpoints = {}, {}, {}, {}
    for wrist, ev in study["baseline_evaluations"].items():
        baseline[wrist], audit[f"D25k_{wrist}"] = inspect_evaluation(ev)
    for iteration in study["evaluation_iterations"]:
        name = f"E{iteration}"
        checkpoint = root / "training" / f"checkpoint_E_{iteration}.pt"
        checkpoints[name] = checkpoint
        cp = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert finite_tree(cp)
        m = cp["metadata"]
        assert m["stage"] == "E" and m["stage_iteration"] == iteration
        assert m["total_steps"] == study["starting_total_steps"] + iteration - study["starting_stage_iteration"]
        assert json.loads(json.dumps(m["effective_stage_parameters"])) == study["effective_stage_parameters"]
        assert all(m[k] == "baseline" for k in ("curriculum_profile", "command_profile", "reward_profile"))
        candidates[name] = {}
        for wrist in ("holding", "sweep"):
            candidates[name][wrist], audit[f"{name}_{wrist}"] = inspect_evaluation(
                study["evaluations"][f"{iteration}_{wrist}"]
            )
    final = torch.load(root / "training/stage_E.pt", map_location="cpu", weights_only=True)
    for component in ("actor", "critic", "target", "actor_norm", "critic_norm"):
        for key, value in cp[component].items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(value, final[component][key], rtol=0, atol=0)
    decision = select_stage_e(candidates, baseline)
    decision.update(
        evaluation_audit=audit,
        source_archives_verified=True,
        training_parameters_verified=True,
        checkpoint_sha256={n: digest(p) for n, p in checkpoints.items()},
        baseline_sha256=study["baseline_sha256"],
    )
    chosen = decision["selected"]
    source = checkpoints[chosen] if chosen in checkpoints else root / "baseline_D25000.pt"
    target = root / "selected.pt"
    temporary = target.with_suffix(".tmp")
    shutil.copy2(source, temporary)
    temporary.replace(target)
    assert digest(target) == digest(source)
    selected_meta = torch.load(target, map_location="cpu", weights_only=True)["metadata"]
    decision.update(
        selected_checkpoint=str(target),
        selected_source=str(source),
        selected_sha256=digest(target),
        selected_metadata={k: selected_meta[k] for k in ("stage", "stage_iteration", "total_steps")},
        proposed_target_stage_iteration=60000
        if decision["continue_stage_e"] and study["target_stage_iteration"] < 60000
        else None,
        requested_E_budget_completed=study["target_stage_iteration"] == 60000,
        automatic_further_training=False,
        stage_f_state="not_started",
    )
    atomic_json(root / "decision.json", decision)
    plot(root, candidates, baseline, decision)
    report(root, study, decision, candidates, baseline)
    print(json.dumps({k: decision[k] for k in ("selected", "continue_stage_e", "selected_metadata")}), flush=True)


if __name__ == "__main__":
    main()
