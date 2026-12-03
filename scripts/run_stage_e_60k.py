#!/usr/bin/env python3
"""Complete the user's E60k budget, then compare the full E2.5k–60k history."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_stage_d_comparison import atomic_json, digest

PILOT = ROOT / "outputs/stage_e_pilot"
OUT = ROOT / "outputs/stage_e_60k"
SOURCE = PILOT / "training/checkpoint_E_10000.pt"
EXPECTED_SHA = "76590e607d6317669f3b8d9773e70241a110e76b52734b14eb1ce546ed8357c5"


def combined_report():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analyze_stage_d_refinement import inspect_evaluation

    from resgac.tasks.stage_d_selection import condition_summary
    from resgac.tasks.stage_e_selection import select_stage_e

    old = json.loads((PILOT / "study.json").read_text())
    new = json.loads((OUT / "study.json").read_text())
    assert old["state"] == new["state"] == "completed"
    assert new["selection_state"] == "completed" and new["selection_exit_code"] == 0
    assert new["starting_stage_iteration"] == 10000 and new["target_stage_iteration"] == 60000
    assert new["initial_sha256"] == EXPECTED_SHA
    assert old["effective_stage_parameters"] == new["effective_stage_parameters"]
    configs = [json.loads((r / "training/resume_config.json").read_text()) for r in (PILOT, OUT)]
    ignored = {"run_dir", "resume", "start_stage", "iterations_per_stage"}
    assert {k: v for k, v in configs[0]["arguments"].items() if k not in ignored} == {
        k: v for k, v in configs[1]["arguments"].items() if k not in ignored
    }
    baseline, candidates, audit = {}, {}, {}
    for wrist, record in new["baseline_evaluations"].items():
        baseline[wrist], audit[f"baseline_{wrist}"] = inspect_evaluation(record)
    for study in (old, new):
        for iteration in study["evaluation_iterations"]:
            key = f"E{iteration}"
            candidates[key] = {}
            for wrist in ("holding", "sweep"):
                candidates[key][wrist], audit[f"{key}_{wrist}"] = inspect_evaluation(
                    study["evaluations"][f"{iteration}_{wrist}"]
                )
    decision = select_stage_e(candidates, baseline)
    current = json.loads((OUT / "decision.json").read_text())
    # The old pilot had no eligible E snapshot, so including it cannot alter selection.
    assert decision["selected"] == current["selected"]
    decision.update(
        selected_checkpoint=current["selected_checkpoint"],
        selected_sha256=current["selected_sha256"],
        selected_metadata=current["selected_metadata"],
        evaluation_audit=audit,
        requested_E_budget_completed=True,
        additional_training_iterations=50000,
        final_stage_iteration=60000,
        final_total_steps=120000,
        automatic_further_training=False,
        repairs_applied=False,
    )
    atomic_json(OUT / "FULL_HISTORY.json", decision)
    lines = [
        "# Stage E: complete 60k budget and checkpoint history",
        "",
        "**The requested E60k run is complete.** The pilot covered E0–10k; this continuation added 50k iterations from E10k, ending at cumulative 120k. No reward, observation, controller or sampler repair was applied.",
        "",
        f"Selected checkpoint under the existing diagnostic criteria: **{decision['selected']}**. Full-budget training was not stopped by interim gate failures.",
        "",
        "| Checkpoint | Worst side heading (deg) | Holding wrist mm / deg | Moving wrist mm / deg | Diagnostic gates |",
        "|---|---:|---:|---:|---|",
    ]
    all_cases = {"D25k reference": baseline, **candidates}

    def fmt(v):
        return "n/a" if v is None else f"{v:.2f}"

    plot_rows = []
    for name, conditions in all_cases.items():
        try:
            summaries = {w: condition_summary(c) for w, c in conditions.items()}
            peak = max(s["worst_sidestep_heading_deg"] for s in summaries.values())
        except (TypeError, KeyError):
            summaries = {}
            peak = None
        cells = []
        for wrist in ("holding", "sweep"):
            s = summaries.get(wrist, {})
            cells.append(f"{fmt(s.get('wrist_position_mm'))} / {fmt(s.get('wrist_orientation_deg'))}")
        passed = (
            "reference"
            if name == "D25k reference"
            else ("pass" if decision["assessments"][name]["eligible"] else "fail")
        )
        lines.append(f"| {name} | {fmt(peak)} | {cells[0]} | {cells[1]} | {passed} |")
        plot_rows.append((0 if name == "D25k reference" else int(name[1:]), peak, summaries))
    old_survived = sum(r["survived"] for c in list(candidates.values())[:4] for v in c.values() for r in v["rows"])
    new_survived = sum(r["survived"] for c in list(candidates.values())[4:] for v in c.values() for r in v["rows"])
    lines += [
        "",
        f"New continuation survival: **{new_survived}/360 trials**. Earlier pilot survival: **{old_survived}/72**, reused with trace verification. The 18 D25k reference trials are also reused. Every evaluation uses the same nominal 60-second protocol; first second omitted.",
        "",
        "The full trajectory is shown to expose improvement and regression across snapshots. A short poor interval does not establish non-convergence. The existing diagnostic limits compare survival, speed, heading and wrist errors against D25k; they do not certify robustness or paper-level reproduction.",
        "",
        f"Selected copy: [selected.pt](selected.pt), SHA-256 `{decision['selected_sha256']}`. Its metadata is preserved and may identify an earlier E snapshot or the D25k fallback.",
        "",
        "The paper Table II gives D50k and E60k stage budgets. This run completes E60k as requested. Any new repair experiment follows review of this completed history; no repair is automatically launched.",
        "",
        "[Live/final study status](REPORT.md) · [Full audit and criteria](FULL_HISTORY.json) · [History chart](FULL_HISTORY.png) · [Protocol](../../docs/STAGE_E_60K.md)",
        "",
    ]
    (OUT / "FULL_HISTORY.md").write_text("\n".join(lines))
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), layout="constrained")
    xs = [r[0] for r in plot_rows]
    axes[0].plot(xs, [r[1] for r in plot_rows], "o-", color="#64748b")
    limit = max(condition_summary(v)["worst_sidestep_heading_deg"] for v in baseline.values()) * 1.1
    axes[0].axhline(limit, ls=":", color="#be123c", label="Diagnostic limit")
    axes[0].set(ylabel="Worst side heading (deg)")
    axes[0].legend(frameon=False)
    for wrist, color in [("holding", "#1976a3"), ("sweep", "#d17a25")]:
        for ax, key in [(axes[1], "wrist_position_mm"), (axes[2], "wrist_orientation_deg")]:
            ax.plot(xs, [r[2].get(wrist, {}).get(key, float("nan")) for r in plot_rows], "o-", label=wrist, color=color)
    axes[1].set(ylabel="Wrist position error (mm)")
    axes[2].set(ylabel="Wrist orientation error (deg)")
    for ax in axes:
        ax.axvline(10000, color="#9ca3af", ls="--", alpha=0.7)
        ax.set_xlabel("Stage E iteration (0 = D25k reference)")
        ax.grid(alpha=0.2)
    axes[1].legend(frameon=False)
    fig.suptitle(
        "Complete Stage E history: E0–60k\nDashed line marks the resume boundary; no repairs applied", fontsize=14
    )
    fig.savefig(OUT / "FULL_HISTORY.png", dpi=160)
    plt.close(fig)
    path = OUT / "EVALUATION_REPORT.md"
    path.write_text(path.read_text() + "\nFull pilot-plus-continuation history: [FULL_HISTORY.md](FULL_HISTORY.md).\n")
    current.update(
        requested_E_budget_completed=True,
        proposed_target_stage_iteration=None,
        automatic_further_training=False,
        full_history=str(OUT / "FULL_HISTORY.json"),
    )
    atomic_json(OUT / "decision.json", current)
    return decision["selected"]


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT / "study.json").exists():
        raise RuntimeError("This continuation already exists")
    assert digest(SOURCE) == EXPECTED_SHA
    pilot = json.loads((PILOT / "study.json").read_text())
    assert pilot["state"] == "completed" and pilot["selection_state"] == "completed"
    command = [
        sys.executable,
        "scripts/run_stage_e_pilot.py",
        "--output",
        str(OUT),
        "--checkpoint",
        str(SOURCE),
        "--target-iteration",
        "60000",
        "--maximum-hours",
        "6",
    ]
    state = {
        "state": "starting",
        "supervisor_pid": os.getpid(),
        "source": str(SOURCE),
        "source_sha256": EXPECTED_SHA,
        "start_E": 10000,
        "target_E": 60000,
        "additional_iterations": 50000,
        "target_total_steps": 120000,
        "training_settings_changed": False,
        "repairs_applied": False,
        "early_stopping_on_evaluation": False,
        "save_and_evaluate_interval": 2500,
        "command": command,
    }
    atomic_json(OUT / "continuation.json", state)
    process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL)
    state.update(state="running", runner_pid=process.pid)
    atomic_json(OUT / "continuation.json", state)
    stop_requested = False

    def stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True
        if process.poll() is None:
            process.terminate()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    start = time.monotonic()
    code = process.wait()
    state.update(runner_exit_code=code, elapsed_seconds=time.monotonic() - start)
    if code or stop_requested:
        state["state"] = "stopped" if stop_requested else "failed"
    else:
        try:
            state["selected"] = combined_report()
            state["state"] = "completed"
        except Exception as error:
            state.update(state="analysis_failed", error=repr(error))
            atomic_json(OUT / "continuation.json", state)
            raise
    atomic_json(OUT / "continuation.json", state)
    print(json.dumps(state), flush=True)


if __name__ == "__main__":
    main()
