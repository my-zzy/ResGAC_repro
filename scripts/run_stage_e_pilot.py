#!/usr/bin/env python3
"""Run a bounded Stage E continuation with checkpoint evaluations and a promotion gate."""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_stage_d_comparison import atomic_json, digest, summarize

from resgac.tasks.curriculum import STAGES
from resgac.tasks.directional_evaluation import directional_review
from resgac.tasks.stage_e_selection import RULE, assess_stage_e

WRISTS = ("holding", "sweep")


def write_status(root, study):
    try:
        status = json.loads((root / "training/status.json").read_text())
        study["training"]["progress"] = {
            k: status.get(k)
            for k in (
                "state",
                "stage",
                "stage_iteration",
                "total_steps",
                "steps_per_second",
                "mean_episode_length",
                "moving_velocity_error",
                "critic_loss",
                "target_edge_mass",
                "effective_stage_parameters",
            )
        }
    except (OSError, json.JSONDecodeError):
        pass
    atomic_json(root / "study.json", study)
    progress = study["training"].get("progress", {})
    lines = [
        "# Stage E 60k continuation progress"
        if study["target_stage_iteration"] == 60000
        else "# Stage E pilot progress",
        "",
        f"Study: **{study['state']}**. Training: **{study['training']['state']}**.",
        "",
        f"E counter: {progress.get('stage_iteration', study['starting_stage_iteration'])} / {study['target_stage_iteration']}; cumulative counter: {progress.get('total_steps', study['starting_total_steps'])}.",
        "",
        "Baseline E rewards and sampling; whole-body G1 ResGAC. Checkpoints every 2,500 iterations. Reference: unchanged original D25k, whose verified held/moving-wrist evaluations are reused.",
        "",
        "| Checkpoint | Wrists | Survival | Side heading L / R (deg) | Wrist mm / deg |",
        "|---|---|---:|---:|---:|",
    ]
    records = [("D25k reference", w, e) for w, e in study["baseline_evaluations"].items()]
    records += [(f"E{i}", w, study["evaluations"][f"{i}_{w}"]) for i in study["evaluation_iterations"] for w in WRISTS]

    def fmt(v):
        return "n/a" if v is None else f"{v:.2f}"

    for label, wrist, ev in records:
        if ev["state"] != "completed":
            continue
        s = ev["summary"]
        lines.append(
            f"| {label} | {wrist} | {s['survived_trials']}/9 | {' / '.join(fmt(x) for x in s['sidestep_peak_heading_deg'])} | {fmt(s['wrist_position_mm'])} / {fmt(s['wrist_orientation_deg'])} |"
        )
    lines += [
        "",
        "Promotion requires full survival/stepping, at least 90% of baseline response to every required moving command, worst side heading ≤110% of baseline (27.27°), improved wrist position in both conditions, and wrist orientation ≤110% of baseline. Retain the previous forward/backward heading and standing-drift checks.",
        "",
        (
            "[Protocol](../../docs/STAGE_E_60K.md). Complete the requested E60k budget regardless of interim diagnostic gate failures; defer repairs until full-budget review."
            if study["target_stage_iteration"] == 60000
            else "[Protocol](../../docs/STAGE_E_PILOT.md)."
        )
        + " Raw results, launch commands, hashes and process exits are in study.json. Create STOP in this directory to terminate this study's processes.",
        "",
    ]
    if study.get("checkpoint_assessments"):
        lines += ["## Preliminary checkpoint gates", ""]
        for name, a in study["checkpoint_assessments"].items():
            lines.append(
                f"- {name}: {'passes' if a['eligible'] else 'fails'}; {'; '.join(a['failures']) or 'all checks pass'}."
            )
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/stage_e_pilot"))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/stage_d_refinement/selected_for_stage_e.pt"))
    parser.add_argument("--target-iteration", type=int, default=10000)
    parser.add_argument("--maximum-hours", type=float, default=2)
    parser.add_argument("--baseline-study", type=Path, default=Path("outputs/stage_d_refinement"))
    parser.add_argument("--workspace", type=Path, default=Path("outputs/full_training/workspace.pt"))
    args = parser.parse_args()
    import torch

    torch.set_num_threads(4)
    root, source, workspace, baseline_root = (
        args.output.resolve(),
        args.checkpoint.resolve(),
        args.workspace.resolve(),
        args.baseline_study.resolve(),
    )
    root.mkdir(parents=True, exist_ok=True)
    if (root / "study.json").exists() or (root / "training").exists():
        parser.error("Study already exists; choose a fresh output")
    cp = torch.load(source, map_location="cpu", weights_only=True)
    meta = cp["metadata"]
    assert meta["stage"] in ("D", "E") and meta["method"] == "resgac" and meta["frame"] == "H0"
    assert (
        meta["action_bounds"] == "joint_range"
        and meta["foot_height_offset"] == 0.037
        and meta["gac_integration"] == "explicit"
    )
    assert cp["config"]["optimizer_beta2"] == 0.999 and digest(workspace) == meta["workspace_sha256"]
    start_iteration = meta["stage_iteration"] if meta["stage"] == "E" else 0
    if meta["stage"] == "D":
        assert meta["stage_iteration"] == 25000 and meta["total_steps"] == 60000
        assert digest(source) == "562ca85527dbf92a07598801c7fff440dd713cd6775fb31a0cfc6ab23caa2f63"
    assert (
        start_iteration < args.target_iteration <= 60000 and start_iteration % 2500 == args.target_iteration % 2500 == 0
    )
    iterations = list(range(start_iteration + 2500, args.target_iteration + 1, 2500))
    initial = root / "initial.pt"
    shutil.copy2(source, initial)
    prior = json.loads((baseline_root / "study.json").read_text())
    assert prior["state"] == "completed" and prior["selection_state"] == "completed"
    # Reuse the exact baseline only when the executed simulator/evaluator sources match.
    runtime_hashes = {
        p: h
        for p, h in prior["source_sha256"].items()
        if p.startswith("resgac/") or p == "scripts/diagnose_locomotion.py"
    }
    assert all(digest(ROOT / p) == h for p, h in runtime_hashes.items())
    baseline_copy = root / "baseline_D25000.pt"
    shutil.copy2(baseline_root / "selected_for_stage_e.pt", baseline_copy)
    assert digest(baseline_copy) == prior["initial_sha256"]
    baseline_records, baseline_reviews = {}, {}
    (root / "baseline").mkdir(exist_ok=True)
    audit = json.loads((baseline_root / "selection.json").read_text())["evaluation_audit"]
    for wrist in WRISTS:
        old = prior["initial_evaluations"][wrist]
        old_path = Path(old["report"])
        report = root / "baseline" / old_path.name
        for suffix in (".json", ".pt", ".quality.pt"):
            assert digest(old_path.with_suffix(suffix)) == audit[f"initial_{wrist}"]["artifact_sha256"][suffix]
            shutil.copy2(old_path.with_suffix(suffix), report.with_suffix(suffix))
        review_path = old_path.with_name(old_path.stem + "_review.json")
        shutil.copy2(review_path, report.with_name(report.stem + "_review.json"))
        baseline_reviews[wrist] = json.loads(review_path.read_text())
        baseline_records[wrist] = {
            **old,
            "checkpoint": str(baseline_copy),
            "report": str(report),
            "reused_from": str(old_path),
        }
    source_files = [*sorted((ROOT / "resgac").rglob("*.py")), *sorted((ROOT / "scripts").glob("*.py"))]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in source_files}
    with zipfile.ZipFile(root / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in source_files:
            archive.write(path, path.relative_to(ROOT))
    study = {
        "state": "running",
        "runner_pid": os.getpid(),
        "source_checkpoint": str(source),
        "initial_copy": str(initial),
        "initial_sha256": digest(initial),
        "starting_stage": meta["stage"],
        "starting_stage_iteration": start_iteration,
        "starting_total_steps": meta["total_steps"],
        "target_stage_iteration": args.target_iteration,
        "target_total_steps": meta["total_steps"] + args.target_iteration - start_iteration,
        "evaluation_iterations": iterations,
        "workspace_sha256": digest(workspace),
        "source_sha256": hashes,
        "baseline_runtime_sha256": runtime_hashes,
        "baseline_study": str(baseline_root),
        "baseline_evaluations": baseline_records,
        "baseline_sha256": digest(baseline_copy),
        "effective_stage_parameters": json.loads(json.dumps(STAGES["E"].parameters(0))),
        "selection_rule": RULE,
        "training": {"state": "queued"},
        "evaluations": {f"{i}_{w}": {"state": "queued"} for i in iterations for w in WRISTS},
        "checkpoint_assessments": {},
        "maximum_hours": args.maximum_hours,
        "stage_f_state": "not_started",
    }
    del cp
    running, stopping, stop_sent = {}, False, {}

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def launch(iteration=None, wrist=None):
        assert all(digest(ROOT / p) == h for p, h in hashes.items()), "Sources changed during the study"
        run = root / "training"
        run.mkdir(exist_ok=True)
        if wrist is None:
            record = study["training"]
            command = [
                sys.executable,
                "scripts/train.py",
                "--headless",
                "--run-dir",
                str(run),
                "--resume",
                str(initial),
                "--end-stage",
                "E",
                "--iterations-per-stage",
                str(args.target_iteration),
                "--disable-early-stopping",
                "--num-envs",
                "1024",
                "--batch-size",
                "2048",
                "--buffer-steps",
                "1024",
                "--updates",
                "8",
                "--seed",
                "42",
                "--workspace",
                str(workspace),
                "--reward-profile",
                "baseline",
                "--command-profile",
                "baseline",
                "--curriculum-profile",
                "baseline",
                "--action-bounds",
                "joint_range",
                "--foot-height-offset",
                ".037",
                "--optimizer-beta2",
                ".999",
                "--save-interval",
                "2500",
                "--keep-checkpoints",
            ]
            if meta["stage"] != "E":
                command += ["--start-stage", "E"]
            log_path = run / "training.log"
        else:
            record = study["evaluations"][f"{iteration}_{wrist}"]
            checkpoint = run / f"checkpoint_E_{iteration}.pt"
            report = root / f"{wrist}_{iteration}_60s.json"
            command = [
                sys.executable,
                "scripts/diagnose_locomotion.py",
                "--headless",
                "--checkpoint",
                str(checkpoint),
                "--workspace",
                str(workspace),
                "--output",
                str(report),
                "--steps",
                "3000",
                "--quality-traces",
                "--wrist-trajectory",
                wrist,
            ]
            record.update(checkpoint=str(checkpoint), report=str(report))
            log_path = report.with_suffix(".log")
        log = log_path.open("w")
        process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        running[process.pid] = (process, log, iteration, wrist, record)
        record.update(
            state="training" if wrist is None else "evaluating", pid=process.pid, command=command, log=str(log_path)
        )
        print(f"Launched {'training' if wrist is None else f'E{iteration} {wrist}'} PID {process.pid}", flush=True)

    start, last_status = time.monotonic(), 0
    write_status(root, study)
    try:
        launch()
        while True:
            if (root / "STOP").exists() or time.monotonic() - start > args.maximum_hours * 3600:
                stopping = True
            if stopping:
                for pid, (process, _, _, _, record) in running.items():
                    record["stop_requested"] = True
                    if process.poll() is None:
                        if pid not in stop_sent:
                            process.terminate()
                            stop_sent[pid] = time.monotonic()
                        elif time.monotonic() - stop_sent[pid] > 60:
                            process.kill()
                for ev in study["evaluations"].values():
                    if ev["state"] == "queued":
                        ev["state"] = "cancelled_before_start"
            for pid, (process, log, iteration, wrist, record) in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                log.close()
                del running[pid]
                record["exit_code"] = code
                if code or stopping:
                    record["state"] = "stopped" if stopping else "failed"
                    continue
                if wrist is None:
                    status = json.loads((root / "training/status.json").read_text())
                    valid = (
                        status["state"] == "completed"
                        and status["stage"] == "E"
                        and status["stage_iteration"] == args.target_iteration
                        and status["total_steps"] == study["target_total_steps"]
                    )
                    record["state"] = "completed" if valid else "failed"
                else:
                    path = Path(record["report"])
                    report = json.loads(path.read_text())
                    assert report["state"] == "completed" and report["checkpoint_sha256"] == digest(
                        record["checkpoint"]
                    )
                    trace = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
                    review = directional_review(report, trace)
                    atomic_json(path.with_name(path.stem + "_review.json"), review)
                    record.update(state="completed", summary=summarize(review))
                    print(f"E{iteration} {wrist}: {record['summary']}", flush=True)
                    if all(study["evaluations"][f"{iteration}_{w}"]["state"] == "completed" for w in WRISTS):
                        conditions = {
                            w: json.loads((root / f"{w}_{iteration}_60s_review.json").read_text()) for w in WRISTS
                        }
                        study["checkpoint_assessments"][f"E{iteration}"] = assess_stage_e(conditions, baseline_reviews)
            if not stopping and not any(item[3] is not None for item in running.values()):
                candidate = None
                for iteration in iterations:
                    for wrist in WRISTS:
                        ev = study["evaluations"][f"{iteration}_{wrist}"]
                        if ev["state"] != "queued":
                            continue
                        if (root / "training" / f"checkpoint_E_{iteration}.pt").exists():
                            candidate = (iteration, wrist)
                            break
                        if study["training"]["state"] in ("failed", "stopped", "completed"):
                            ev["state"] = "cancelled_missing_checkpoint"
                    if candidate:
                        break
                if candidate:
                    launch(*candidate)
            if not running and not any(e["state"] == "queued" for e in study["evaluations"].values()):
                break
            if time.monotonic() - last_status >= 15:
                study["elapsed_seconds"] = time.monotonic() - start
                write_status(root, study)
                last_status = time.monotonic()
            time.sleep(5)
        study["state"] = (
            "stopped"
            if stopping
            else (
                "completed"
                if study["training"]["state"] == "completed"
                and all(e["state"] == "completed" for e in study["evaluations"].values())
                else "completed_with_failures"
            )
        )
    except BaseException as error:
        study.update(state="failed", error=repr(error))
        raise
    finally:
        for process, log, _, _, _ in running.values():
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            log.close()
        study["elapsed_seconds"] = time.monotonic() - start
        write_status(root, study)
    if study["state"] == "completed":
        result = subprocess.run(
            [sys.executable, "scripts/analyze_stage_e_pilot.py", "--output", str(root)],
            cwd=ROOT,
            check=False,
            timeout=180,
        )
        study.update(
            selection_exit_code=result.returncode, selection_state="completed" if result.returncode == 0 else "failed"
        )
        atomic_json(root / "study.json", study)
    print(f"Stage E study {study['state']}", flush=True)


if __name__ == "__main__":
    main()
