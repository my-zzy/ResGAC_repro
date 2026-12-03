#!/usr/bin/env python3
"""Compare command sampling with D25k parameters frozen, then select an E candidate."""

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

from resgac.tasks.command_profiles import command_profile_definition
from resgac.tasks.curriculum_profiles import curriculum_profile_definition
from resgac.tasks.directional_evaluation import directional_review
from resgac.tasks.stage_d_selection import RULE

CASES = {"control": "baseline", "targeted": "targeted_d"}
EVALUATIONS = (27500, 30000, 32500, 35000)
WRISTS = ("holding", "sweep")


def write_status(root, study):
    for name, job in study["jobs"].items():
        try:
            status = json.loads((root / name / "status.json").read_text())
        except (OSError, json.JSONDecodeError):
            continue
        job["training_progress"] = {
            k: status.get(k)
            for k in (
                "state",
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
        job["additional_iterations"] = max(0, status.get("stage_iteration", 25000) - 25000)
    atomic_json(root / "study.json", study)
    lines = [
        "# Frozen-D25k command sampling experiment",
        "",
        f"State: **{study['state']}**.",
        "",
        "Both branches resume the same original D25k and add 10,000 iterations. All task/reward parameters remain fixed at D25k. Only command-category sampling differs. Stage E is not launched.",
        "",
        "| Branch | State | Additional iterations | D counter |",
        "|---|---|---:|---:|",
    ]
    for name, job in study["jobs"].items():
        lines.append(
            f"| {name} | {job['state']} | {job.get('additional_iterations', 0)} / 10000 | {job.get('training_progress', {}).get('stage_iteration', 25000)} |"
        )
    lines += [
        "",
        "Control: 20% standing, 5% pure turning, 75% mixed. Targeted: 20% standing, 20% longitudinal, 30% lateral, 5% pure turning, 25% mixed. Signs and magnitudes retain the original symmetric limits.",
        "",
        "| Checkpoint | Wrists | Survived | Side heading L / R | Wrist mm / deg |",
        "|---|---|---:|---:|---:|",
    ]
    records = [("Initial D25000", w, e) for w, e in study["initial_evaluations"].items()]
    records += [
        (f"{n} D{i}", w, j["evaluations"][f"{i}_{w}"])
        for n, j in study["jobs"].items()
        for i in EVALUATIONS
        for w in WRISTS
    ]
    for label, wrist, ev in records:
        if ev["state"] != "completed":
            continue
        s = ev["summary"]

        def fmt(v):
            return "n/a" if v is None else f"{v:.2f}"

        headings = " / ".join(fmt(v) for v in s["sidestep_peak_heading_deg"])
        lines.append(
            f"| {label} | {wrist} | {s['survived_trials']}/9 | {headings}° | {fmt(s['wrist_position_mm'])} / {fmt(s['wrist_orientation_deg'])} |"
        )
    lines += [
        "",
        "Each evaluation contains nine 60-second nominal tests at 0.73 m pelvis height. Selection requires full survival/stepping, bounded wrist errors and no material speed or forward/backward heading regression, then minimizes worst lateral heading across held/moving wrists. The starting checkpoint is included. See [the prespecified protocol](../../docs/STAGE_D_REFINEMENT.md).",
        "",
        "State, commands, PIDs, checkpoint/source hashes and evaluation records are stored in study.json. Create STOP here to terminate this study's processes. The runner is bounded to two hours.",
        "",
    ]
    (root / "REPORT.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/stage_d_refinement"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("outputs/stage_d_comparison/original/checkpoint_D_25000.pt")
    )
    parser.add_argument("--workspace", type=Path, default=Path("outputs/full_training/workspace.pt"))
    args = parser.parse_args()
    import torch

    torch.set_num_threads(4)
    root, source, workspace = args.output.resolve(), args.checkpoint.resolve(), args.workspace.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / "study.json").exists() or any((root / name).exists() for name in CASES):
        parser.error("Study already initialized; use a fresh output directory")
    cp = torch.load(source, map_location="cpu", weights_only=True)
    meta = cp["metadata"]
    expected = {
        "stage": "D",
        "stage_iteration": 25000,
        "total_steps": 60000,
        "method": "resgac",
        "frame": "H0",
        "reward_profile": "baseline",
        "command_profile": "baseline",
        "curriculum_profile": "baseline",
        "action_bounds": "joint_range",
        "foot_height_offset": 0.037,
        "gac_integration": "explicit",
    }
    if any(meta.get(k) != v for k, v in expected.items()) or cp["config"]["optimizer_beta2"] != 0.999:
        parser.error("Expected original D25000 with the corrected G1 contract")
    if digest(workspace) != meta["workspace_sha256"]:
        parser.error("Workspace hash mismatch")
    frozen = json.loads((root / "configuration_validation.json").read_text())
    assert frozen["initial_sha256"] == digest(source)
    assert json.loads(json.dumps(meta["effective_stage_parameters"])) == frozen["frozen_parameters"]
    initial = root / "initial.pt"
    shutil.copy2(source, initial)
    del cp
    source_files = [*sorted((ROOT / "resgac").rglob("*.py")), *sorted((ROOT / "scripts").glob("*.py"))]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in source_files}
    with zipfile.ZipFile(root / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in source_files:
            archive.write(path, path.relative_to(ROOT))
    jobs = {
        name: {
            "state": "queued",
            "command_profile": profile,
            "command_profile_definition": command_profile_definition(profile),
            "evaluations": {f"{i}_{w}": {"state": "queued"} for i in EVALUATIONS for w in WRISTS},
        }
        for name, profile in CASES.items()
    }
    study = {
        "state": "running",
        "runner_pid": os.getpid(),
        "initial_checkpoint": str(source),
        "initial_copy": str(initial),
        "initial_sha256": digest(initial),
        "workspace_sha256": digest(workspace),
        "source_sha256": hashes,
        "stage": "D",
        "starting_stage_iteration": 25000,
        "target_stage_iteration": 35000,
        "additional_iterations_per_branch": 10000,
        "evaluation_iterations": EVALUATIONS,
        "jobs": jobs,
        "initial_evaluations": {w: {"state": "queued"} for w in WRISTS},
        "num_envs": 1024,
        "batch_size": 2048,
        "buffer_steps": 1024,
        "updates": 8,
        "seed": 42,
        "maximum_hours": 2,
        "max_trainers": 2,
        "max_evaluators": 1,
        "curriculum_profile": "frozen_d25k",
        "curriculum_profile_definition": curriculum_profile_definition("frozen_d25k"),
        "frozen_parameters": frozen["frozen_parameters"],
        "selection_rule": RULE,
        "stage_e_state": "not_started",
    }
    running, stopping, stop_sent = {}, False, {}

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def launch(name, iteration=None, wrist=None):
        changed = [p for p, h in hashes.items() if digest(ROOT / p) != h]
        if changed:
            raise RuntimeError(f"Study sources changed: {changed}")
        run = root / name
        run.mkdir(exist_ok=True)
        if wrist is None:
            record = jobs[name]
            # Omit --start-stage: preserve the D25000 counter on same-stage resume.
            command = [
                sys.executable,
                "scripts/train.py",
                "--headless",
                "--run-dir",
                str(run),
                "--resume",
                str(initial),
                "--end-stage",
                "D",
                "--iterations-per-stage",
                "35000",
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
                CASES[name],
                "--curriculum-profile",
                "frozen_d25k",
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
            log_path = run / "training.log"
        else:
            record = (
                study["initial_evaluations"][wrist]
                if name == "initial"
                else jobs[name]["evaluations"][f"{iteration}_{wrist}"]
            )
            checkpoint = initial if name == "initial" else run / f"checkpoint_D_{iteration}.pt"
            output = run / f"{wrist}_{iteration or 25000}_60s.json"
            command = [
                sys.executable,
                "scripts/diagnose_locomotion.py",
                "--headless",
                "--checkpoint",
                str(checkpoint),
                "--workspace",
                str(workspace),
                "--output",
                str(output),
                "--steps",
                "3000",
                "--quality-traces",
                "--wrist-trajectory",
                wrist,
            ]
            record.update(checkpoint=str(checkpoint), report=str(output))
            log_path = output.with_suffix(".log")
        log = log_path.open("w")
        process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        running[process.pid] = (process, log, name, iteration, wrist, record)
        record.update(
            state="training" if wrist is None else "evaluating", pid=process.pid, command=command, log=str(log_path)
        )
        print(f"{name}: {'training' if wrist is None else wrist} {iteration or ''}, PID {process.pid}", flush=True)

    start, last_status = time.monotonic(), 0
    write_status(root, study)
    try:
        for name in CASES:
            launch(name)
        while True:
            if (root / "STOP").exists() or time.monotonic() - start > 2 * 3600:
                stopping = True
            if stopping:
                for pid, (process, _, _, _, _, record) in running.items():
                    record["stop_requested"] = True
                    if process.poll() is None:
                        if pid not in stop_sent:
                            process.terminate()
                            stop_sent[pid] = time.monotonic()
                        elif time.monotonic() - stop_sent[pid] > 60:
                            process.kill()
                for record in [
                    *study["initial_evaluations"].values(),
                    *(e for j in jobs.values() for e in j["evaluations"].values()),
                ]:
                    if record["state"] == "queued":
                        record["state"] = "cancelled_before_start"
            for pid, (process, log, name, iteration, wrist, record) in list(running.items()):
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
                    status = json.loads((root / name / "status.json").read_text())
                    valid = (
                        status["state"] == "completed"
                        and status["stage_iteration"] == 35000
                        and status["total_steps"] == 70000
                    )
                    record["state"] = "training_completed" if valid else "failed"
                else:
                    path = Path(record["report"])
                    report = json.loads(path.read_text())
                    if report["state"] != "completed" or report["checkpoint_sha256"] != digest(record["checkpoint"]):
                        raise RuntimeError("Evaluation did not finish or checkpoint hash differs")
                    trace = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
                    review = directional_review(report, trace)
                    atomic_json(path.with_name(path.stem + "_review.json"), review)
                    record.update(state="completed", summary=summarize(review))
                    print(f"{name} {iteration or 25000} {wrist}: {record['summary']}", flush=True)
            if not stopping and not any(item[4] is not None for item in running.values()):
                candidate = next(
                    (("initial", None, w) for w in WRISTS if study["initial_evaluations"][w]["state"] == "queued"), None
                )
                if candidate is None:
                    for iteration in EVALUATIONS:
                        for name, job in jobs.items():
                            for wrist in WRISTS:
                                ev = job["evaluations"][f"{iteration}_{wrist}"]
                                if ev["state"] == "queued":
                                    if (root / name / f"checkpoint_D_{iteration}.pt").exists():
                                        candidate = (name, iteration, wrist)
                                        break
                                    if job["state"] in ("failed", "stopped", "training_completed", "completed"):
                                        ev["state"] = "cancelled_missing_checkpoint"
                            if candidate is not None:
                                break
                        if candidate is not None:
                            break
                if candidate is not None:
                    launch(*candidate)
            for job in jobs.values():
                if job["state"] == "training_completed" and all(
                    e["state"] == "completed" for e in job["evaluations"].values()
                ):
                    job["state"] = "completed"
            if not running and not any(
                e["state"] == "queued"
                for e in [
                    *study["initial_evaluations"].values(),
                    *(e for j in jobs.values() for e in j["evaluations"].values()),
                ]
            ):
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
                if all(j["state"] == "completed" for j in jobs.values())
                and all(e["state"] == "completed" for e in study["initial_evaluations"].values())
                else "completed_with_failures"
            )
        )
    except BaseException as error:
        study.update(state="failed", error=repr(error))
        raise
    finally:
        for process, log, _, _, _, _ in running.values():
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
        command = [sys.executable, "scripts/analyze_stage_d_refinement.py", "--output", str(root)]
        result = subprocess.run(command, cwd=ROOT, check=False, timeout=180)
        study["selection_exit_code"] = result.returncode
        study["selection_state"] = "completed" if result.returncode == 0 else "failed"
        atomic_json(root / "study.json", study)
    print(f"Stage D refinement {study['state']}; Stage E not started.", flush=True)


if __name__ == "__main__":
    main()
