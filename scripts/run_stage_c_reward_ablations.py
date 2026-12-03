#!/usr/bin/env python3
"""Finite four-way Stage C continuation and automatic frozen-policy evaluation."""

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from resgac.tasks.reward_profiles import reward_overrides

CASES = ("baseline", "combined", "tracking", "smoothing")


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def write_summary(root, study):
    atomic_json(root / "study.json", study)
    lines = [
        "# Stage C reward comparison",
        "",
        f"State: **{study['state']}**. All four branches resume the same corrected Stage C checkpoint at 20,000 iterations.",
        "Each branch receives 10,000 additional iterations, ending at 30,000; no D–F training is launched.",
        "",
        "| Branch | Change | State |",
        "|---|---|---|",
    ]
    descriptions = {
        "baseline": "Unchanged rewards",
        "tracking": "Linear/yaw error denominators 0.25 → 0.10; maximum weights unchanged",
        "smoothing": "Non-arm rate/second-difference weights −1/−0.1 → −0.25/−0.025",
        "combined": "Tracking and smoothing changes together",
    }
    for name in CASES:
        lines.append(f"| {name} | {descriptions[name]} | {study['jobs'][name]['state']} |")
    lines += [
        "",
        "Settings shared by every branch: seed 42, 1,024 environments, batch 2,048, eight updates,",
        "1,024 replay steps/environment, corrected joint-range action bounds and 0.037 m foot point.",
        "Network, optimizer, normalization and Torch RNG state resume; simulator and replay restart.",
        "Command sampling, gait period, hand rewards, actuators and randomization remain unchanged.",
        "Two jobs run at a time to fit the local GPU. Baseline/combined run first, then tracking/smoothing.",
        "",
        "Evaluation: the existing nine deterministic 20-second command trials, unchanged locomotion gate,",
        "plus saved hand-error and common physical-quality traces. Reward totals across profiles are not a ranking metric.",
        "This single-seed experiment tests reward effects; it is not full paper reproduction or a multi-seed robustness result.",
        "",
        "Checkpoints at 25,000 and 30,000 are retained in each branch. Training/evaluation logs, source snapshots,",
        "configuration and status are saved separately per branch. A root `STOP` file requests a checkpointed stop.",
    ]
    for name in CASES:
        job = study["jobs"][name]
        if job["state"] != "completed":
            continue
        report = json.loads(Path(job["report"]).read_text())
        hands = {tuple(r["command"]): r.get("hand_tracking", {}) for r in report["trials"]}
        lines += [
            "",
            f"## {name}: final evaluation",
            "",
            f"Full locomotion gate: **{report['locomotion_acceptance']['passed']}**.",
            "",
            "| Command (vx, vy, yaw) | Actual vx | Actual vy | Actual yaw | Survived | Gate | Hand mm | Hand deg |",
            "|---|---:|---:|---:|---|---|---:|---:|",
        ]
        for row in report["locomotion_trials"]:
            v = row.get("mean_base_velocity_body_m_s")
            if v is None:
                continue
            h = hands[tuple(row["command"])]
            lines.append(
                f"| {row['command']} | {v[0]:.4f} | {v[1]:.4f} | {row['mean_yaw_rate_rad_s']:.4f} | "
                f"{row['survived']} | {row['passed']} | {h['position_mm_mean']:.2f} | {h['orientation_deg_mean']:.2f} |"
            )
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/stage_c_reward_ablations"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("outputs/stage_c_investigation/joint_range_contact_point/stage_C.pt")
    )
    parser.add_argument("--workspace", type=Path, default=Path("outputs/full_training/workspace.pt"))
    args = parser.parse_args()
    import torch

    root, source, workspace = args.output.resolve(), args.checkpoint.resolve(), args.workspace.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / "study.json").exists() or any((root / name).exists() for name in CASES):
        parser.error("Study output already initialized; choose a fresh directory to avoid overwriting runs")
    cp = torch.load(source, map_location="cpu", weights_only=True)
    metadata = cp["metadata"]
    if not (
        metadata["stage"] == "C"
        and metadata["stage_iteration"] == 20000
        and metadata.get("action_bounds") == "joint_range"
        and metadata.get("foot_height_offset") == 0.037
        and metadata["frame"] == "H0"
        and metadata["method"] == "resgac"
    ):
        parser.error("Expected the corrected 20,000-iteration Stage C checkpoint")
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if hashlib.sha256(workspace.read_bytes()).hexdigest() != metadata["workspace_sha256"]:
        parser.error("Workspace does not match the checkpoint")
    initial = root / "initial.pt"
    shutil.copy2(source, initial)
    del cp
    jobs = {name: {"state": "queued", "reward_overrides": reward_overrides(name)} for name in CASES}
    study = {
        "state": "running",
        "runner_pid": os.getpid(),
        "initial_checkpoint": str(source),
        "initial_copy": str(initial),
        "initial_sha256": source_hash,
        "start_iteration": 20000,
        "end_iteration": 30000,
        "additional_iterations": 10000,
        "num_envs": 1024,
        "batch_size": 2048,
        "updates": 8,
        "buffer_steps": 1024,
        "seed": 42,
        "max_parallel_jobs": 2,
        "jobs": jobs,
    }
    running, queue = {}, list(CASES)
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def launch(name, phase):
        run = root / name
        run.mkdir(exist_ok=True)
        if phase == "training":
            command = [
                sys.executable,
                "scripts/train.py",
                "--headless",
                "--run-dir",
                str(run),
                "--resume",
                str(initial),
                "--end-stage",
                "C",
                "--iterations-per-stage",
                "30000",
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
                name,
                "--action-bounds",
                "joint_range",
                "--foot-height-offset",
                "0.037",
                "--optimizer-beta2",
                "0.999",
                "--save-interval",
                "5000",
                "--keep-checkpoints",
            ]
        else:
            command = [
                sys.executable,
                "scripts/diagnose_locomotion.py",
                "--headless",
                "--checkpoint",
                str(run / "stage_C.pt"),
                "--workspace",
                str(workspace),
                "--output",
                str(run / "diagnostic_30000.json"),
                "--quality-traces",
            ]
        log = (run / f"{phase}.log").open("w")
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        running[name] = (process, phase, log)
        jobs[name].update(state=phase, pid=process.pid, log=str(run / f"{phase}.log"))
        jobs[name][f"{phase}_command"] = command
        print(f"{name}: {phase}, PID {process.pid}", flush=True)

    deadline = time.monotonic() + 6 * 3600
    last_status = 0.0
    write_summary(root, study)
    try:
        while queue or running:
            if (root / "STOP").exists() or time.monotonic() > deadline:
                stopping = True
            if stopping:
                for name in queue:
                    jobs[name]["state"] = "cancelled_before_start"
                queue.clear()
                for process, _, _ in running.values():
                    if process.poll() is None:
                        process.terminate()
            while queue and len(running) < 2 and not stopping:
                launch(queue.pop(0), "training")
            for name, (process, phase, log) in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                log.close()
                del running[name]
                jobs[name][f"{phase}_exit_code"] = code
                if code or stopping:
                    jobs[name]["state"] = "stopped" if stopping else "failed"
                elif phase == "training":
                    status = json.loads((root / name / "status.json").read_text())
                    if (
                        status["state"] != "completed"
                        or status["stage_iteration"] != 30000
                        or status["reward_profile"] != name
                    ):
                        raise RuntimeError(f"Unexpected final training state for {name}")
                    launch(name, "evaluation")
                else:
                    path = root / name / "diagnostic_30000.json"
                    report = json.loads(path.read_text())
                    if report["checkpoint_metadata"]["reward_profile"] != name:
                        raise RuntimeError(f"Wrong evaluation reward profile for {name}")
                    jobs[name].update(state="completed", report=str(path), acceptance=report["locomotion_acceptance"])
                    print(f"{name}: evaluated, full gate={report['locomotion_acceptance']['passed']}", flush=True)
            if time.monotonic() - last_status > 15:
                write_summary(root, study)
                last_status = time.monotonic()
            time.sleep(5)
        study["state"] = (
            "stopped"
            if stopping
            else "completed"
            if all(j["state"] == "completed" for j in jobs.values())
            else "completed_with_failures"
        )
    except BaseException:
        study["state"] = "failed"
        for process, _, log in running.values():
            if process.poll() is None:
                process.terminate()
            log.close()
        raise
    finally:
        write_summary(root, study)
    print(f"Study {study['state']}; no later curriculum stages launched.", flush=True)


if __name__ == "__main__":
    main()
