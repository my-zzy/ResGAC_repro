#!/usr/bin/env python3
"""Run a finite two-branch Stage C sampler experiment and evaluate every saved checkpoint."""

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

from resgac.tasks.command_profiles import command_profile_definition
from resgac.tasks.directional_evaluation import directional_review
from resgac.tasks.reward_profiles import reward_overrides

CASES = {"control": "baseline", "balanced": "balanced_c"}
ITERATIONS = (27500, 30000, 32500, 35000)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def comparison_row(label, review):
    lookup = {tuple(row["command"]): row for row in review["rows"]}
    commands = ((0.3, 0, 0), (-0.3, 0, 0), (0, 0.3, 0), (0, -0.3, 0), (0, 0, 0.3), (0, 0, -0.3))
    ratios = [lookup[c]["command_ratio"] for c in commands]
    minimum = min(v for v in ratios if v is not None) if any(v is not None for v in ratios) else float("nan")
    lateral = [lookup[c]["peak_heading_excursion_deg"] for c in commands[2:4]]
    hands = [lookup[c]["hand_tracking"] for c in commands]

    def hand_mean(key):
        values = [h[key] for h in hands if h.get(key) is not None]
        return f"{sum(values) / len(values):.2f}" if values else "n/a"

    position = hand_mean("position_mm_mean")
    rotation = hand_mean("orientation_deg_mean")
    passed = review["engineering_acceptance"]["passed_commands"]
    yaw_text = "/".join(f"{value:.1f}" if value is not None else "n/a" for value in lateral)
    return f"| {label} | {passed}/7 | {minimum:.3f} | {yaw_text} | {position} | {rotation} |"


def write_status(root, study):
    for name, job in study["jobs"].items():
        try:
            status = json.loads((root / name / "status.json").read_text())
            job["training_progress"] = {
                key: status[key]
                for key in ("state", "stage_iteration", "steps_per_second", "command_category_fractions")
                if key in status
            }
        except (FileNotFoundError, json.JSONDecodeError):
            pass
    atomic_json(root / "study.json", study)
    lines = [
        "# Stage C command-sampling experiment",
        "",
        f"State: **{study['state']}**. Both branches start from the same tracking-only checkpoint at 25,000.",
        "Each trains for 10,000 further iterations, ending at 35,000. No D–F training is launched.",
        "",
        "| Branch | Command sampling | Training state | Iteration |",
        "|---|---|---|---:|",
    ]
    for name, job in study["jobs"].items():
        progress = job.get("training_progress", {})
        lines.append(f"| {name} | {job['command_profile']} | {job['state']} | {progress.get('stage_iteration', '—')} |")
    lines += [
        "",
        "Balanced sampling gives 20% each to standing, pure forward/backward, pure sidestepping, pure turns, and mixed motion.",
        "Both signs share each moving category. Axis magnitudes remain uniformly sampled within the existing Stage C limits;",
        "small near-zero commands remain possible. The 3–6 second command durations, hand commands and height sampling are unchanged.",
        "",
        "Shared settings: tracking-only rewards (linear/yaw denominators 0.10), original non-arm smoothing weights −1/−0.1,",
        "seed 42, 1,024 environments, batch 2,048, eight updates, replay 1,024 steps/environment, AMP/compile, randomization/noise,",
        "joint-range actions, 37 mm foot point, optimizer beta2 0.999. Network/optimizer/normalizers/Torch RNG resume;",
        "simulator and replay restart. This is a single-seed controlled experiment.",
        "",
        "Numbered checkpoints are retained at 27,500, 30,000, 32,500 and 35,000. Training runs continuously to preserve replay;",
        "all saved checkpoints are then evaluated using the same nine nominal deterministic 60-second trials, fixed wrists and height.",
        "No fall/reset is counted as recovery. The original seven-command debug gate is retained alongside stricter engineering targets:",
        "survival and stepping, at least 80% of commanded translation/turn speed, and no more than 10° peak uncommanded heading",
        "excursion during zero-yaw translations (after one-second warmup). Net yaw drift is also reported. These are not paper benchmarks.",
        "Wrist errors and gait-quality traces are saved for regression review; no automatic curriculum advancement or winner promotion occurs.",
        "",
        "The runner is detached from the terminal. Create a root `STOP` file to request a checkpointed training stop and cancel pending evaluations.",
        "",
        "| Checkpoint | Engineering checks | Weakest moving command ratio | Sideways peak yaw L/R (deg) | Hand mm | Hand deg |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    if study.get("initial_review"):
        lines.append(comparison_row("Initial tracking 25,000", study["initial_review"]))
    for name, job in study["jobs"].items():
        for iteration in ITERATIONS:
            evaluation = job["evaluations"][str(iteration)]
            if evaluation["state"] == "completed":
                lines.append(comparison_row(f"{name} {iteration:,}", evaluation["review"]))
    lines += [
        "",
        "Full per-command metrics, hashes, launch commands and process outcomes are saved in `study.json` and each run directory.",
    ]
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/stage_c_command_ablations"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("outputs/stage_c_reward_ablations/tracking/checkpoint_C_25000.pt")
    )
    parser.add_argument("--workspace", type=Path, default=Path("outputs/full_training/workspace.pt"))
    args = parser.parse_args()
    import torch

    torch.set_num_threads(4)
    root, source, workspace = args.output.resolve(), args.checkpoint.resolve(), args.workspace.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / "study.json").exists() or any((root / name).exists() for name in CASES):
        parser.error("Study already initialized; choose a fresh output directory")
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    metadata = checkpoint["metadata"]
    if not (
        metadata["stage"] == "C"
        and metadata["stage_iteration"] == 25000
        and metadata["reward_profile"] == "tracking"
        and metadata["reward_overrides"] == reward_overrides("tracking")
        and metadata["method"] == "resgac"
        and metadata["frame"] == "H0"
        and metadata["action_bounds"] == "joint_range"
        and metadata["foot_height_offset"] == 0.037
        and metadata["gac_integration"] == "explicit"
        and checkpoint["config"]["optimizer_beta2"] == 0.999
    ):
        parser.error("Expected the recommended tracking-only Stage C 25,000 checkpoint")
    if digest(workspace) != metadata["workspace_sha256"]:
        parser.error("Workspace does not match the checkpoint")
    initial = root / "initial.pt"
    shutil.copy2(source, initial)
    initial_report_path = ROOT / "outputs/stage_c_reward_ablations/review/tracking_25000_60s.json"
    initial_report = json.loads(initial_report_path.read_text())
    if initial_report["checkpoint_sha256"] != digest(initial):
        parser.error("Initial evaluation does not match the selected checkpoint")
    shutil.copy2(initial_report_path, root / "initial_evaluation.json")
    shutil.copy2(initial_report_path.with_suffix(".pt"), root / "initial_evaluation.pt")
    initial_trace = torch.load(root / "initial_evaluation.pt", map_location="cpu", weights_only=True)
    initial_review = directional_review(initial_report, initial_trace)
    del initial_trace, checkpoint
    source_files = [*sorted((ROOT / "resgac").rglob("*.py")), *sorted((ROOT / "scripts").glob("*.py"))]
    source_hashes = {str(path.relative_to(ROOT)): digest(path) for path in source_files}
    jobs = {
        name: {
            "state": "queued",
            "command_profile": profile,
            "command_profile_definition": command_profile_definition(profile),
            "evaluations": {str(i): {"state": "queued"} for i in ITERATIONS},
        }
        for name, profile in CASES.items()
    }
    study = {
        "state": "running",
        "runner_pid": os.getpid(),
        "initial_checkpoint": str(source),
        "initial_copy": str(initial),
        "initial_sha256": digest(initial),
        "initial_review": initial_review,
        "source_sha256": source_hashes,
        "start_iteration": 25000,
        "end_iteration": 35000,
        "additional_iterations": 10000,
        "checkpoint_iterations": ITERATIONS,
        "reward_profile": "tracking",
        "reward_overrides": reward_overrides("tracking"),
        "num_envs": 1024,
        "batch_size": 2048,
        "buffer_steps": 1024,
        "updates": 8,
        "seed": 42,
        "max_parallel_jobs": 2,
        "jobs": jobs,
    }
    running = {}
    queue = [(name, "training", None) for name in CASES]
    stopping = False
    stop_sent = set()

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def launch(name, phase, iteration):
        changed = [path for path, expected in source_hashes.items() if digest(ROOT / path) != expected]
        if changed:
            raise RuntimeError(f"Source changed during the study; refusing inconsistent execution: {changed}")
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
                "tracking",
                "--command-profile",
                CASES[name],
                "--action-bounds",
                "joint_range",
                "--foot-height-offset",
                "0.037",
                "--optimizer-beta2",
                "0.999",
                "--save-interval",
                "2500",
                "--keep-checkpoints",
            ]
            record = jobs[name]
            log_path = run / "training.log"
        else:
            output = run / f"diagnostic_{iteration}_60s.json"
            command = [
                sys.executable,
                "scripts/diagnose_locomotion.py",
                "--headless",
                "--checkpoint",
                str(run / f"checkpoint_C_{iteration}.pt"),
                "--workspace",
                str(workspace),
                "--output",
                str(output),
                "--steps",
                "3000",
                "--quality-traces",
            ]
            record = jobs[name]["evaluations"][str(iteration)]
            log_path = run / f"evaluation_{iteration}.log"
        log = log_path.open("w")
        process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        running[process.pid] = (process, log, name, phase, iteration)
        record.update(
            state="training" if phase == "training" else "evaluating",
            pid=process.pid,
            command=command,
            log=str(log_path),
        )
        print(f"{name}: {phase} {iteration or ''}, PID {process.pid}", flush=True)

    deadline = time.monotonic() + 3 * 3600
    last_status = 0.0
    write_status(root, study)
    try:
        while queue or running:
            if (root / "STOP").exists() or time.monotonic() > deadline:
                stopping = True
            if stopping:
                for name, phase, iteration in queue:
                    record = jobs[name] if phase == "training" else jobs[name]["evaluations"][str(iteration)]
                    record["state"] = "cancelled_before_start"
                queue.clear()
                for pid, (process, _, _, _, _) in running.items():
                    if process.poll() is None and pid not in stop_sent:
                        process.terminate()
                        stop_sent.add(pid)
            while queue and len(running) < 2 and not stopping:
                launch(*queue.pop(0))
            for pid, (process, log, name, phase, iteration) in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                log.close()
                del running[pid]
                record = jobs[name] if phase == "training" else jobs[name]["evaluations"][str(iteration)]
                record["exit_code"] = code
                if code or stopping:
                    record["state"] = "stopped" if stopping else "failed"
                    if phase == "training":
                        for evaluation in jobs[name]["evaluations"].values():
                            evaluation["state"] = "cancelled_training_incomplete"
                    continue
                if phase == "training":
                    status = json.loads((root / name / "status.json").read_text())
                    if not (
                        status["state"] == "completed"
                        and status["stage_iteration"] == 35000
                        and status["reward_profile"] == "tracking"
                        and status["command_profile"] == CASES[name]
                    ):
                        raise RuntimeError(f"Unexpected training state: {name}")
                    record["state"] = "training_completed"
                    queue.extend((name, "evaluation", i) for i in ITERATIONS)
                else:
                    report_path = root / name / f"diagnostic_{iteration}_60s.json"
                    report = json.loads(report_path.read_text())
                    meta = report["checkpoint_metadata"]
                    if not (
                        meta["command_profile"] == CASES[name]
                        and meta["reward_profile"] == "tracking"
                        and meta["stage_iteration"] == iteration
                    ):
                        raise RuntimeError(f"Unexpected evaluation checkpoint: {name}, {iteration}")
                    if report["checkpoint_sha256"] != digest(root / name / f"checkpoint_C_{iteration}.pt"):
                        raise RuntimeError("Evaluation/checkpoint hash mismatch")
                    trace = torch.load(report_path.with_suffix(".pt"), map_location="cpu", weights_only=True)
                    review = directional_review(report, trace)
                    atomic_json(report_path.with_name(f"review_{iteration}.json"), review)
                    record.update(state="completed", report=str(report_path), review=review)
                    print(
                        f"{name} {iteration}: engineering checks {review['engineering_acceptance']['passed_commands']}/7",
                        flush=True,
                    )
                    if all(e["state"] == "completed" for e in jobs[name]["evaluations"].values()):
                        jobs[name]["state"] = "completed"
            if time.monotonic() - last_status > 15:
                write_status(root, study)
                last_status = time.monotonic()
            time.sleep(5)
        study["state"] = (
            "stopped"
            if stopping
            else "completed"
            if all(j["state"] == "completed" for j in jobs.values())
            else "completed_with_failures"
        )
    except BaseException as error:
        study.update(state="failed", error=repr(error))
        for process, _, _, _, _ in running.values():
            if process.poll() is None:
                process.terminate()
        raise
    finally:
        write_status(root, study)
    print(f"Study {study['state']}; no later curriculum stages launched.", flush=True)


if __name__ == "__main__":
    main()
