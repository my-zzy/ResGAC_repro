#!/usr/bin/env python3
"""Run two bounded Stage D continuations with matched checkpoint evaluations."""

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

from resgac.tasks.curriculum_profiles import curriculum_profile_definition
from resgac.tasks.directional_evaluation import directional_review
from resgac.tasks.locomotion_metrics import REQUIRED_COMMANDS

CASES = {"original": "baseline", "adapted": "gradual_d"}
EVALUATIONS = (5000, 10000, 25000, 50000)
WRISTS = ("holding", "sweep")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def summarize(review):
    by_command = {tuple(r["command"]): r for r in review["rows"]}
    moving = [by_command[c] for c in REQUIRED_COMMANDS if any(c)]

    def mean_hand(key):
        values = [r["hand_tracking"][key] for r in moving if r["hand_tracking"].get(key) is not None]
        return sum(values) / len(values) if values else None

    ratios = [r["command_ratio"] for r in moving if r["command_ratio"] is not None]
    lateral = [by_command[c]["peak_heading_excursion_deg"] for c in ((0, 0.3, 0), (0, -0.3, 0))]
    return {
        "survived_trials": sum(r["survived"] for r in review["rows"]),
        "total_trials": len(review["rows"]),
        "engineering_passes": review["engineering_acceptance"]["passed_commands"],
        "minimum_command_ratio": min(ratios) if ratios else None,
        "sidestep_peak_heading_deg": lateral,
        "wrist_position_mm": mean_hand("position_mm_mean"),
        "wrist_orientation_deg": mean_hand("orientation_deg_mean"),
    }


def write_status(root, study):
    for name, job in study["jobs"].items():
        status = root / name / "status.json"
        try:
            p = json.loads(status.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        job["training_progress"] = {
            k: p.get(k)
            for k in (
                "state",
                "stage",
                "stage_iteration",
                "total_steps",
                "steps_per_second",
                "mean_episode_length",
                "moving_velocity_error",
                "effective_stage_parameters",
                "critic_loss",
                "target_edge_mass",
            )
        }
    atomic_json(root / "study.json", study)
    lines = [
        "# Stage D: original schedule versus gradual adaptation",
        "",
        f"Study state: **{study['state']}**. Both start from the same control Stage C 35,000 checkpoint.",
        "",
        "Each branch trains 50,000 new Stage D iterations. The final cumulative counter will be 85,000. No E/F stages are launched.",
        "",
        "| Branch | Training state | Stage D iteration | Curriculum |",
        "|---|---|---:|---|",
    ]
    for name, job in study["jobs"].items():
        progress = job.get("training_progress", {})
        lines.append(
            f"| {name} | {job['state']} | {progress.get('stage_iteration', 0) or 0} | {job['curriculum_profile']} |"
        )
    lines.extend(
        [
            "",
            "Original uses this repo's existing Stage D schedule: full D task ranges from the start; linear tracking denominator 0.25→0.10 over iterations 10,000–40,000; yaw denominator 0.25.",
            "",
            "Adapted preserves linear/yaw denominators 0.10/0.10. For iterations 0–5,000 it uses C velocity limits (±0.3 m/s planar, ±0.5 rad/s yaw), C height range (0.68–0.78 m), C reset joint scale (0.85–1.15), and wrist workspace fraction 0.10. These four ranges expand linearly over 5,000–25,000 to the original D endpoints: ±0.7 velocities, height 0.55–0.80 m, reset scale 0.7–1.3, workspace fraction 0.70. They remain there through 50,000. This is a prespecified gradual schedule, not an automatic performance-gated curriculum.",
            "",
            "Both keep D's other hand-reward ramps, maximum velocity reward weights 2/1.5, non-arm smoothing weights −1/−0.1, and original D command-category probabilities (20% stand, 5% pure turn, 75% mixed). Commands last 3–6 s. Both train the same whole-body policy; no G16 walker is involved.",
            "",
            "Shared setup: seed 42, 1,024 environments, batch 2,048, replay 1,024 steps/environment, eight SAC updates, AMP/compile, noise/randomization, joint-range action contract, 37 mm foot point, optimizer beta2 0.999. Network/optimizer/normalizers/RNG resume; simulation and replay restart. Original refers to the repository's D settings on the corrected G1 setup, not an exact paper reproduction.",
            "",
            "Checkpoints are saved every 5,000 iterations. At 5k/10k/25k/50k, each branch receives nine 60-second fixed-velocity tests with held wrists and the same nine with moving wrists (smooth 6 cm X / 4 cm Z sweep and 0.15 rad pitch). Evaluations use identical fixed commands, nominal physics, 0.73 m height and no observation noise. The first second and samples after a first failure are excluded. They run without resetting training replay. A single training seed and nominal tests do not establish robustness or accurate tracking at the full D speed/height range.",
            "",
            "Two trainers and at most one evaluation process run concurrently. The detached runner stops at six hours if necessary. Create `STOP` in this study directory to request graceful checkpointed training stop and cancel pending evaluations. Training is never automatically promoted to E/F.",
            "",
            "| Checkpoint | Wrists | Survived | Engineering checks | Weakest speed ratio | Wrist mm | Wrist deg |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    records = [("Initial C35k", wrist, item) for wrist, item in study["initial_evaluations"].items()]
    records += [
        (f"{name} D{iteration}", wrist, job["evaluations"][f"{iteration}_{wrist}"])
        for name, job in study["jobs"].items()
        for iteration in EVALUATIONS
        for wrist in WRISTS
    ]
    for label, wrist, record in records:
        if record["state"] != "completed":
            continue
        summary = record["summary"]

        def fmt(value):
            return "n/a" if value is None else f"{value:.3f}"

        lines.append(
            f"| {label} | {wrist} | {summary['survived_trials']}/{summary['total_trials']} | {summary['engineering_passes']}/7 | {fmt(summary['minimum_command_ratio'])} | {fmt(summary['wrist_position_mm'])} | {fmt(summary['wrist_orientation_deg'])} |"
        )
    lines.extend(
        [
            "",
            "Engineering checks retain the earlier survival/stepping, ≥80% commanded speed and ≤10° peak translation heading targets. These are diagnostic targets, not paper benchmarks or curriculum gates. Per-command metrics, checkpoint/source hashes, launch commands, exits and curriculum definitions are in `study.json` and the branch files.",
            "",
        ]
    )
    (root / "REPORT.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/stage_d_comparison"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("outputs/stage_c_command_ablations/control/checkpoint_C_35000.pt")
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
        "stage": "C",
        "stage_iteration": 35000,
        "method": "resgac",
        "frame": "H0",
        "reward_profile": "tracking",
        "command_profile": "baseline",
        "action_bounds": "joint_range",
        "foot_height_offset": 0.037,
        "gac_integration": "explicit",
    }
    if any(meta.get(k) != v for k, v in expected.items()) or cp["config"]["optimizer_beta2"] != 0.999:
        parser.error("Expected control Stage C 35,000 with the recorded corrected contract")
    if digest(workspace) != meta["workspace_sha256"]:
        parser.error("Workspace hash mismatch")
    initial = root / "initial.pt"
    shutil.copy2(source, initial)
    del cp
    source_files = [*sorted((ROOT / "resgac").rglob("*.py")), *sorted((ROOT / "scripts").glob("*.py"))]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in source_files}
    jobs = {
        name: {
            "state": "queued",
            "curriculum_profile": profile,
            "curriculum_profile_definition": curriculum_profile_definition(profile),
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
        "iterations_per_branch": 50000,
        "save_interval": 5000,
        "evaluation_iterations": EVALUATIONS,
        "jobs": jobs,
        "initial_evaluations": {w: {"state": "queued"} for w in WRISTS},
        "num_envs": 1024,
        "batch_size": 2048,
        "buffer_steps": 1024,
        "updates": 8,
        "seed": 42,
        "max_trainers": 2,
        "max_evaluators": 1,
        "maximum_hours": 6,
    }
    running = {}
    stopping = False
    stop_sent = set()

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def launch(name, iteration=None, wrist=None):
        changed = [p for p, expected_hash in hashes.items() if digest(ROOT / p) != expected_hash]
        if changed:
            raise RuntimeError(f"Study sources changed; refusing inconsistent execution: {changed}")
        run = root / name
        run.mkdir(exist_ok=True)
        if wrist is None:
            record = jobs[name]
            command = [
                sys.executable,
                "scripts/train.py",
                "--headless",
                "--run-dir",
                str(run),
                "--resume",
                str(initial),
                "--start-stage",
                "D",
                "--end-stage",
                "D",
                "--iterations-per-stage",
                "50000",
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
                CASES[name],
                "--action-bounds",
                "joint_range",
                "--foot-height-offset",
                ".037",
                "--optimizer-beta2",
                ".999",
                "--save-interval",
                "5000",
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
            output = run / f"{wrist}_{iteration or 0}_60s.json"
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

    start = time.monotonic()
    last_status = 0
    write_status(root, study)
    try:
        for name in CASES:
            launch(name)
        while True:
            if (root / "STOP").exists() or time.monotonic() - start > 6 * 3600:
                stopping = True
            if stopping:
                for _, _, _, _, _, record in running.values():
                    record["stop_requested"] = True
                for pid, (process, _, _, _, _, _) in running.items():
                    if process.poll() is None and pid not in stop_sent:
                        process.terminate()
                        stop_sent.add(pid)
                for job in jobs.values():
                    for ev in job["evaluations"].values():
                        if ev["state"] == "queued":
                            ev["state"] = "cancelled_before_start"
                for ev in study["initial_evaluations"].values():
                    if ev["state"] == "queued":
                        ev["state"] = "cancelled_before_start"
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
                    if status["state"] != "completed" or status["stage_iteration"] != 50000 or status["stage"] != "D":
                        record.update(state="failed", error="Unexpected final training status")
                    else:
                        record["state"] = "training_completed"
                else:
                    path = Path(record["report"])
                    report = json.loads(path.read_text())
                    if report["state"] != "completed" or report["checkpoint_sha256"] != digest(record["checkpoint"]):
                        raise RuntimeError("Evaluation did not finish or checkpoint hash differs")
                    trace = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
                    review = directional_review(report, trace)
                    atomic_json(path.with_name(path.stem + "_review.json"), review)
                    record.update(state="completed", summary=summarize(review))
                    print(f"{name} {iteration or 'C35k'} {wrist}: {record['summary']}", flush=True)
            # Checkpoints become visible atomically; evaluation never stops the trainers.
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
                    ev["state"] == "completed" for ev in job["evaluations"].values()
                ):
                    job["state"] = "completed"
            if not running and not any(
                ev["state"] == "queued" for j in jobs.values() for ev in j["evaluations"].values()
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
        for process, _, _, _, _, _ in running.values():
            if process.poll() is None:
                process.terminate()
        raise
    finally:
        study["elapsed_seconds"] = time.monotonic() - start
        write_status(root, study)
    print(f"Stage D study {study['state']}; no E/F training launched.", flush=True)


if __name__ == "__main__":
    main()
