#!/usr/bin/env python3
"""Fresh published-budget A–F run with corrected action/foot measurements."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_stage_d_comparison import atomic_json, digest, summarize

from resgac.tasks.curriculum import STAGES
from resgac.tasks.directional_evaluation import directional_review

CHECKS = {
    "C_end": "stage_C.pt",
    "D25000": "checkpoint_D_25000.pt",
    "D_end": "stage_D.pt",
    "E30000": "checkpoint_E_30000.pt",
    "E_end": "stage_E.pt",
    "F30000": "checkpoint_F_30000.pt",
    "F_end": "stage_F.pt",
}


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def train_command(root, workspace):
    return [
        sys.executable,
        "scripts/train.py",
        "--headless",
        "--run-dir",
        str(root / "training"),
        "--start-stage",
        "A",
        "--end-stage",
        "F",
        "--method",
        "resgac",
        "--frame",
        "H0",
        "--seed",
        "42",
        "--num-envs",
        "4096",
        "--batch-size",
        "8192",
        "--buffer-steps",
        "1024",
        "--updates",
        "8",
        "--workspace",
        str(workspace),
        "--action-bounds",
        "joint_range",
        "--foot-height-offset",
        "0.037",
        "--optimizer-beta2",
        "0.95",
        "--reward-profile",
        "baseline",
        "--command-profile",
        "baseline",
        "--curriculum-profile",
        "baseline",
        "--gac-integration",
        "explicit",
        "--save-interval",
        "5000",
        "--keep-checkpoints",
    ]


def read_progress(root):
    try:
        return json.loads((root / "training/status.json").read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def write_status(root, study):
    progress = read_progress(root)
    study["training"]["progress"] = progress
    study["updated_at"] = now()
    atomic_json(root / "study.json", study)
    stage = progress.get("stage", "A")
    iteration = progress.get("stage_iteration", 0)
    budget = STAGES[stage].iterations
    rate = progress.get("steps_per_second", 0)
    remaining = budget - iteration + sum(STAGES[s].iterations for s in "ABCDEF" if s > stage)
    lines = [
        "# Fresh paper-setting A–F retry",
        "",
        f"Study: **{study['state']}**. Training: **{study['training']['state']}**. Updated {study['updated_at']}.",
        "",
        f"Stage **{stage}{iteration:,} / {budget:,}**; cumulative **{progress.get('total_steps', 0):,}** iterations.",
        "",
        "Fresh seed 42; 4,096 environments; batch 8,192 (16,384 after symmetry); eight updates; replay 1,024 steps/environment. Baseline rewards/sampling/curriculum, explicit GAC, H0. Corrected joint-range non-arm actions and 37 mm foot point. Optimizer beta2 0.95 follows inspected Holosoma, not an explicitly published paper value.",
        "",
        "A/B/C allow the configured published early stopping; D50k/E60k/F60k finish their budgets. Evaluation scores never truncate or alter this training run. No previous policy weights are loaded.",
        "",
        f"Average throughput: {rate:.2f} iterations/s. Remaining nominal training time at this rate: {remaining / rate / 3600:.2f} h (early stopping and contention may change it)."
        if rate > 0
        else "Throughput estimate pending startup.",
        "",
        "| Checkpoint | Wrists | State | Survival | Worst side heading | Wrist mm / deg |",
        "|---|---|---|---:|---:|---:|",
    ]
    for key, record in study["evaluations"].items():
        name, wrist = key.rsplit("_", 1)
        summary = record.get("summary", {})
        survived = f"{summary['survived_trials']}/9" if summary else "—"
        heading = summary.get("sidestep_peak_heading_deg", [])
        peak = f"{max(heading):.2f}°" if heading and all(x is not None for x in heading) else "—"
        position, rotation = summary.get("wrist_position_mm"), summary.get("wrist_orientation_deg")
        hand = f"{position:.2f} / {rotation:.2f}" if position is not None and rotation is not None else "—"
        lines.append(f"| {name} | {wrist} | {record['state']} | {survived} | {peak} | {hand} |")
    lines += [
        "",
        "These are nominal 60-second diagnostic trials, not the paper's hardware benchmarks. C sweep is a transfer probe outside C's fixed-wrist training task. No automatic best-policy promotion is performed.",
        "",
        "[Protocol and remaining implementation differences](../../docs/PAPER_SETTING_RETRY.md). Exact commands, hashes and exits: [study.json](study.json). Create STOP here to stop this study's owned processes. The trainer saves a final checkpoint when stopped gracefully.",
        "",
    ]
    if "audit_state" in study:
        lines += [f"Final audit: **{study['audit_state']}**. [Audit](audit.json).", ""]
    (root / "REPORT.md").write_text("\n".join(lines))


def audit(root, study):
    import torch
    from analyze_stage_d_refinement import finite_tree, inspect_evaluation

    cfg = json.loads((root / "training/config.json").read_text())
    args = cfg["arguments"]
    expected = {
        "resume": None,
        "start_stage": "A",
        "end_stage": "F",
        "num_envs": 4096,
        "batch_size": 8192,
        "buffer_steps": 1024,
        "updates": 8,
        "seed": 42,
        "iterations_per_stage": None,
        "disable_early_stopping": False,
        "action_bounds": "joint_range",
        "foot_height_offset": 0.037,
        "optimizer_beta2": 0.95,
        "reward_profile": "baseline",
        "command_profile": "baseline",
        "curriculum_profile": "baseline",
        "gac_integration": "explicit",
        "method": "resgac",
        "frame": "H0",
        "no_randomization": False,
        "no_compile": False,
        "no_amp": False,
    }
    assert all(args[k] == v for k, v in expected.items())
    assert cfg["workspace_sha256"] == study["workspace_sha256"]
    with zipfile.ZipFile(root / "training/source.zip") as archive:
        import hashlib

        assert all(hashlib.sha256(archive.read(p)).hexdigest() == h for p, h in study["source_sha256"].items())
    logs = [json.loads(line) for line in (root / "training/metrics.jsonl").read_text().splitlines()]
    assert finite_tree(logs)
    for item in logs:
        expected_parameters = json.loads(json.dumps(STAGES[item["stage"]].parameters(item["parameter_iteration"])))
        assert item["effective_stage_parameters"] == expected_parameters
    result = {
        "configuration_verified": True,
        "source_archive_verified": True,
        "finite_metrics": True,
        "stages": {},
        "evaluations": {},
    }
    total = 0
    for name, stage in STAGES.items():
        path = root / "training" / f"stage_{name}.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        assert finite_tree(checkpoint)
        meta = checkpoint["metadata"]
        assert meta["stage"] == name
        if name in "ABC":
            assert stage.early_minimum <= meta["stage_iteration"] <= stage.iterations
        else:
            assert meta["stage_iteration"] == stage.iterations
        total += meta["stage_iteration"]
        assert meta["total_steps"] == total
        assert meta["optimizer_beta2"] == 0.95
        result["stages"][name] = {
            "iterations": meta["stage_iteration"],
            "cumulative_iterations": total,
            "sha256": digest(path),
        }
    status = read_progress(root)
    assert status["state"] == "completed" and status["stage"] == "F" and status["total_steps"] == total
    for key, record in study["evaluations"].items():
        _, result["evaluations"][key] = inspect_evaluation(record)
    result.update(state="completed", total_iterations=total, environment_transitions=4096 * total, completed_at=now())
    atomic_json(root / "audit.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/paper_setting_retry"))
    parser.add_argument("--maximum-hours", type=float, default=24)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.output.resolve()
    workspace = ROOT / "outputs/full_training/workspace.pt"
    command = train_command(root, workspace)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "command": command,
                    "budgets": {k: s.iterations for k, s in STAGES.items()},
                    "evaluation_checkpoints": CHECKS,
                },
                indent=2,
            )
        )
        return
    import torch

    torch.set_num_threads(4)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "study.json").exists() or (root / "training").exists():
        parser.error("Run already exists; choose a new output directory")
    (root / "training").mkdir()
    (root / "evaluations").mkdir()
    assert digest(workspace) == "ab4e77315a40ac6a9a5ecaea06c2a5432b6684c2d6329755c78f1ff3031b5bde"
    sources = [*sorted((ROOT / "resgac").rglob("*.py")), *sorted((ROOT / "scripts").glob("*.py"))]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in sources}
    study = {
        "state": "running",
        "runner_pid": os.getpid(),
        "started_at": now(),
        "fresh_initialization": True,
        "maximum_hours": args.maximum_hours,
        "maximum_training_iterations": 210000,
        "workspace_sha256": digest(workspace),
        "source_sha256": hashes,
        "training": {"state": "queued", "command": command},
        "evaluations": {
            f"{name}_{wrist}": {"state": "queued", "checkpoint": str(root / "training" / filename)}
            for name, filename in CHECKS.items()
            for wrist in ("holding", "sweep")
        },
        "performance_gate_stops_training": False,
        "automatic_policy_promotion": False,
        "optimizer_beta2_provenance": "0.95 from inspected upstream Holosoma; paper supplement omits betas. Local alpha optimizer remains Adam, upstream uses AdamW; not full optimizer parity.",
    }
    running, stop_sent = {}, {}
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def launch(key=None):
        assert all(digest(ROOT / p) == h for p, h in hashes.items()), "Training/evaluator source changed during the run"
        if key is None:
            record = study["training"]
            cmd, log_path = command, root / "training/training.log"
        else:
            record = study["evaluations"][key]
            wrist = key.rsplit("_", 1)[1]
            path = root / "evaluations" / f"{key}.json"
            cmd = [
                sys.executable,
                "scripts/diagnose_locomotion.py",
                "--headless",
                "--checkpoint",
                record["checkpoint"],
                "--workspace",
                str(workspace),
                "--output",
                str(path),
                "--steps",
                "3000",
                "--quality-traces",
                "--wrist-trajectory",
                wrist,
            ]
            log_path = path.with_suffix(".log")
            record["report"] = str(path)
        handle = log_path.open("w")
        process = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT)
        running[process.pid] = (process, handle, key, record)
        record.update(
            state="training" if key is None else "evaluating",
            pid=process.pid,
            command=cmd,
            log=str(log_path),
            started_at=now(),
        )
        print(f"Launched {key or 'training'} PID {process.pid}", flush=True)

    start, last_write = time.monotonic(), 0
    write_status(root, study)
    try:
        launch()
        while True:
            if (root / "STOP").exists() or time.monotonic() - start > args.maximum_hours * 3600:
                stopping = True
            if stopping:
                for pid, (process, _, _, record) in running.items():
                    record["stop_requested"] = True
                    if process.poll() is None:
                        if pid not in stop_sent:
                            process.terminate()
                            stop_sent[pid] = time.monotonic()
                        elif time.monotonic() - stop_sent[pid] > 180:
                            process.kill()
                for record in study["evaluations"].values():
                    if record["state"] == "queued":
                        record["state"] = "cancelled"
            for pid, (process, handle, key, record) in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                handle.close()
                del running[pid]
                record.update(exit_code=code, completed_at=now())
                if code or stopping:
                    record["state"] = "stopped" if stopping else "failed"
                elif key is None:
                    status = read_progress(root)
                    record["state"] = (
                        "completed"
                        if status.get("state") == "completed"
                        and status.get("stage") == "F"
                        and status.get("stage_iteration") == 60000
                        else "failed"
                    )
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
                    print(f"{key}: {record['summary']}", flush=True)
            if not stopping and not any(item[2] is not None for item in running.values()):
                for key, record in study["evaluations"].items():
                    if record["state"] != "queued":
                        continue
                    if Path(record["checkpoint"]).exists():
                        launch(key)
                        break
                    if study["training"]["state"] in ("completed", "failed", "stopped"):
                        record["state"] = "cancelled_missing_checkpoint"
            if time.monotonic() - last_write > 15:
                study["elapsed_seconds"] = time.monotonic() - start
                write_status(root, study)
                last_write = time.monotonic()
            if not running and not any(v["state"] == "queued" for v in study["evaluations"].values()):
                break
            time.sleep(5)
        successful = study["training"]["state"] == "completed" and all(
            v["state"] == "completed" for v in study["evaluations"].values()
        )
        study["state"] = "stopped" if stopping else "completed" if successful else "completed_with_failures"
        if successful:
            study["audit_state"] = "running"
            write_status(root, study)
            try:
                audit(root, study)
                study["audit_state"] = "completed"
            except Exception as error:
                study.update(state="audit_failed", audit_state="failed", audit_error=repr(error))
                raise
    except BaseException as error:
        study.update(state="failed" if study["state"] != "audit_failed" else "audit_failed", error=repr(error))
        raise
    finally:
        for process, handle, _, _ in running.values():
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            handle.close()
        study.update(elapsed_seconds=time.monotonic() - start, completed_at=now())
        write_status(root, study)
    print(f"Paper-setting retry {study['state']}", flush=True)


if __name__ == "__main__":
    main()
