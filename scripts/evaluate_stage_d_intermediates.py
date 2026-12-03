#!/usr/bin/env python3
"""Evaluate original D30k–45k on the existing two-condition, 60-second protocol."""

import hashlib
import json
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_stage_d_comparison import atomic_json, summarize

from resgac.tasks.directional_evaluation import directional_review

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "outputs/stage_d_comparison"
OUT = STUDY / "intermediate_evaluation"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def write_status(state):
    atomic_json(OUT / "status.json", state)
    lines = [
        "# Original Stage D intermediate-checkpoint evaluations",
        "",
        f"State: **{state['state']}**. Updated: {now()}.",
        "",
        "Frozen policies only; no training. Two evaluators maximum. Each checkpoint receives nine 60-second fixed-wrist trials and nine matching moving-wrist trials, using the same seed, commands, nominal physics, and evaluator as D25k/D50k.",
        "",
        "Selection priority set before these evaluations: among checkpoints surviving all 18 trials, compare worst left/right sidestep heading excursion across both wrist conditions first; retain wrist precision and speed as explicit tradeoffs. This is a checkpoint-selection diagnostic, not an independent generalization test.",
        "",
        "| Checkpoint | Wrists | State | Survival | Wrist mm / deg | Side heading L / R |",
        "|---|---|---|---:|---:|---:|",
    ]
    for item in state["jobs"]:
        s = item.get("summary")
        tail = "— | — | —"
        if s:
            h = s["sidestep_peak_heading_deg"]
            tail = f"{s['survived_trials']}/9 | {s['wrist_position_mm']:.2f} / {s['wrist_orientation_deg']:.2f} | {h[0]:.1f}° / {h[1]:.1f}°"
        lines.append(f"| D{item['iteration']} | {item['wrist']} | {item['state']} | {tail} |")
    (OUT / "STATUS.md").write_text("\n".join(lines) + "\n")


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    if (OUT / "status.json").exists():
        raise RuntimeError("Evaluation directory already initialized; preserve existing results.")
    study = json.loads((STUDY / "study.json").read_text())
    assert study["state"] == "completed"
    workspace = ROOT / "outputs/full_training/workspace.pt"
    assert digest(workspace) == study["workspace_sha256"]
    jobs = []
    for iteration in (30000, 35000, 40000, 45000):
        checkpoint = STUDY / "original" / f"checkpoint_D_{iteration}.pt"
        cp = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert cp["metadata"]["stage"] == "D" and cp["metadata"]["stage_iteration"] == iteration
        assert cp["metadata"]["curriculum_profile"] == "baseline"
        for wrist in ("holding", "sweep"):
            jobs.append(
                {
                    "iteration": iteration,
                    "wrist": wrist,
                    "state": "queued",
                    "checkpoint": str(checkpoint),
                    "checkpoint_sha256": digest(checkpoint),
                }
            )
    state = {
        "state": "running",
        "started_at": now(),
        "maximum_evaluators": 2,
        "maximum_seconds": 3600,
        "source_sha256": study["source_sha256"],
        "runner_sha256": digest(Path(__file__)),
        "jobs": jobs,
    }
    running = {}
    start = time.monotonic()
    try:
        while any(j["state"] in ("queued", "evaluating") for j in jobs):
            if time.monotonic() - start > 3600:
                raise TimeoutError("Intermediate evaluation exceeded its one-hour bound")
            for pid, (process, log, item) in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                log.close()
                del running[pid]
                item.update(exit_code=code, finished_at=now())
                if code:
                    raise RuntimeError(f"Evaluation failed: {item['iteration']} {item['wrist']}; exit {code}")
                path = Path(item["report"])
                report = json.loads(path.read_text())
                assert report["state"] == "completed" and report["checkpoint_sha256"] == item["checkpoint_sha256"]
                assert digest(Path(item["checkpoint"])) == item["checkpoint_sha256"]
                trace = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
                assert trace["mask"].shape == (3000, 9)
                review = directional_review(report, trace)
                atomic_json(path.with_name(path.stem + "_review.json"), review)
                item.update(state="completed", summary=summarize(review))
                print(json.dumps({k: item[k] for k in ("iteration", "wrist", "summary")}), flush=True)
            while len(running) < 2:
                item = next((j for j in jobs if j["state"] == "queued"), None)
                if item is None:
                    break
                assert all(digest(ROOT / p) == h for p, h in study["source_sha256"].items())
                output = OUT / f"{item['wrist']}_{item['iteration']}_60s.json"
                command = [
                    sys.executable,
                    "scripts/diagnose_locomotion.py",
                    "--headless",
                    "--checkpoint",
                    item["checkpoint"],
                    "--workspace",
                    str(workspace),
                    "--output",
                    str(output),
                    "--steps",
                    "3000",
                    "--quality-traces",
                    "--wrist-trajectory",
                    item["wrist"],
                ]
                log = output.with_suffix(".log").open("w")
                process = subprocess.Popen(
                    command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT
                )
                item.update(state="evaluating", command=command, pid=process.pid, report=str(output), started_at=now())
                running[process.pid] = (process, log, item)
            state["elapsed_seconds"] = time.monotonic() - start
            write_status(state)
            if running:
                time.sleep(5)
        state.update(state="completed", finished_at=now())
    except BaseException:
        state.update(state="failed", error=traceback.format_exc(), finished_at=now())
        for process, log, item in running.values():
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            log.close()
            item.update(state="stopped", exit_code=process.returncode)
        for item in jobs:
            if item["state"] == "queued":
                item["state"] = "cancelled"
        raise
    finally:
        state["elapsed_seconds"] = time.monotonic() - start
        write_status(state)


if __name__ == "__main__":
    main()
