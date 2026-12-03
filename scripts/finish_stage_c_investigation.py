#!/usr/bin/env python3
"""Evaluate the three finite Stage C retries when each training process finishes.

This does not launch training, advance curriculum stages, or accept survival
as walking. It preserves final checkpoints and runs the same nine trials.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/stage_c_investigation"
CASES = (("fresh_unit_beta095", 6000), ("fresh_joint_range", 20000), ("joint_range_contact_point", 20000))


def main():
    results = []
    deadline = time.monotonic() + 7200
    for name, budget in CASES:
        run = OUTPUT / name
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError("Stage C evaluation wait exceeded two hours")
            try:
                status = json.loads((run / "status.json").read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                time.sleep(5)
                continue
            if status["state"] in ("failed", "stopped"):
                raise RuntimeError(f"{name} ended with state {status['state']}; see its log")
            if status["state"] == "completed" and status["stage_iteration"] == budget:
                break
            time.sleep(10)
        checkpoint = run / f"checkpoint_final_{budget}.pt"
        shutil.copy2(run / "stage_C.pt", checkpoint)
        report = run / f"diagnostic_{budget}.json"
        print(f"Evaluating {name} at {budget}", flush=True)
        command = [
            sys.executable,
            "scripts/diagnose_locomotion.py",
            "--headless",
            "--checkpoint",
            str(checkpoint),
            "--workspace",
            "outputs/full_training/workspace.pt",
            "--output",
            str(report),
        ]
        with report.with_suffix(".log").open("w") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = json.loads(report.read_text())
        record = {
            "run": name,
            "iterations": budget,
            "report": str(report),
            "acceptance": result["locomotion_acceptance"],
        }
        results.append(record)
        (OUTPUT / "completion.json").write_text(json.dumps({"evaluations": results}, indent=2) + "\n")
        print(json.dumps(record), flush=True)
    subprocess.run([sys.executable, "scripts/report_stage_c_investigation.py"], cwd=ROOT, check=True)
    environment = {**os.environ, "MPLCONFIGDIR": "/tmp/resgac-mpl"}
    subprocess.run([sys.executable, "scripts/plot_stage_c_investigation.py"], cwd=ROOT, env=environment, check=True)
    print("All Stage C retries evaluated; no later stages launched.", flush=True)


if __name__ == "__main__":
    main()
