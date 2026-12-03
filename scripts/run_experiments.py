#!/usr/bin/env python3
"""Run the reproduction matrix sequentially with failure propagation/resume.

Default is a small end-to-end validation. --full uses all published budgets.
Each policy has a separate directory; P and H0 policies are trained separately.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--output", default="outputs/experiments")
    p.add_argument(
        "--variants",
        nargs="+",
        choices=["resgac_h0", "resgac_p", "e2e_h0", "e2e_p", "decoupled_h0", "decoupled_p"],
        default=["resgac_p", "resgac_h0", "e2e_p", "e2e_h0", "decoupled_p"],
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    workspace = output / "workspace.pt"
    jobs = []
    if not workspace.is_file():
        jobs.append(
            ("workspace", [sys.executable, "scripts/generate_workspace.py", "--headless", "--output", str(workspace)])
        )
    for variant in args.variants:
        method, frame = variant.split("_")
        frame = frame.upper()
        for seed in args.seeds:
            run = output / f"{variant}_seed{seed}"
            command = [
                sys.executable,
                "scripts/train.py",
                "--headless",
                "--run-dir",
                str(run),
                "--method",
                method,
                "--frame",
                frame,
                "--seed",
                str(seed),
                "--workspace",
                str(workspace),
            ]
            if not args.full:
                command += [
                    "--num-envs",
                    "32",
                    "--batch-size",
                    "128",
                    "--updates",
                    "2",
                    "--buffer-steps",
                    "32",
                    "--iterations-per-stage",
                    "20",
                    "--no-compile",
                    "--log-interval",
                    "10",
                ]
            status_file = run / "status.json"
            complete = False
            if args.resume and status_file.is_file():
                status = json.loads(status_file.read_text())
                complete = status["state"] == "completed"
                if (run / "latest.pt").is_file():
                    command += ["--resume", str(run / "latest.pt")]
            if not complete:
                jobs.append((f"train_{variant}_{seed}", command))
            suites = ["tracking", "holding", "peg"] if frame == "P" else ["holding", "world"]
            for suite in suites:
                result = run / f"evaluation_{suite}.json"
                if args.resume and result.is_file() and json.loads(result.read_text()).get("state") == "completed":
                    continue
                command = [
                    sys.executable,
                    "scripts/evaluate.py",
                    "--headless",
                    "--checkpoint",
                    str(run / "latest.pt"),
                    "--suite",
                    suite,
                    "--workspace",
                    str(workspace),
                    "--output",
                    str(result),
                    "--save-traces",
                ]
                if not args.full:
                    command += ["--num-envs", "4", "--steps", "75"]
                jobs.append((f"eval_{variant}_{seed}_{suite}", command))
    plan = {"profile": "published_budget" if args.full else "validation_only", "jobs": jobs}
    (output / "plan.json").write_text(json.dumps(plan, indent=2))
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    for name, command in jobs:
        if (output / "STOP").exists():
            print("Stopped between jobs; remove STOP and use --resume to continue.", flush=True)
            return
        print(f"Starting {name}", flush=True)
        with (output / f"{name}.log").open("a") as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise SystemExit(f"{name} failed ({result.returncode}); see {output / name}.log")
        if name.startswith("train_"):
            run = Path(command[command.index("--run-dir") + 1])
            if json.loads((run / "status.json").read_text())["state"] != "completed":
                print(f"Training stopped; remaining jobs preserved in {output / 'plan.json'}", flush=True)
                return
    subprocess.run([sys.executable, "scripts/report_results.py", str(output)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
