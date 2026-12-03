#!/usr/bin/env python3
"""Finish the declared G16 study after independent training jobs complete."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/g16/completion")
    parser.add_argument("--rerun", nargs="*", default=[], help="Invalidate named completed evaluation jobs")
    args = parser.parse_args()
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    reports = out / "evaluations"
    reports.mkdir(exist_ok=True)
    status = {"state": "waiting_for_training", "completed_jobs": [], "paper_results_reproduced": False}
    started = time.monotonic()
    source_paths = [*sorted((ROOT / "resgac").rglob("*.py")), *sorted((ROOT / "scripts").glob("*.py"))]

    def update(**values):
        status.update(**values, elapsed_seconds=time.monotonic() - started)
        write(out / "pipeline_status.json", status)

    def run(label, script, checkpoint, options):
        if (out / "STOP").exists():
            raise InterruptedError("Study STOP requested")
        report = reports / f"{label}.json"
        command = [
            sys.executable,
            str(ROOT / "scripts" / script),
            "--headless",
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(report),
            *options,
        ]
        source_hash = hashlib.sha256("".join(sha(p) for p in source_paths).encode()).hexdigest()
        identity = {"command": command, "source_sha256": source_hash, "checkpoint_sha256": sha(checkpoint)}
        key = reports / f"{label}.command.json"
        cached = read(report)
        previous = read(key)
        if (
            cached.get("state") == "completed"
            and previous.get("command") == command
            and previous.get("checkpoint_sha256") == identity["checkpoint_sha256"]
            and label not in args.rerun
        ):
            print(f"[cached] {label}", flush=True)
        else:
            snapshots = out / "evaluation_sources"
            snapshots.mkdir(exist_ok=True)
            snapshot = snapshots / f"{source_hash}.zip"
            if not snapshot.exists():
                with zipfile.ZipFile(snapshot, "w", zipfile.ZIP_DEFLATED) as archive:
                    for path in source_paths:
                        archive.write(path, str(path.relative_to(ROOT)))
            if report.exists():
                archive = out / "archive"
                archive.mkdir(exist_ok=True)
                stamp = time.time_ns()
                for suffix in (".json", ".pt", ".log", ".command.json"):
                    previous_file = reports / f"{label}{suffix}"
                    if previous_file.is_file():
                        shutil.copy2(previous_file, archive / f"{label}_{stamp}{suffix}")
            write(key, identity)
            update(state="evaluating", current_job=label)
            print(f"[start] {label}", flush=True)
            with (reports / f"{label}.log").open("w") as log:
                result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=7200)
            cached = read(report)
            if result.returncode or cached.get("state") != "completed":
                raise RuntimeError(f"{label} failed: {cached.get('error', 'see job log')}")
        if label not in status["completed_jobs"]:
            status["completed_jobs"].append(label)
        update(current_job=label)
        print(f"[complete] {label}: acceptance={cached.get('pilot_acceptance_passed')}", flush=True)
        return cached

    try:
        while True:
            states = {str(s): read(out / f"seed_{s}" / "status.json") for s in (42, 43, 44)}
            if any(v.get("state") == "failed" for v in states.values()):
                raise RuntimeError("An independent training job failed; inspect its status.json")
            if any(v.get("state") == "stopped" for v in states.values()):
                raise InterruptedError("An independent training job stopped")
            update(
                training={
                    s: {k: v.get(k) for k in ("state", "iteration", "steps_per_second")} for s, v in states.items()
                }
            )
            if all(v.get("state") == "completed" and v.get("iteration") == 20000 for v in states.values()):
                break
            if (out / "STOP").exists():
                raise InterruptedError("Study STOP requested")
            time.sleep(30)
        for state in states.values():
            if not state.get("walker_weights_unchanged"):
                raise RuntimeError("Frozen walker invariant failed")
        candidates = []
        for label, cp in [(f"seed_{s}", out / f"seed_{s}" / "iteration_20000.pt") for s in (42, 43, 44)] + [
            ("pilot", ROOT / "outputs/g16/residual_pilot/iteration_5000.pt")
        ]:
            data = run(
                f"validation_{label}",
                "evaluate_g16_matrix.py",
                cp,
                ["--profile", "mild", "--repeats", "2", "--seed", "104729"],
            )
            values = [v["residual"]["position_mm_mean"] for v in data["results"].values()]
            score = sum(values) / len(values) if all(x is not None for x in values) else None
            candidates.append(
                {
                    "name": label,
                    "checkpoint": str(cp),
                    "score_mm": score,
                    "passed": data["pilot_acceptance_passed"],
                    "report": str(reports / f"validation_{label}.json"),
                }
            )
        passed = [c for c in candidates if c["passed"]]
        usable = [c for c in candidates if c["score_mm"] is not None]
        if not usable:
            raise RuntimeError("No candidate produced valid tracking samples")
        selected = min(passed or usable, key=lambda c: c["score_mm"])
        shutil.copy2(selected["checkpoint"], out / "selected.pt")
        source_dir = Path(selected["checkpoint"]).parent
        shutil.copy2(source_dir / "arm_policy.ts", out / "arm_policy.ts")
        selection = {
            "candidates": candidates,
            "selected": selected,
            "selected_sha256": sha(out / "selected.pt"),
            "passed_selection": bool(passed),
            "selection_seed": 104729,
            "test_seeds": [1009, 1013, 1019],
            "rule": "Minimum mean hand error among candidates passing all paired mild-envelope checks; if none pass, report an experimental candidate without promotion",
        }
        write(out / "selection.json", selection)
        checkpoint = out / "selected.pt"
        run("peg_setup", "prepare_g16_peg.py", checkpoint, [])
        cases = {
            "nominal": ["--profile", "nominal", "--seed", "1009"],
            "mild_1009": ["--profile", "mild", "--seed", "1009"],
            "mild_1013": ["--profile", "mild", "--seed", "1013"],
            "mild_1019": ["--profile", "mild", "--seed", "1019"],
            "stress": ["--profile", "stress", "--seed", "1009"],
            "wider_commands": ["--profile", "mild", "--seed", "1009", "--command-scale", "1.5"],
            "faster_larger_targets": [
                "--profile",
                "mild",
                "--seed",
                "1009",
                "--speed-scale",
                "1.5",
                "--amplitude-scale",
                "1.25",
            ],
        }
        for label, options in cases.items():
            run(label, "evaluate_g16_matrix.py", checkpoint, ["--repeats", "2", *options])
        for name, profile in (
            ("setpoint", "nominal"),
            ("pick_place", "nominal"),
            ("world", "nominal"),
            ("peg", "nominal"),
            ("world", "mild"),
            ("peg", "mild"),
        ):
            run(
                f"{name}_{profile}",
                "evaluate_g16_residual.py",
                checkpoint,
                [
                    "--trajectory",
                    name,
                    "--profile",
                    profile,
                    "--num-envs",
                    "12",
                    "--seed",
                    "1009",
                    "--peg-setup",
                    str(reports / "peg_setup.json"),
                ],
            )
        for name, profile, command in (
            ("sweep", "mild", [".3", "0", "0"]),
            ("world", "nominal", ["0", "0", "0"]),
            ("peg", "nominal", ["0", "0", "0"]),
        ):
            run(
                f"video_{name}",
                "evaluate_g16_residual.py",
                checkpoint,
                [
                    "--trajectory",
                    name,
                    "--profile",
                    profile,
                    "--num-envs",
                    "1",
                    "--seed",
                    "1009",
                    "--mode",
                    "residual",
                    "--command",
                    *command,
                    "--video-dir",
                    str(out / "videos"),
                    "--peg-setup",
                    str(reports / "peg_setup.json"),
                ],
            )
        update(state="packaging", current_job=None)
        bundle_readme = """# Frozen G16 + learned arm residual

Extract this bundle and run commands from the extracted directory in the project's
Isaac Lab environment (Python 3.12, Isaac Lab 3.0.0b2, Isaac Sim 6.0.0.1).
Use its Python as `$PY`; no changes to the original AGILE project are needed.

```bash
$PY scripts/evaluate_g16_residual.py --headless --checkpoint checkpoint.pt \\
  --trajectory sweep --profile mild --num-envs 12 --seed 1009 --output sweep.json
$PY scripts/evaluate_g16_residual.py --headless --checkpoint checkpoint.pt \\
  --trajectory peg --peg-setup peg_setup.json --num-envs 12 --seed 1009 --output peg.json
```

`arm_policy.ts` exports only the 14-action arm residual and observation normalization.
Whole-robot inference also requires the supplied frozen G16, GAC, joint mapping,
history and observation/action adapters in this source tree. This is a simulation
artifact, not a standalone hardware controller or an exact paper reproduction.

`selection.json`, `training_config.json`, and `training_source.zip` record checkpoint
selection and original training provenance. The current evaluation source includes
the corrected peg geometry. Third-party provenance and licenses are in `third_party/`.
"""
        (out / "BUNDLE_README.md").write_text(bundle_readme)
        with zipfile.ZipFile(out / "policy_bundle.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for path, name in (
                (out / "selected.pt", "checkpoint.pt"),
                (out / "arm_policy.ts", "arm_policy.ts"),
                (ROOT / "pretrained/g16/unitree_g1_velocity_e2e.onnx", "pretrained/g16/unitree_g1_velocity_e2e.onnx"),
                (ROOT / "pretrained/g16/unitree_g1_velocity_e2e.yaml", "pretrained/g16/unitree_g1_velocity_e2e.yaml"),
                (ROOT / "pretrained/g16/contract.json", "pretrained/g16/contract.json"),
                (out / "selection.json", "selection.json"),
                (reports / "peg_setup.json", "peg_setup.json"),
                (source_dir / "initial_source.zip", "training_source.zip"),
                (source_dir / "initial_config.json", "training_config.json"),
                (out / "BUNDLE_README.md", "README.md"),
                (ROOT / "pyproject.toml", "pyproject.toml"),
            ):
                if path.is_file():
                    archive.write(path, name)
            for path in sorted((ROOT / "third_party").glob("*")):
                if path.is_file():
                    archive.write(path, "third_party/" + path.name)
            for path in source_paths:
                archive.write(path, str(path.relative_to(ROOT)))
        update(
            state="completed",
            current_job=None,
            selection=selection,
            scope="Declared simulation study completed; numerical outcomes must be read from individual reports",
        )
        write(
            out / "summary.json",
            {
                "state": "completed",
                "selection": selection,
                "jobs": status["completed_jobs"],
                "paper_results_reproduced": False,
                "bundle_sha256": sha(out / "policy_bundle.zip"),
            },
        )
    except Exception:
        import traceback

        update(state="failed", error=traceback.format_exc())
        print(status["error"], flush=True)
        raise


if __name__ == "__main__":
    main()
