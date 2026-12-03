#!/usr/bin/env python3
"""Audit completed study artifacts and produce a concise research report."""

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", default="outputs/g16/completion")
    args = parser.parse_args()
    root = Path(args.directory)
    pipeline = load(root / "pipeline_status.json")
    if pipeline["state"] != "completed":
        raise RuntimeError("The study pipeline has not completed")
    selection = load(root / "selection.json")
    reports = {
        path.stem: load(path)
        for path in (root / "evaluations").glob("*.json")
        if not path.name.endswith(".command.json")
    }
    assert all(report["state"] == "completed" for report in reports.values())
    import imageio.v2 as imageio
    import matplotlib
    import torch

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from resgac.controllers.se3 import inverse
    from resgac.learning.fast_sac import FastSAC, SACConfig

    torch.set_num_threads(2)
    cp = torch.load(root / "selected.pt", map_location="cpu", weights_only=True)
    cfg = SACConfig(**cp["config"])
    cfg.compile = cfg.mixed_precision = False
    agent = FastSAC(cfg, "cpu")
    agent.load(root / "selected.pt", optimizers=False)
    exported = torch.jit.load(str(root / "arm_policy.ts"))
    sample = torch.randn(16, agent.actor_dim)
    torch.testing.assert_close(exported(sample), agent.act(sample, deterministic=True)[0])
    bundle = root / "policy_bundle.zip"
    bundle_hash = hashlib.sha256(bundle.read_bytes()).hexdigest()
    assert bundle_hash == load(root / "summary.json")["bundle_sha256"]
    with zipfile.ZipFile(bundle) as archive:
        assert archive.testzip() is None
        assert archive.read("checkpoint.pt") == (root / "selected.pt").read_bytes()
        assert archive.read("arm_policy.ts") == (root / "arm_policy.ts").read_bytes()
        assert (
            hashlib.sha256(archive.read("pretrained/g16/unitree_g1_velocity_e2e.onnx")).hexdigest()
            == cp["metadata"]["contract"]["walker_sha256"]
        )
        for name in ("README.md", "pyproject.toml", "resgac/envs/g16_peg_env.py", "scripts/evaluate_g16_residual.py"):
            assert name in archive.namelist()
        assert json.loads(archive.read("peg_setup.json"))["checkpoint_sha256"] == selection["selected_sha256"]
    trace_audit = []
    peg_final = {}
    for label, data in reports.items():
        tasks = set(data.get("results", {})) & {"world", "peg"}
        if not tasks:
            continue
        traces = torch.load(root / "evaluations" / f"{label}.pt", map_location="cpu", weights_only=True)
        for task in tasks:
            for mode, result in data["results"][task].items():
                trace = traces[f"{task}_{mode}"]
                difference = (trace["error"] - inverse(trace["desired_world"]) @ trace["eef_world"]).abs().max().item()
                assert difference < 5e-5, (label, mode, difference)
                row = {"job": label, "mode": mode, "world_transform_max_difference": difference}
                if task == "world":
                    xy = trace["pelvis_world"][..., :2, 3]
                    row["mean_pelvis_xy_excursion_m"] = (xy.amax(0) - xy.amin(0)).mean(0).tolist()
                if task == "peg":
                    flags = trace["peg_eligible_inserted"]
                    streak = torch.zeros(flags.shape[1], dtype=torch.long)
                    longest = streak.clone()
                    for flag in flags:
                        streak = torch.where(flag, streak + 1, 0)
                        longest = torch.maximum(longest, streak)
                    assert longest.tolist() == result["longest_insertion_ticks"]
                    assert int((longest >= 10).sum()) == result["successes"]
                    row["insertion_counter_verified"] = True
                    row["inserted_at_final_tick"] = int(flags[-1].sum())
                    peg_final[(label, mode)] = row["inserted_at_final_tick"]
                trace_audit.append(row)
    video_audit = []
    for name in ("sweep", "world", "peg"):
        path = root / f"videos/{name}_residual.mp4"
        reader = imageio.get_reader(path)
        metadata = reader.get_meta_data()
        frames = 0
        for i, frame in enumerate(reader):
            if i in (50, 250, 375):
                imageio.imwrite(path.with_name(f"{name}_frame_{i}.png"), frame)
            frames += 1
        reader.close()
        assert frames == 500 and metadata["fps"] == 25 and tuple(metadata["size"]) == (1280, 832)
        video_audit.append({"path": str(path), "frames": frames, "fps": 25, "seconds": 20, "fully_decoded": True})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    training = []
    for seed in (42, 43, 44):
        folder = root / f"seed_{seed}"
        status = load(folder / "status.json")
        assert status["state"] == "completed" and status["iteration"] == 20000 and status["walker_weights_unchanged"]
        assert status["arm_actor_updated"] and status["learning_updates"] > 0
        metrics = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
        steps = [r["iteration"] for r in metrics]
        axes[0].plot(steps, [r["hand_position_mm"] for r in metrics], label=f"Seed {seed}")
        valid = [r for r in metrics if r.get("mean_episode_length") is not None]
        axes[1].plot(
            [r["iteration"] for r in valid], [r["mean_episode_length"] * 0.02 for r in valid], label=f"Seed {seed}"
        )
        training.append(
            {
                "seed": seed,
                "iterations": status["iteration"],
                "updates": status["learning_updates"],
                "walker_weights_unchanged": True,
                "elapsed_seconds": status["elapsed_seconds"],
            }
        )
    axes[0].set(
        title="Stochastic training hand error", xlabel="Iteration", ylabel="Mean position error (mm)", ylim=(0, 180)
    )
    axes[1].set(title="Recent training episode duration", xlabel="Iteration", ylabel="Seconds", ylim=(0, 21))
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.savefig(root / "training_curves.png", dpi=180)
    plt.close(fig)
    summaries = []
    for label, data in sorted(reports.items()):
        if label.startswith(("validation_", "video_")) or label == "peg_setup":
            continue
        for task, modes in data.get("results", {}).items():
            nominal, residual = modes["nominal"], modes["residual"]
            row = {
                "case": label,
                "task": task,
                "nominal_position_mm": nominal["position_mm_mean"],
                "residual_position_mm": residual["position_mm_mean"],
                "nominal_orientation_deg": nominal["orientation_deg_mean"],
                "residual_orientation_deg": residual["orientation_deg_mean"],
                "trials": len(residual["trials"]),
                "residual_survivors": sum(t["survived"] for t in residual["trials"]),
                "nominal_survivors": sum(t["survived"] for t in nominal["trials"]),
                "position_improvement_percent": (
                    100 * (1 - residual["position_mm_mean"] / nominal["position_mm_mean"])
                    if nominal["position_mm_mean"] and residual["position_mm_mean"] is not None
                    else None
                ),
                "passed": data["acceptance"][task]["passed"],
                "checks": data["acceptance"][task]["checks"],
                "horizon_seconds": residual["horizon_seconds"],
            }
            if task == "peg":
                row.update(
                    nominal_success_rate=nominal["success_rate"],
                    residual_success_rate=residual["success_rate"],
                    preparation_fraction=residual["preparation_success_fraction"],
                    nominal_preparation_fraction=nominal["preparation_success_fraction"],
                    nominal_inserted_at_end=peg_final[(label, "nominal")],
                    residual_inserted_at_end=peg_final[(label, "residual")],
                )
            summaries.append(row)
    preflight = []
    for name in ("initial", "mass", "friction", "gains", "push", "mild"):
        data = load(root / f"preflight/{name}.json")
        assert data["state"] == "completed"
        result = data["results"]["holding"]["nominal"]
        preflight.append(
            {"profile": name, "survival_fraction": result["survival_fraction"], "trials": len(result["trials"])}
        )
    repeated_mild = {}
    for task in ("holding", "sweep", "infinity"):
        rows = [r for r in summaries if r["case"].startswith("mild_") and r["task"] == task]
        values = [r["residual_position_mm"] for r in rows if r["residual_position_mm"] is not None]
        if values:
            repeated_mild[task] = {
                "evaluation_seeds": len(rows),
                "mean_position_mm": sum(values) / len(values),
                "position_mm_range": [min(values), max(values)],
                "passed_all_seeds": all(r["passed"] for r in rows),
            }
    audit = {
        "state": "completed",
        "paper_results_reproduced": False,
        "training": training,
        "selection": selection,
        "preflight": preflight,
        "benchmark_rows": summaries,
        "repeated_mild": repeated_mild,
        "videos": video_audit,
        "trace_checks": trace_audit,
        "export_matches_checkpoint": True,
        "bundle_sha256": bundle_hash,
        "bundle_integrity_verified": True,
        "residual_trials": sum(r["trials"] for r in summaries),
        "residual_survivors": sum(r["residual_survivors"] for r in summaries),
        "failed_acceptance_cases": [f"{r['case']}/{r['task']}" for r in summaries if not r["passed"]],
    }
    (root / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    lines = [
        "# Frozen G16 simulation study",
        "",
        "This is a pretrained-walker variant of ResGAC. The original jointly trained checkpoints remain separate; no exact paper-score or hardware reproduction is claimed.",
        "",
        f"Three independent seeds completed 20,000 iterations each with 1,024 environments. Selected **{selection['selected']['name']}** using held-out mild-envelope validation (seed 104729); final tests use seeds 1009, 1013 and 1019.",
        "",
        "The selected checkpoint passed every selection check."
        if selection["passed_selection"]
        else "**No candidate passed every selection check. The retained checkpoint is experimental and was not promoted as validated.**",
        "",
        f"Final benchmark survival: **{audit['residual_survivors']}/{audit['residual_trials']} learned-residual trials**. Acceptance failures are listed explicitly below.",
        "",
        "## Training and checkpoint selection",
        "",
        "| Candidate | Validation position error (mm) | Passed all validation checks |",
        "| --- | ---: | --- |",
    ]
    for c in selection["candidates"]:
        score = "—" if c["score_mm"] is None else f"{c['score_mm']:.2f}"
        lines.append(f"| {c['name']} | {score} | {c['passed']} |")
    lines.extend(
        [
            "",
            "![Training curves](training_curves.png)",
            "",
            "## Final evaluations",
            "",
            "Each position-error entry averages both hands over valid samples. Survival is reported separately; data after first failure never contributes. Setpoint tests cover 25 two-second intervals and score their second halves. Other tests omit their first second.",
            "",
            "| Case | Task | GAC mm | Learned mm | Learned survivors | Acceptance |",
            "| --- | --- | ---: | ---: | --- | --- |",
        ]
    )
    for r in summaries:
        a = "—" if r["nominal_position_mm"] is None else f"{r['nominal_position_mm']:.2f}"
        b = "—" if r["residual_position_mm"] is None else f"{r['residual_position_mm']:.2f}"
        lines.append(
            f"| {r['case']} | {r['task']} | {a} | {b} | {r['residual_survivors']}/{r['trials']} | {'pass' if r['passed'] else 'fail'} |"
        )
    lines.extend(["", "Across the three held-out mild-envelope seeds:", ""])
    for task, values in repeated_mild.items():
        low, high = values["position_mm_range"]
        lines.append(
            f"- {task}: mean learned position error {values['mean_position_mm']:.2f} mm; "
            f"per-seed range {low:.2f}–{high:.2f} mm; passed every seed: {values['passed_all_seeds']}."
        )
    lines.extend(
        [
            "",
            "## Physical peg insertion",
            "",
            "The collision model uses a 25 mm diameter, 100 mm long wrist-attached cylinder and a 35 mm, 64-sided bore. The final wrist target is the known relaxed pose. A fixture-free preparation run supplies an initial withdrawn joint pose; the actual scene verifies the complete peg front face is outside the bore with at least 1 mm clearance before scoring. Success requires 25 mm tip depth, clearance at both bore faces, and ten consecutive valid control ticks while upright. Registration error is sampled within ±2 mm per world axis.",
            "",
        ]
    )
    for r in summaries:
        if r["task"] == "peg":
            lines.append(
                f"- {r['case']}: GAC success {100 * r['nominal_success_rate']:.1f}%; learned success {100 * r['residual_success_rate']:.1f}%; valid free-start preparation GAC/learned {100 * r['nominal_preparation_fraction']:.1f}%/{100 * r['preparation_fraction']:.1f}%. Still inserted at the final tick: GAC {r['nominal_inserted_at_end']}/{r['trials']}, learned {r['residual_inserted_at_end']}/{r['trials']}."
            )
    lines.extend(
        [
            "",
            "Earlier peg diagnostics found a fixture outside the tested workspace, an invalid free start, and then a tool-clearance obstruction: the 80 mm peg caused the wrist collider to hit the bore face at about 23.5 mm tip depth. Mesh inspection found the wrist extends 41.5 mm along the tool axis. The corrected 100 mm peg and 20 mm fixture shift preserve scored wrist targets and leave 13.5 mm wrist clearance; preparation uses 50 mm withdrawal. Success thresholds were unchanged. The affected tests were rerun; old reports/traces are retained in `archive/`, with the geometry evidence in `benchmark_smoke/peg_geometry_correction.json`.",
            "",
            "## Limits and failed checks",
            "",
        ]
    )
    for r in summaries:
        if not r["passed"]:
            detail = f"- {r['case']}/{r['task']}: " + ", ".join(k for k, v in r["checks"].items() if not v) + "."
            if r["nominal_orientation_deg"] is not None and r["residual_orientation_deg"] is not None:
                detail += (
                    f" Mean orientation error GAC/learned: {r['nominal_orientation_deg']:.2f}°/"
                    f"{r['residual_orientation_deg']:.2f}°."
                )
            lines.append(detail)
    if not audit["failed_acceptance_cases"]:
        lines.append("All declared acceptance checks passed in this study.")
    lines.extend(
        [
            "",
            "The procedural references, fixture, randomization ranges and thresholds are local experiment choices. Pick/place is an end-effector trajectory, not grasping an object. Pushes are velocity perturbations, not calibrated physical force pulses. No terrain, external payload, real robot, original author datasets or hardware timing validation is included. Three training seeds give a small reproducibility sample, not a universal robustness guarantee.",
            "",
            "## Artifacts",
            "",
            "- [Selected checkpoint](selected.pt)",
            "- [Policy bundle with source and licenses](policy_bundle.zip)",
            "- [Audit data](audit.json)",
            "- [Robust walking and hand sweep video](videos/sweep_residual.mp4)",
            "- [World-frame tracking video](videos/world_residual.mp4)",
            "- [Peg insertion video](videos/peg_residual.mp4)",
            "",
            "The arm export requires the frozen G16 controller, GAC and their observation/action adapters. It is not a standalone whole-robot hardware policy.",
            "",
        ]
    )
    (root / "REPORT.md").write_text("\n".join(lines))
    print(
        json.dumps(
            {
                "state": "completed",
                "selected": selection["selected"]["name"],
                "survivors": audit["residual_survivors"],
                "trials": audit["residual_trials"],
                "failed_acceptance_cases": audit["failed_acceptance_cases"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
