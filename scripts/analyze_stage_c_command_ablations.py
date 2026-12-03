#!/usr/bin/env python3
"""Audit the completed command-sampling experiment using its saved traces."""

import hashlib
import json
import math
import sys
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze_stage_c_reward_ablations as reward_review

from resgac.tasks.directional_evaluation import directional_review
from resgac.tasks.locomotion_metrics import REQUIRED_COMMANDS

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "outputs/stage_c_command_ablations"
OUT = ROOT / "review"
reward_review.ROOT = REPO
TRANSLATIONS = reward_review.TRANSLATIONS
TURNS = reward_review.TURNS
sha256 = reward_review.sha256


def finite_tree(value):
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite_tree(v) for v in value.values())
    if isinstance(value, list | tuple):
        return all(finite_tree(v) for v in value)
    return not isinstance(value, float) or math.isfinite(value)


def inspect_evaluation(path, checkpoint, saved_review):
    data = reward_review.analyze(path, checkpoint)
    report = json.loads(path.read_text())
    trace = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
    assert finite_tree(trace)
    assert report["policy_command_inputs_verified"]
    review = directional_review(report, trace)
    assert review == saved_review, path
    assert trace["mask"].shape == (3000, 9)
    assert (trace["mask"].sum(0) == 2950).all()
    data["engineering_acceptance"] = review["engineering_acceptance"]
    for i, row in enumerate(data["rows"]):
        strict = review["rows"][i]
        for key in (
            "heading_change_deg",
            "peak_heading_excursion_deg",
            "command_ratio",
            "engineering_checks",
            "engineering_passed",
        ):
            row[key] = strict[key]
        for key, val in row["hand_tracking"].items():
            assert math.isclose(val, strict["hand_tracking"][key], abs_tol=1e-6)
        mask = trace["mask"][:, i]
        terms = {k: float(v[mask, i].mean()) for k, v in trace["reward_terms"].items()}
        assert all(math.isclose(v, report["trials"][i]["mean_reward_terms"][k], abs_tol=1e-6) for k, v in terms.items())
        row["mean_reward_terms"] = terms
    by_command = {tuple(r["command"]): r for r in data["rows"]}
    moving = [by_command[c] for c in REQUIRED_COMMANDS if any(c)]
    data["summary"].update(
        engineering_passes=review["engineering_acceptance"]["passed_commands"],
        minimum_moving_command_ratio=min(r["command_ratio"] for r in moving),
        translation_peak_heading_deg=[by_command[c]["peak_heading_excursion_deg"] for c in TRANSLATIONS],
        translation_net_heading_deg=[by_command[c]["heading_change_deg"] for c in TRANSLATIONS],
        max_translation_peak_heading_deg=max(by_command[c]["peak_heading_excursion_deg"] for c in TRANSLATIONS),
        moving_torque_saturation_fraction=max(r["torque_saturation_fraction"] for r in moving),
    )
    late = {tuple(r["command"]): r for r in data["last_20s_rows"]}
    data["last_20s_speed_ratios"] = [late[c]["velocity_along_command_m_s"] / 0.3 for c in TRANSLATIONS] + [
        late[c]["mean_yaw_rate_rad_s"] / c[2] for c in TURNS
    ]
    data["source_sha256"] = {suffix: sha256(path.with_suffix(suffix)) for suffix in (".json", ".pt", ".quality.pt")}
    return data


def plot(cases, logs):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    selected = ("initial_25000", "control_30000", "control_35000", "balanced_35000")
    labels = ("Initial 25k", "Control 30k", "Control 35k", "Balanced 35k")
    colors = ("#64748b", "#81b7dd", "#1976a3", "#d17a25")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for i, (key, label, color) in enumerate(zip(selected, labels, colors, strict=True)):
        s = cases[key]["summary"]
        offset = (i - 1.5) * 0.19
        axes[0, 0].bar(np.arange(4) + offset, s["directional_speeds_m_s"], 0.19, label=label, color=color)
        axes[0, 1].bar(np.arange(2) + offset, s["signed_turn_rates_rad_s"], 0.19, color=color)
        axes[1, 0].bar(np.arange(4) + offset, s["translation_peak_heading_deg"], 0.19, color=color)
        axes[1, 1].bar(label, s["moving_hand_position_mm"], color=color)
    for ax in axes[0]:
        ax.axhline(0.3, color="#475569", ls="--", label="Command")
        ax.axhline(0.24, color="#be123c", ls=":", label="80% target")
        ax.set_ylim(0, 0.33)
    axes[0, 0].set(
        xticks=range(4),
        xticklabels=["Forward", "Backward", "Left", "Right"],
        ylabel="Mean speed along command (m/s)",
        title="Translation",
    )
    axes[0, 1].set(
        xticks=range(2), xticklabels=["Left turn", "Right turn"], ylabel="Mean signed yaw rate (rad/s)", title="Turning"
    )
    axes[1, 0].axhline(10, color="#be123c", ls=":")
    axes[1, 0].set(
        xticks=range(4),
        xticklabels=["Forward", "Backward", "Left", "Right"],
        ylabel="Peak heading excursion over scored 59 s (degrees)",
        title="Uncommanded heading drift",
    )
    axes[1, 1].set(ylabel="Mean wrist position error (mm)", title="Six required moving trials; both wrists")
    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=6, frameon=False)
    fig.suptitle("Stage C command-sampling study: nominal 60-second fixed-command trials", fontsize=14)
    fig.savefig(OUT / "comparison.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for name, color in (("control", "#1976a3"), ("balanced", "#d17a25")):
        iterations = [25000, 27500, 30000, 32500, 35000]
        snapshots = [cases["initial_25000"]] + [cases[f"{name}_{it}"] for it in iterations[1:]]
        for ax, key, title in zip(
            axes[0],
            ["minimum_moving_command_ratio", "max_translation_peak_heading_deg", "moving_hand_orientation_deg"],
            [
                "Weakest of six moving command ratios",
                "Worst translation heading excursion (deg)",
                "Mean wrist orientation error (deg)",
            ],
            strict=True,
        ):
            ax.plot(iterations, [v["summary"][key] for v in snapshots], "o-", label=name, color=color)
            ax.set_title(title)
        valid = [r for r in logs[name] if "critic_loss" in r]
        for ax, key, scale, title in zip(
            axes[1],
            ["moving_velocity_error", "mean_episode_length", "target_edge_mass"],
            [1, 0.02, 1],
            [
                "Training velocity error (different command mixtures)",
                "Training episode length (s; maximum 20)",
                "Critic target mass at support edges",
            ],
            strict=True,
        ):
            values = np.array([r[key] * scale for r in valid])
            ax.plot(
                [r["stage_iteration"] for r in valid][4:],
                np.convolve(values, np.ones(5) / 5, mode="valid"),
                color=color,
                label=name,
            )
            ax.set_title(title)
    axes[0, 0].axhline(0.8, color="#be123c", ls=":")
    axes[0, 1].axhline(10, color="#be123c", ls=":")
    axes[1, 2].set_yscale("log")
    for ax in axes.flat:
        ax.set_xlabel("Stage C iteration")
        ax.grid(alpha=0.15)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("No consistent improvement across checkpoints; one training seed", fontsize=14)
    fig.savefig(OUT / "progress.png", dpi=160)
    plt.close(fig)


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    study = json.loads((ROOT / "study.json").read_text())
    assert study["state"] == "completed"
    assert sha256(ROOT / "initial.pt") == study["initial_sha256"]
    # The working tree may now contain later-stage changes. Verify the code
    # captured by each training run rather than requiring the repository to freeze.
    for branch in ("control", "balanced"):
        with zipfile.ZipFile(ROOT / branch / "resume_source.zip") as archive:
            assert all(
                hashlib.sha256(archive.read(name)).hexdigest() == digest
                for name, digest in study["source_sha256"].items()
            )
    initial_path = REPO / "outputs/stage_c_reward_ablations/review/tracking_25000_60s.json"
    assert sha256(initial_path) == sha256(ROOT / "initial_evaluation.json")
    assert sha256(initial_path.with_suffix(".pt")) == sha256(ROOT / "initial_evaluation.pt")
    cases = {"initial_25000": inspect_evaluation(initial_path, ROOT / "initial.pt", study["initial_review"])}
    logs, validation, shared = {}, {}, []
    initial = torch.load(ROOT / "initial.pt", map_location="cpu", weights_only=True)
    assert finite_tree(initial)
    for name in ("control", "balanced"):
        job = study["jobs"][name]
        assert job["state"] == "completed" and job["exit_code"] == 0
        config = json.loads((ROOT / name / "resume_config.json").read_text())
        assert config["resume_checkpoint_sha256"] == study["initial_sha256"]
        shared.append({k: v for k, v in config["arguments"].items() if k not in ("run_dir", "command_profile")})
        logs[name] = [json.loads(line) for line in (ROOT / name / "metrics.jsonl").read_text().splitlines()]
        assert finite_tree(logs[name])
        assert logs[name][-1]["stage_iteration"] == 35000
        for iteration in study["checkpoint_iterations"]:
            ev = job["evaluations"][str(iteration)]
            assert ev["state"] == "completed" and ev["exit_code"] == 0
            path = ROOT / name / f"diagnostic_{iteration}_60s.json"
            checkpoint = ROOT / name / f"checkpoint_C_{iteration}.pt"
            cp = torch.load(checkpoint, map_location="cpu", weights_only=True)
            assert finite_tree(cp)
            assert cp["metadata"]["stage_iteration"] == iteration
            assert cp["metadata"]["command_profile"] == job["command_profile"]
            assert cp["metadata"]["reward_profile"] == "tracking"
            assert cp["metadata"]["reward_overrides"] == study["reward_overrides"]
            saved = json.loads((ROOT / name / f"review_{iteration}.json").read_text())
            cases[f"{name}_{iteration}"] = inspect_evaluation(path, checkpoint, saved)
        final = torch.load(ROOT / name / "stage_C.pt", map_location="cpu", weights_only=True)
        for component in ("actor", "critic", "target", "actor_norm", "critic_norm"):
            for k, value in cp[component].items():
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(value, final[component][k], rtol=0, atol=0)
        late = [r for r in logs[name] if r["stage_iteration"] > 34000]
        validation[name] = {
            "checkpoint_and_optimizer_tensors_finite": True,
            "stage_C_matches_numbered_final_weights": True,
            "evaluation_hashes_and_recomputed_metrics_match": True,
            "training_exit_code": job["exit_code"],
            "evaluation_exit_codes": [v["exit_code"] for v in job["evaluations"].values()],
            "max_actor_parameter_change_from_initial": max(
                float((v - initial["actor"][k]).abs().max()) for k, v in cp["actor"].items()
            ),
            "last_1000_iteration_means": {
                k: float(np.mean([r[k] for r in late]))
                for k in ("moving_velocity_error", "mean_episode_length", "critic_loss", "target_edge_mass", "alpha")
            },
            "last_1000_command_category_fractions": {
                k: float(np.mean([r["command_category_fractions"][k] for r in late]))
                for k in late[0]["command_category_fractions"]
            },
        }
    assert shared[0] == shared[1]
    result = {
        "scope": "Completed 25k-to-35k command sampling study; one training seed, fixed nominal evaluation seed. No new training or simulation runs in this review.",
        "limitations": "Nine 60-second trials per checkpoint. First second excluded; fixed hands and height, no observation noise or domain randomization. The 0.5 m/s forward probe is outside Stage C training range. Engineering targets are not paper benchmarks. Last-20s metrics are a transient check, not independent trials.",
        "metric_limits": "Body-frame speed comes from pelvis-pose differences; yaw is unwrapped. Wrist errors average both hands over six required moving commands. Foot stance-point speed includes rolling/contact deformation; reported torque is an actuator estimate. Compare frozen-policy commands, not aggregate rewards across different training distributions.",
        "study_sha256": sha256(ROOT / "study.json"),
        "initial_checkpoint_sha256": study["initial_sha256"],
        "archived_training_sources_match_study": True,
        "shared_arguments_verified": True,
        "new_evaluation_trials": 72,
        "reused_initial_trials": 9,
        "validation": validation,
        "cases": cases,
    }
    (OUT / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(cases, logs)
    for name, value in cases.items():
        print(name, json.dumps(value["summary"]))
        print("last20 ratios", value["last_20s_speed_ratios"])
    print("validation", json.dumps(validation))


if __name__ == "__main__":
    main()
