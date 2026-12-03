#!/usr/bin/env python3
"""Evaluate a frozen Stage C policy over lower translation and turning commands."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--magnitudes", nargs="+", type=float, default=[0.05, 0.10, 0.15, 0.20, 0.30])
    parser.add_argument("--steps", type=int, default=3000)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.steps < 100 or any(not math.isfinite(v) or v <= 0 or v > 0.3 for v in args.magnitudes):
        parser.error("Use at least 100 steps and finite command magnitudes in (0, 0.3].")
    if len(set(args.magnitudes)) != len(args.magnitudes):
        parser.error("Command magnitudes must be unique.")
    output = Path(args.output)
    if output.with_suffix(".pt").resolve() == Path(args.checkpoint).resolve():
        parser.error("Output trace must not overwrite the checkpoint.")
    if output.exists() or output.with_suffix(".pt").exists():
        parser.error("Choose a new output path; existing evaluation artifacts are not overwritten.")
    checkpoint_sha = sha256(args.checkpoint)
    workspace_sha = sha256(args.workspace)
    app = AppLauncher(args).app
    env = None
    try:
        import torch

        from resgac.envs.tracking_env import TrackingEnv
        from resgac.envs.tracking_env_cfg import TrackingEnvCfg
        from resgac.learning.fast_sac import FastSAC, SACConfig
        from resgac.tasks.command_profiles import resolve_command_profile
        from resgac.tasks.directional_evaluation import heading_drift
        from resgac.tasks.evaluation import error_metrics
        from resgac.tasks.locomotion_metrics import locomotion_trial
        from resgac.tasks.reward_profiles import resolve_reward_profile

        torch.set_num_threads(4)
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        metadata = checkpoint["metadata"]
        if metadata["stage"] != "C" or metadata["workspace_sha256"] != workspace_sha:
            raise ValueError("Expected a Stage C checkpoint and its recorded workspace.")
        sac = SACConfig(**checkpoint["config"])
        sac.compile = sac.mixed_precision = False
        directions = {
            "forward": (1, 0, 0),
            "backward": (-1, 0, 0),
            "left": (0, 1, 0),
            "right": (0, -1, 0),
            "turn_left": (0, 0, 1),
            "turn_right": (0, 0, -1),
        }
        trials = [{"direction": "stand", "magnitude": 0.0, "command": [0.0, 0.0, 0.0]}]
        trials.extend(
            {"direction": name, "magnitude": magnitude, "command": [magnitude * v for v in vector]}
            for magnitude in args.magnitudes
            for name, vector in directions.items()
        )
        cfg = TrackingEnvCfg()
        cfg.scene.num_envs = len(trials)
        cfg.sim.device = args.device
        cfg.seed = 104729
        cfg.method, cfg.reference_frame = sac.method, metadata["frame"]
        cfg.stage, cfg.gac_integration = metadata["stage"], metadata["gac_integration"]
        cfg.action_bounds = metadata["action_bounds"]
        cfg.foot_height_offset = metadata["foot_height_offset"]
        cfg.reward_profile = resolve_reward_profile(metadata=metadata)
        cfg.command_profile = resolve_command_profile(metadata=metadata)
        cfg.domain_randomization = cfg.observation_noise = False
        cfg.workspace_path = args.workspace
        cfg.episode_length_s = max(60, args.steps * 0.02 + 1)
        env = TrackingEnv(cfg)
        agent = FastSAC(sac, env.device)
        agent.load(args.checkpoint, optimizers=False)
        env.reset(seed=104729)
        requested = torch.tensor([r["command"] for r in trials], device=env.device)
        env.commands.enabled = False
        env.commands.velocity.copy_(requested)
        env.commands.height[:] = 0.73
        env.commands.desired.copy_(env.commands.fixed)
        env.commands.advance(env.parameters)
        active = torch.ones(len(trials), dtype=torch.bool, device=env.device)
        first_failure = torch.full((len(trials),), -1, dtype=torch.long, device=env.device)
        trace = {k: [] for k in ("mask", "pelvis_world", "eef_error", "foot_height", "foot_force", "velocity", "omega")}
        rewards = {}
        for tick in range(args.steps):
            obs = env._get_observations()
            torch.testing.assert_close(obs["policy"][active, 18:21], requested[active])
            with torch.no_grad():
                action, mean = agent.act(obs["policy"], deterministic=True)
                env.set_policy_mean(mean)
                _, _, failed, timeout, extras = env.step(action)
            newly_failed = active & (failed | timeout)
            first_failure[newly_failed] = tick
            active &= ~(failed | timeout)
            state = env.last_reward_state
            trace["mask"].append((active & (tick >= 50)).cpu())
            trace["pelvis_world"].append(extras["tracking"]["pelvis_world"].detach().cpu().clone())
            trace["eef_error"].append(state["error"].detach().cpu().clone())
            for k in ("foot_height", "foot_force", "velocity", "omega"):
                trace[k].append(state[k].detach().cpu().clone())
            for k, value in env.last_terms.items():
                rewards.setdefault(k, []).append(value.detach().cpu().clone())
            if (tick + 1) % 500 == 0:
                print(f"Speed sweep {tick + 1}/{args.steps}; active {int(active.sum())}/{len(trials)}", flush=True)
        trace = {k: torch.stack(v) for k, v in trace.items()}
        trace["reward_terms"] = {k: torch.stack(v) for k, v in rewards.items()}
        rows = []
        late = {**trace, "mask": trace["mask"].clone()}
        late["mask"][:-1000] = False
        for i, trial in enumerate(trials):
            command = trial["command"]
            row = locomotion_trial(trace, i, command, bool(active[i]), env.step_dt)
            # The old fixed 0.15 threshold is unsuitable for a lower-speed sweep.
            old_checks = row.pop("checks", {})
            row.pop("passed", None)
            row.update(trial)
            row.update(heading_drift(trace["pelvis_world"][:, i], trace["mask"][:, i]))
            row["first_failure_step"] = int(first_failure[i])
            row["hand_tracking"] = error_metrics(trace["eef_error"][:, i : i + 1], trace["mask"][:, i : i + 1])
            row["alternating_steps"] = old_checks.get("alternating_steps")
            magnitude = trial["magnitude"]
            if magnitude and row["base_motion_samples"]:
                actual = (
                    row["mean_yaw_rate_rad_s"] * math.copysign(1, command[2])
                    if command[2]
                    else row["velocity_along_command_m_s"]
                )
                row["actual_along_command"] = actual
                row["command_ratio"] = actual / magnitude
                row["absolute_mean_speed_error"] = abs(actual - magnitude)
                final = locomotion_trial(late, i, command, bool(active[i]), env.step_dt)
                row["last_20s_actual_along_command"] = None
                if final["base_motion_samples"]:
                    row["last_20s_actual_along_command"] = (
                        final["mean_yaw_rate_rad_s"] * math.copysign(1, command[2])
                        if command[2]
                        else final["velocity_along_command_m_s"]
                    )
            else:
                row.update(actual_along_command=None, command_ratio=None, absolute_mean_speed_error=None)
            rows.append(row)
        if sha256(args.checkpoint) != checkpoint_sha:
            raise RuntimeError("Checkpoint changed during evaluation.")
        result = {
            "state": "completed",
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "checkpoint_sha256": checkpoint_sha,
            "checkpoint_metadata": metadata,
            "workspace_sha256": workspace_sha,
            "arguments": vars(args),
            "seed": 104729,
            "duration_s": args.steps * env.step_dt,
            "description": "Frozen deterministic policy, nominal dynamics, fixed H0 wrists, 0.73 m height. Common zero initial gait phase, no observation noise/randomization. First second and samples from first failure onward excluded. One trial per command; not a robustness study.",
            "policy_command_inputs_verified": True,
            "source_sha256": {str(p): sha256(p) for p in sorted(Path("resgac").rglob("*.py"))},
            "evaluator_sha256": sha256(__file__),
            "rows": rows,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(trace, output.with_suffix(".pt"))
        result["trace_sha256"] = sha256(output.with_suffix(".pt"))
        output.write_text(json.dumps(result, indent=2) + "\n")
        print(f"Completed {len(rows)} trials; {sum(r['survived'] for r in rows)} survived. {output}", flush=True)
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
