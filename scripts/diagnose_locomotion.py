#!/usr/bin/env python3
"""Measure frozen-policy response to fixed locomotion commands, without training."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--quality-traces", action="store_true", help="Save common foot/joint/torque audit traces")
    parser.add_argument("--wrist-trajectory", choices=["holding", "sweep"], default="holding")
    parser.add_argument(
        "--foot-height-offset",
        type=float,
        help="Explicit reward-measurement counterfactual; does not change trained policy weights",
    )
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if Path(args.output).with_suffix(".pt").resolve() == Path(args.checkpoint).resolve():
        parser.error("The output trace would overwrite the checkpoint; choose a different output basename")
    app = AppLauncher(args).app
    env = None
    try:
        import torch

        from resgac.assets.joints import ACTION_JOINTS
        from resgac.envs.tracking_env import TrackingEnv
        from resgac.envs.tracking_env_cfg import TrackingEnvCfg
        from resgac.learning.fast_sac import FastSAC, SACConfig
        from resgac.tasks.command_profiles import resolve_command_profile
        from resgac.tasks.curriculum_profiles import restore_curriculum_cfg
        from resgac.tasks.evaluation import base_motion_metrics, error_metrics, trajectory
        from resgac.tasks.locomotion_metrics import locomotion_acceptance, locomotion_trial
        from resgac.tasks.reward_profiles import resolve_reward_profile

        torch.set_num_threads(4)
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        metadata = checkpoint["metadata"]
        sac = SACConfig(**checkpoint["config"])
        sac.compile = sac.mixed_precision = False
        commands = [
            [0, 0, 0],
            [0.15, 0, 0],
            [0.3, 0, 0],
            [0.5, 0, 0],
            [-0.3, 0, 0],
            [0, 0, 0.3],
            [0, 0.3, 0],
            [0, -0.3, 0],
            [0, 0, -0.3],
        ]
        cfg = TrackingEnvCfg()
        cfg.scene.num_envs = len(commands)
        cfg.sim.device = args.device
        cfg.seed = 104729
        cfg.method, cfg.reference_frame = sac.method, metadata["frame"]
        cfg.stage, cfg.gac_integration = metadata["stage"], metadata["gac_integration"]
        cfg.action_bounds = metadata.get("action_bounds", "unit")
        cfg.foot_height_offset = metadata.get("foot_height_offset", 0.0)
        cfg.reward_profile = resolve_reward_profile(metadata=metadata)
        cfg.command_profile = resolve_command_profile(metadata=metadata)
        restore_curriculum_cfg(cfg, metadata)
        if args.foot_height_offset is not None:
            cfg.foot_height_offset = args.foot_height_offset
        cfg.domain_randomization = cfg.observation_noise = False
        cfg.workspace_path = args.workspace
        cfg.episode_length_s = max(60, args.steps * 0.02 + 1)
        env = TrackingEnv(cfg)
        from resgac.tasks.walking_audit import WalkingAudit

        audit = WalkingAudit(env) if args.quality_traces else None
        agent = FastSAC(sac, env.device)
        agent.load(args.checkpoint, optimizers=False)
        env.reset(seed=104729)
        env.commands.enabled = False
        env.commands.velocity[:] = torch.tensor(commands, device=env.device)
        env.commands.height[:] = 0.73
        env.commands.desired.copy_(env.commands.fixed)
        wrist_rest = env.commands.fixed.clone()
        env.commands.advance(env.parameters)
        active = torch.ones(len(commands), dtype=torch.bool, device=env.device)
        trace = {
            key: []
            for key in ("mask", "velocity", "omega", "raw", "foot_height", "foot_reference", "foot_force", "phase")
        }
        trace["pelvis_world"] = []
        trace["joint_position"] = []
        trace["joint_target"] = []
        trace["eef_error"] = []
        terms = {}
        sensitivity = None
        for tick in range(args.steps):
            if args.wrist_trajectory != "holding":
                env.commands.desired.copy_(trajectory(args.wrist_trajectory, tick * env.step_dt, wrist_rest))
            obs = env._get_observations()
            # command_xy and command_yaw follow the 18 pose channels.
            torch.testing.assert_close(obs["policy"][:, 18:21], env.commands.velocity)
            with torch.no_grad():
                action, mean = agent.act(obs["policy"], deterministic=True)
                if tick == 100:
                    counterfactual = obs["policy"][2:3].repeat(2, 1)
                    counterfactual[:, 18] = counterfactual.new_tensor([0.0, 0.3])
                    alternate, _ = agent.act(counterfactual, deterministic=True)
                    sensitivity = (alternate[1] - alternate[0]).cpu().tolist()
                phase = env.commands.phase.clone()
                env.set_policy_mean(mean)
                _, _, failed, timeout, extras = env.step(action)
            active &= ~(failed | timeout)
            if audit is not None:
                audit.append()
            state = env.last_reward_state
            trace["eef_error"].append(state["error"].clone().cpu())
            trace["mask"].append((active & (tick >= 50)).cpu())
            trace["phase"].append(phase.cpu())
            trace["pelvis_world"].append(extras["tracking"]["pelvis_world"].clone().cpu())
            trace["joint_position"].append(state["q"].clone().cpu())
            trace["joint_target"].append(env.joint_targets[:, env.action_joint_ids].clone().cpu())
            for key in ("velocity", "omega", "raw", "foot_height", "foot_reference", "foot_force"):
                trace[key].append(state[key].clone().cpu())
            for key, value in env.last_terms.items():
                terms.setdefault(key, []).append(value.cpu())
        trace = {key: torch.stack(value) for key, value in trace.items()}
        terms = {key: torch.stack(value) for key, value in terms.items()}
        result = {
            "state": "completed",
            "checkpoint_metadata": metadata,
            "checkpoint_sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
            "evaluation_foot_height_offset": cfg.foot_height_offset,
            "description": f"{args.wrist_trajectory} hand targets in {metadata['frame']}, 0.73m pelvis command; no noise/randomization; omit first second and failed trials' subsequent samples.",
            "wrist_trajectory": args.wrist_trajectory,
            "effective_stage_parameters": env.parameters,
            "evaluation_arguments": vars(args),
            "policy_command_inputs_verified": True,
            "joint_order": ACTION_JOINTS,
            "same_state_action_change_zero_to_0p3_command": sensitivity,
            "reward_units": "Weighted rates before the common 0.02s multiplier",
            "trials": [],
        }
        for i, command in enumerate(commands):
            valid = trace["mask"][:, i]
            if not valid.any():
                result["trials"].append({"command": command, "valid_samples": 0})
                continue
            raw = trace["raw"][valid, i, :15]
            foot = trace["foot_height"][valid, i]
            result["trials"].append(
                {
                    "command": command,
                    "valid_samples": valid.sum().item(),
                    "survived": active[i].item(),
                    "hand_tracking": error_metrics(trace["eef_error"][:, i : i + 1], trace["mask"][:, i : i + 1]),
                    "mean_velocity_body_m_s": trace["velocity"][valid, i].mean(0).tolist(),
                    "mean_omega_body_rad_s": trace["omega"][valid, i].mean(0).tolist(),
                    "nonarm_action_mean": raw.mean(0).tolist(),
                    "nonarm_action_std": raw.std(0, unbiased=False).tolist(),
                    "nonarm_action_abs_max": raw.abs().amax(0).tolist(),
                    "nonarm_target_peak_to_peak_rad": (0.25 * (raw.amax(0) - raw.amin(0))).tolist(),
                    "nonarm_joint_position_mean_rad": trace["joint_position"][valid, i, :15].mean(0).tolist(),
                    "nonarm_joint_target_mean_rad": trace["joint_target"][valid, i, :15].mean(0).tolist(),
                    "foot_height_mean_m": foot.mean(0).tolist(),
                    "foot_height_peak_to_peak_m": (foot.amax(0) - foot.amin(0)).tolist(),
                    "foot_contact_fraction": (trace["foot_force"][valid, i] > 5).float().mean(0).tolist(),
                    "reference_height_min_max_m": [
                        trace["foot_reference"][valid, i].amin(0).tolist(),
                        trace["foot_reference"][valid, i].amax(0).tolist(),
                    ],
                    "mean_reward_terms": {key: value[valid, i].mean().item() for key, value in terms.items()},
                    "pose_based_motion": base_motion_metrics(
                        trace["pelvis_world"][:, i : i + 1], trace["mask"][:, i : i + 1], env.step_dt, command[:2]
                    ),
                }
            )
        output = Path(args.output)
        result["locomotion_trials"] = [
            locomotion_trial(trace, i, command, active[i].item(), env.step_dt) for i, command in enumerate(commands)
        ]
        result["locomotion_acceptance"] = locomotion_acceptance(result["locomotion_trials"])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
        torch.save({**trace, "reward_terms": terms}, output.with_suffix(".pt"))
        if audit is not None:
            audit.save(output.with_suffix(".quality.pt"))
        print(json.dumps(result), flush=True)
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
