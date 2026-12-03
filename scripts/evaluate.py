#!/usr/bin/env python3
"""Deterministic tracking, holding, world-frame, and physical peg benchmarks."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--suite", choices=["tracking", "holding", "world", "peg"], default="tracking")
    p.add_argument("--num-envs", type=int, default=20)
    p.add_argument("--steps", type=int, help="Override benchmark length for integration checks")
    p.add_argument("--seed", type=int, default=104729)
    p.add_argument("--workspace", default="outputs/workspace_eval_fixture.pt")
    p.add_argument("--output", default="outputs/evaluation.json")
    p.add_argument("--save-traces", action="store_true")
    p.add_argument("--video-dir", help="Record env 0 to one annotated MP4 per task; requires --enable_cameras")
    p.add_argument("--video-stride", type=int, default=2, help="Capture every N control steps (default: 25 fps)")
    p.add_argument(
        "--follow-camera", action="store_true", help="Keep the recording camera centered on the moving pelvis"
    )
    p.add_argument(
        "--compensation-frequency", type=float, help="Explicit fitted natural frequency in rad/s; disabled by default"
    )
    p.add_argument("--compensation-damping", type=float, default=1.0)
    p.add_argument("--registration-noise-mm", type=float, default=2.0)
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if args.video_stride < 1:
        p.error("--video-stride must be positive")
    if args.video_dir:
        if args.num_envs != 1:
            p.error("Use --num-envs 1 for the fixed recording camera")
        args.enable_cameras = True
    app = AppLauncher(args).app
    env = None
    video = None
    code = 1
    report = {
        "state": "initializing",
        "reference_data": "New procedural held-out trajectories; original recordings unavailable",
    }
    try:
        import torch

        from resgac.controllers.se3 import inverse
        from resgac.envs.tracking_env import TrackingEnv
        from resgac.envs.tracking_env_cfg import TrackingEnvCfg
        from resgac.learning.fast_sac import FastSAC, SACConfig
        from resgac.tasks.command_profiles import resolve_command_profile
        from resgac.tasks.curriculum_profiles import restore_curriculum_cfg
        from resgac.tasks.evaluation import (
            ReferenceCompensator,
            base_motion_metrics,
            error_metrics,
            holding_pose_mae,
            locomotion_pd,
            roll_pitch,
            trajectory,
        )
        from resgac.tasks.reward_profiles import resolve_reward_profile

        torch.set_num_threads(4)
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        metadata = checkpoint["metadata"]
        sac_cfg = SACConfig(**checkpoint["config"])
        sac_cfg.compile = False
        sac_cfg.mixed_precision = False
        cfg = TrackingEnvCfg()
        cfg.scene.num_envs = args.num_envs
        cfg.sim.device = args.device
        cfg.seed = args.seed
        cfg.method = sac_cfg.method
        cfg.reference_frame = metadata["frame"]
        cfg.stage = metadata["stage"]
        cfg.gac_integration = metadata["gac_integration"]
        cfg.action_bounds = metadata.get("action_bounds", "unit")
        cfg.foot_height_offset = metadata.get("foot_height_offset", 0.0)
        cfg.reward_profile = resolve_reward_profile(metadata=metadata)
        cfg.command_profile = resolve_command_profile(metadata=metadata)
        restore_curriculum_cfg(cfg, metadata)
        cfg.domain_randomization = False
        cfg.observation_noise = False
        cfg.workspace_path = args.workspace
        cfg.episode_length_s = max(60.0, (args.steps or 0) * 0.02 + 1)
        if args.video_dir:
            cfg.viewer.eye = (2.4, -2.4, 1.65)
            cfg.viewer.lookat = (0.0, 0.0, 0.70)
            cfg.video_recorder.window_width = 1280
            cfg.video_recorder.window_height = 720
        cls = TrackingEnv
        if args.suite == "peg":
            from resgac.envs.peg_env import PegEvaluationEnv

            cls = PegEvaluationEnv
        env = cls(cfg, render_mode="rgb_array" if args.video_dir else None)
        agent = FastSAC(sac_cfg, env.device)
        agent.load(args.checkpoint, optimizers=False)
        report.update(
            state="running",
            checkpoint=str(Path(args.checkpoint).resolve()),
            checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
            checkpoint_metadata=metadata,
            arguments=vars(args),
            results={},
        )
        names = ["sweep", "setpoint", "infinity", "pick_place"] if args.suite == "tracking" else [args.suite]
        traces = {}
        for name in names:
            obs, _ = env.reset(seed=args.seed)
            env.commands.enabled = False
            env.commands.velocity.zero_()
            env.commands.height[:] = 0.73
            rest = env.commands.fixed.clone()
            world_rest = env.world.eef_pose_w.clone()
            initial_world_command = (env.relative.reference.pose_w[:, None] @ rest).cpu()
            base_start = env.world.pelvis_pose_w.clone()
            steps = args.steps or (2500 if name == "setpoint" else 1000)
            active = torch.ones(args.num_envs, dtype=torch.bool, device=env.device)
            survival_steps = torch.zeros(args.num_envs, device=env.device)
            errors, masks, world_poses, pelvis_poses, world_goals = [], [], [], [], []
            compensator = ReferenceCompensator(env.step_dt, args.compensation_frequency, args.compensation_damping)
            success = torch.zeros_like(active)
            consecutive = torch.zeros(args.num_envs, device=env.device)
            registration = (
                (2 * torch.rand(args.num_envs, 3, device=env.device) - 1) * args.registration_noise_mm * 0.001
            )
            peg_depth, peg_radial, peg_contact = [], [], []
            if args.video_dir:
                from isaacsim.core.rendering_manager import ViewportManager

                from resgac.tasks.video import EvaluationVideo

                video = EvaluationVideo(
                    Path(args.video_dir) / f"{name}.mp4",
                    1 / (env.step_dt * args.video_stride),
                    f"Unitree G1 | {metadata['method'].upper()}-{metadata['frame']} | {name.replace('_', ' ').title()}",
                    f"{metadata['total_steps']:,} training iterations | deterministic policy | single trial | real-time playback",
                )
                # Warm the renderer without advancing physics or the policy.
                for _ in range(5):
                    env.sim.render()
            if name == "peg":
                wrist_sensor_ids, _ = env.contacts.find_bodies("right_wrist_yaw_link")
            for tick in range(steps):
                t = tick * env.step_dt
                if name in ("sweep", "setpoint", "infinity", "pick_place", "holding"):
                    env.commands.desired.copy_(trajectory(name, t, rest))
                    if name == "holding":
                        env.commands.velocity[:, 0] = 0.3
                else:
                    desired_world = world_rest.clone()
                    if name == "world":
                        desired_world[..., 1, 3] += 0.04 * math.sin(2 * math.pi * 0.1 * t)
                        desired_world[..., 2, 3] += 0.03 * math.sin(2 * math.pi * 0.2 * t)
                        target_xy = base_start[:, :2, 3].clone()
                        target_xy[:, 0] += 0.20 * math.sin(2 * math.pi * 0.1 * t)
                        target_yaw = torch.zeros(args.num_envs, device=env.device) + 0.15 * math.sin(
                            2 * math.pi * 0.1 * t
                        )
                        env.commands.velocity.copy_(
                            locomotion_pd(
                                env.world.pelvis_pose_w, env.robot.data.root_link_vel_w.torch, target_xy, target_yaw
                            )
                        )
                        uncompensated_world = desired_world.clone()
                        desired_world = compensator(desired_world)
                    elif name == "peg":
                        fixture = env.fixture_pose_local.to(env.device).expand(args.num_envs, 4, 4).clone()
                        fixture[:, :3, 3] += env.scene.env_origins
                        depth = -0.04 if t < 3 else -0.04 + 0.07 * min(1.0, (t - 3) / 4)
                        desired_world[:, 1, :3, :3] = fixture[:, :3, :3]
                        desired_world[:, 1, :3, 3] = (
                            fixture[:, :3, 3] + registration + (depth - env.peg_length) * fixture[:, :3, 0]
                        )
                    env.commands.desired.copy_(inverse(env.relative.reference.pose_w[:, None]) @ desired_world)
                # External commands must be reflected in both observation and GAC
                # before the policy is queried, not one control tick later.
                obs = env._get_observations()
                with torch.no_grad():
                    action, mean = agent.act(obs["policy"], deterministic=True)
                    env.set_policy_mean(mean)
                    obs, _, failed, timeout, extras = env.step(action)
                active &= ~(failed | timeout)
                survival_steps += active
                valid = active & (t >= 1)
                if name == "setpoint":
                    valid &= t % 2 >= 1
                evaluated_error = extras["tracking"]["error"]
                if name == "world":
                    evaluated_error = inverse(uncompensated_world) @ extras["tracking"]["eef_world"]
                errors.append(evaluated_error.cpu())
                masks.append(valid.cpu())
                world_poses.append(extras["tracking"]["eef_world"].cpu())
                pelvis_poses.append(extras["tracking"]["pelvis_world"].cpu())
                world_goals.append(extras["tracking"]["desired_world"].cpu())
                if video is not None and tick % args.video_stride == 0:
                    if args.follow_camera:
                        pelvis = env.world.pelvis_pose_w[0, :3, 3].detach().cpu()
                        ViewportManager.set_camera_view(
                            cfg.viewer.cam_prim_path,
                            eye=(pelvis + pelvis.new_tensor([2.4, -2.4, 1.0])).tolist(),
                            target=pelvis.tolist(),
                        )
                    velocity = env.world.pelvis_pose_w[0, :3, :3].T @ env.robot.data.root_link_vel_w.torch[0, :3]
                    one = error_metrics(
                        evaluated_error[:1][None], torch.ones(1, 1, dtype=torch.bool, device=env.device)
                    )
                    video.append(
                        env.render(),
                        t + env.step_dt,
                        env.commands.velocity[0, 0].item(),
                        velocity[0].item(),
                        one["position_mm_mean"],
                        one["orientation_deg_mean"],
                        active[0].item(),
                    )
                    if tick % 250 == 0:
                        print(f"[VIDEO] {name}: {tick}/{steps} control steps", flush=True)
                if name == "peg":
                    wrist = extras["tracking"]["eef_world"][:, 1]
                    tip = wrist[:, :3, 3] + env.peg_length * wrist[:, :3, 0]
                    rt = fixture[:, :3, :3].transpose(-1, -2)
                    local = (rt @ (tip - fixture[:, :3, 3])[..., None]).squeeze(-1)
                    axis = (rt @ wrist[:, :3, 0, None]).squeeze(-1)
                    # Both bore faces must contain the tilted cylinder's cross
                    # section, in addition to reaching insertion depth.
                    face_x = local.new_tensor([-env.hole_half_depth, env.hole_half_depth])
                    along = (face_x[None] - local[:, :1]) / axis[:, :1].clamp_min(0.01)
                    face = local[:, None, 1:] + along[..., None] * axis[:, None, 1:]
                    radial = face.norm(dim=-1).amax(-1)
                    fits = radial + env.peg_radius / axis[:, 0].clamp_min(0.01) < env.hole_radius * math.cos(
                        math.pi / 64
                    )
                    inserted = active & (local[:, 0] >= 0.025) & (axis[:, 0] > 0.9) & fits
                    consecutive = torch.where(inserted, consecutive + 1, 0)
                    success |= consecutive >= 10
                    peg_depth.append(local[:, 0].cpu())
                    peg_radial.append(radial.cpu())
                    contact = env.contacts.data.net_forces_w
                    if hasattr(contact, "torch"):
                        contact = contact.torch
                    peg_contact.append(contact[:, wrist_sensor_ids[0]].norm(dim=-1).cpu())
            e, mask = torch.stack(errors), torch.stack(masks)
            result = error_metrics(e, mask)
            result.update(
                survival_fraction=active.float().mean().item(),
                mean_survival_seconds=survival_steps.mean().item() * env.step_dt,
                horizon_seconds=steps * env.step_dt,
                trials=args.num_envs,
                steady_state_only=name == "setpoint",
            )
            wp, pp, wg = torch.stack(world_poses), torch.stack(pelvis_poses), torch.stack(world_goals)
            result.update(base_motion_metrics(pp, mask, env.step_dt, (0.3, 0.0) if name == "holding" else None))
            if name == "holding":
                # Temporal statistics per trial, then aggregate; env offsets never
                # contribute to the disturbance transmission denominator.
                complete = mask[-1]
                if complete.any():
                    eef_angles, root_angles = roll_pitch(wp[..., :3, :3]), roll_pitch(pp[..., :3, :3])
                    eef = torch.cat((eef_angles, wp[..., 2:3, 3]), -1)[50:, complete]
                    root = torch.cat((root_angles, pp[..., 2:3, 3]), -1)[50:, complete]
                    ratios = eef.std(0, unbiased=False) / root.std(0, unbiased=False)[:, None].clamp_min(1e-8)
                    result.update(
                        world_roll_pitch_z_mae=holding_pose_mae(wp, initial_world_command, mask),
                        roll_pitch_z_transmission=ratios.mean((0, 1)).tolist(),
                    )
                else:
                    result.update(world_roll_pitch_z_mae=None, roll_pitch_z_transmission=None)
                result["holding_mae_units"] = ["deg", "deg", "mm"]
                result["holding_reference"] = "Initial commanded world pose"
                result["commanded_forward_velocity_m_s"] = 0.3
            if name == "peg":
                result.update(
                    successes=success.sum().item(),
                    success_rate=success.float().mean().item(),
                    bore_diameter_m=0.035,
                    peg_diameter_m=0.025,
                    peak_wrist_contact_force_n=torch.stack(peg_contact).max().item(),
                    success_definition="Tip depth >=25mm, cylinder fits both bore faces for 10 consecutive ticks, no fall",
                    geometry="64 convex annular sectors; wrist-attached collision cylinder",
                )
                traces["peg_depth"] = torch.stack(peg_depth)
                traces["peg_radial"] = torch.stack(peg_radial)
            report["results"][name] = result
            if video is not None:
                video.close()
                result["video"] = {
                    "path": str(video.path.resolve()),
                    "frames": video.frames,
                    "fps": 1 / (env.step_dt * args.video_stride),
                    "environment_index": 0,
                }
                video = None
            traces[name] = {"error": e, "mask": mask, "eef_world": wp, "pelvis_world": pp, "desired_world": wg}
            if name == "holding":
                traces[name]["initial_world_command"] = initial_world_command
            print(json.dumps({name: result}), flush=True)
        report["state"] = "completed"
        code = 0
        if args.save_traces:
            path = Path(args.output).with_suffix(".pt")
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(traces, path)
    except Exception:
        import traceback

        report.update(state="failed", error=traceback.format_exc())
        print(report["error"], flush=True)
    finally:
        if video is not None:
            video.close()
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2))
        if env is not None:
            env.close()
        app.close(exit_code=code)


if __name__ == "__main__":
    main()
