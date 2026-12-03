#!/usr/bin/env python3
"""Paired zero-residual/GAC versus learned-arm evaluations with frozen G16."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--policy", default="pretrained/g16/unitree_g1_velocity_e2e.onnx")
    p.add_argument("--output", default="outputs/g16/residual_evaluation.json")
    p.add_argument("--num-envs", type=int, default=6)
    p.add_argument("--seconds", type=float, default=20)
    p.add_argument("--seed", type=int, default=104729)
    p.add_argument(
        "--trajectory",
        choices=[
            "all",
            "extended",
            "holding",
            "sweep",
            "infinity",
            "setpoint",
            "pick_place",
            "long_reach",
            "camera_sweep",
            "world",
            "peg",
        ],
        default="all",
    )
    p.add_argument("--mode", choices=["both", "nominal", "residual"], default="both")
    p.add_argument("--command", type=float, nargs=3)
    p.add_argument(
        "--command-sequence", choices=["directions"], help="120-second start/stop, four-direction and yaw demo"
    )
    p.add_argument("--video-dir")
    p.add_argument(
        "--wrist-camera", action="store_true", help="Also record actual right-wrist and synchronized split views"
    )
    p.add_argument("--draw-command-axes", action="store_true", help="Draw RGB frames at both commanded wrists")
    p.add_argument("--axis-length", type=float, default=0.12, help="Command frame arrow length in metres")
    p.add_argument("--camera-distance", type=float, help="Horizontal following-camera distance in metres")
    p.add_argument(
        "--camera-follow-heading", action="store_true", help="Keep the viewing angle relative to robot heading"
    )
    p.add_argument(
        "--profile",
        choices=["nominal", "initial", "mass", "friction", "gains", "push", "mild", "stress"],
        default="nominal",
    )
    p.add_argument("--command-scale", type=float, default=1.0)
    p.add_argument("--speed-scale", type=float, default=1.0)
    p.add_argument("--amplitude-scale", type=float, default=1.0)
    p.add_argument("--registration-noise-mm", type=float, default=2.0)
    p.add_argument("--peg-setup", default="outputs/g16/completion/peg_setup.json")
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if args.num_envs < 1 or args.seconds <= 1:
        p.error("Use positive environment count and more than one second")
    if min(args.command_scale, args.speed_scale, args.amplitude_scale) <= 0:
        p.error("Command, speed and amplitude scales must be positive")
    if args.axis_length <= 0 or (args.camera_distance is not None and args.camera_distance <= 0):
        p.error("Axis length and camera distance must be positive")
    if args.command_sequence and (args.trajectory != "camera_sweep" or args.num_envs != 1):
        p.error("The directions sequence requires --trajectory camera_sweep --num-envs 1")
    if args.wrist_camera and not args.video_dir:
        p.error("--wrist-camera requires --video-dir")
    if args.video_dir:
        if args.num_envs != 1 or args.command is None:
            p.error("Video requires --num-envs 1 and an explicit --command")
        args.enable_cameras = True
    app = AppLauncher(args).app
    env = video = wrist_camera = wrist_video = combined_video = None
    report = {
        "state": "initializing",
        "variant": "g16_residual_v1",
        "paper_results_reproduced": False,
        "arguments": vars(args),
        "results": {},
    }
    code = 1
    try:
        import torch

        from resgac.controllers.se3 import inverse, so3_exp, so3_log
        from resgac.envs.g16_residual_env import G16ResidualEnv, G16ResidualEnvCfg
        from resgac.learning.fast_sac import FastSAC, SACConfig
        from resgac.tasks.evaluation import base_motion_metrics, error_metrics, locomotion_pd, trajectory
        from resgac.tasks.g16_residual import compare_results
        from resgac.tasks.g16_robustness import compatible_control
        from resgac.tasks.peg import G16_FIXTURE_DISTANCE_M, G16_PEG_LENGTH_M, peg_state

        torch.set_num_threads(4)
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        metadata = checkpoint["metadata"]
        if metadata.get("method") != "g16_residual":
            raise ValueError("Expected a G16 arm-residual checkpoint")
        cfg = G16ResidualEnvCfg()
        cfg.scene.num_envs = args.num_envs
        cfg.sim.device = args.device
        cfg.seed = args.seed
        cfg.robustness_profile = args.profile
        cfg.walker_path = args.policy
        cfg.residual_scale = metadata["contract"]["residual_scale_rad"]
        cfg.gac_integration = metadata["contract"]["gac_integration"]
        cfg.episode_length_s = max(60.0, args.seconds + 10)
        cfg.viewer.eye = (3, -3.5, 2)
        cfg.viewer.lookat = (0, 0, 0.7)
        cls = G16ResidualEnv
        if args.trajectory == "peg":
            from resgac.envs.g16_peg_env import G16PegEnv

            cls = G16PegEnv
            cfg.peg_fixture_rest_pose = metadata["rest_pose"][1]
            from resgac.assets.joints import ACTION_JOINTS

            setup = json.loads(Path(args.peg_setup).read_text())
            if (
                setup.get("state") != "completed"
                or not setup.get("verified_outside_bore")
                or setup["arm_joint_names"] != list(ACTION_JOINTS[15:])
                or setup["checkpoint_sha256"] != hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
                or setup.get("peg_length_m") != G16_PEG_LENGTH_M
                or setup.get("fixture_distance_m") != G16_FIXTURE_DISTANCE_M
            ):
                raise ValueError("Peg setup does not match this checkpoint or lacks a verified free start")
            cfg.peg_initial_arm_q = setup["arm_q"]
            report["peg_setup"] = setup
        env = cls(cfg, render_mode="rgb_array" if args.video_dir else None)
        if args.wrist_camera:
            from resgac.tasks.wrist_camera import WristCamera, add_visual_landmarks

            report["visual_landmarks"] = add_visual_landmarks(env.sim.stage)
            wrist_camera = WristCamera(env.sim.stage)
        if args.command_sequence:
            from resgac.tasks.directional_demo import directional_command, sequence_description

            report["command_sequence"] = sequence_description(args.command_scale)
        command_axes = None
        if args.draw_command_axes:
            from resgac.tasks.wrist_visualization import WristCommandAxes

            command_axes = WristCommandAxes(env.sim.stage, args.num_envs, args.axis_length)
        if not compatible_control(metadata["contract"], env.contract()):
            raise ValueError("Checkpoint and evaluation controller contracts differ")
        report["evaluation_contract"] = env.contract()
        report["variant"] = metadata["contract"]["variant"]
        sac_cfg = SACConfig(**checkpoint["config"])
        sac_cfg.compile = sac_cfg.mixed_precision = False
        agent = FastSAC(sac_cfg, env.device)
        agent.load(args.checkpoint, optimizers=False)
        env.commands.fixed.copy_(torch.tensor(metadata["rest_pose"], device=env.device)[None])
        choices = [[0, 0, 0], [0.3, 0, 0], [-0.3, 0, 0], [0, 0.3, 0], [0, -0.3, 0], [0, 0, 0.3]]
        command_list = [args.command or choices[i % 6] for i in range(args.num_envs)]
        command = torch.tensor(command_list, dtype=torch.float32, device=env.device) * args.command_scale
        command_list = command.cpu().tolist()
        zeros = torch.zeros(args.num_envs, 14, device=env.device)
        names = ["holding", "sweep", "infinity"] if args.trajectory == "all" else [args.trajectory]
        if args.trajectory == "extended":
            names = ["setpoint", "pick_place", "world"]
        modes = ["nominal", "residual"] if args.mode == "both" else [args.mode]
        traces = {}
        steps = round(args.seconds / env.step_dt)
        for name in names:
            trial_seconds = max(50.0, args.seconds) if name == "setpoint" else args.seconds
            steps = round(trial_seconds / env.step_dt)
            report["results"][name] = {}
            for mode in modes:
                env.reset(seed=args.seed)
                report.setdefault("domain_realization", {})[name + "_" + mode] = env.domain_snapshot()
                assert all(not x.any() for x in env.walker.state.values())
                # Repeated observation queries must never advance the recurrent walker.
                before = {k: v.clone() for k, v in env.walker.state.items()}
                env._get_observations()
                env._get_observations()
                assert all(torch.equal(before[k], v) for k, v in env.walker.state.items())
                env.commands.enabled = False
                active = torch.ones(args.num_envs, dtype=torch.bool, device=env.device)
                survival = torch.zeros(args.num_envs, device=env.device)
                success = torch.zeros_like(active)
                prepared = torch.ones_like(active)
                consecutive = torch.zeros(args.num_envs, device=env.device)
                longest_insertion = torch.zeros_like(consecutive)
                registration = (
                    (2 * torch.rand(args.num_envs, 3, device=env.device) - 1) * args.registration_noise_mm * 0.001
                )
                if name == "peg":
                    wrist_sensor_ids, _ = env.contacts.find_bodies("right_wrist_yaw_link")
                peak_wrist_force = torch.zeros(args.num_envs, device=env.device)
                push_counts = torch.zeros(args.num_envs, dtype=torch.long, device=env.device)
                trace = {
                    k: []
                    for k in (
                        "error",
                        "mask",
                        "pelvis_world",
                        "foot_z",
                        "foot_contact",
                        "arm_residual",
                        "commands",
                        "eef_world",
                        "desired_world",
                        "base_velocity_body",
                        "base_angular_velocity_body",
                    )
                }
                if wrist_camera is not None:
                    trace["wrist_camera_world"] = []
                if name == "peg":
                    trace.update({k: [] for k in ("peg_tip_depth", "peg_radial", "peg_eligible_inserted")})
                if args.video_dir:
                    from isaacsim.core.rendering_manager import ViewportManager

                    from resgac.tasks.video import EvaluationVideo

                    subtitle = f"Arm training: {metadata['iteration']:,} iterations | deterministic evaluation | real-time playback"
                    if args.draw_command_axes:
                        subtitle = (
                            f"{trial_seconds:g}s | Commanded wrists: X red, Y green, Z blue | "
                            f"{metadata['iteration']:,}-iteration arm policy | real-time"
                        )
                        if name == "camera_sweep":
                            subtitle = (
                                f"{trial_seconds:g}s | Right wrist: level X + smooth lift/pan | "
                                "X red / Y green / Z blue | real-time"
                            )
                    video = EvaluationVideo(
                        Path(args.video_dir) / f"{name}_{mode}.mp4",
                        25,
                        f"Unitree G1 | Frozen G16 + GAC | {mode} arms | {name}",
                        subtitle,
                    )
                    if wrist_camera is not None:
                        wrist_video = EvaluationVideo(
                            Path(args.video_dir) / f"{name}_{mode}_wrist.mp4",
                            25,
                            "Right wrist camera | actual pose | +X forward / +Z up | no stabilization",
                            subtitle,
                        )
                        combined_video = EvaluationVideo(
                            Path(args.video_dir) / f"{name}_{mode}_combined.mp4",
                            25,
                            "Unitree G1 | External view + synchronized right-wrist camera",
                            subtitle,
                        )
                        wrist_camera.update(env.world.eef_pose_w[0, 1])
                    for _ in range(5):
                        env.render()
                preparation_steps = 200 if name == "peg" else 50
                for tick in range(-preparation_steps, steps):
                    env.calibrating = tick < (-150 if name == "peg" else 0)
                    env.commands.velocity.copy_(torch.zeros_like(command) if tick < 0 else command)
                    phase = "Constant command"
                    if args.command_sequence and tick >= 0:
                        scheduled, phase = directional_command(tick * env.step_dt)
                        env.commands.velocity.copy_(command.new_tensor(scheduled)[None] * args.command_scale)
                    if name == "peg" and tick == -150:
                        prep_start = env.world.eef_pose_w.clone()
                        fixture = env.fixture_pose_local.to(env.device).expand(args.num_envs, 4, 4).clone()
                        fixture[:, :3, 3] += env.scene.env_origins
                        prep_goal = fixture[:, :3, 3] - (0.05 + env.peg_length) * fixture[:, :3, 0]
                        prep_rotation = so3_log(prep_start[:, 1, :3, :3].transpose(-1, -2) @ fixture[:, :3, :3])
                    if name == "peg" and -150 <= tick < 0:
                        u = min(1.0, (tick + 150) / 100)
                        blend = u**3 * (10 - 15 * u + 6 * u * u)
                        desired_world = prep_start.clone()
                        desired_world[:, 1, :3, 3] += blend * (prep_goal - prep_start[:, 1, :3, 3])
                        desired_world[:, 1, :3, :3] = prep_start[:, 1, :3, :3] @ so3_exp(blend * prep_rotation)
                        env.commands.desired.copy_(inverse(env.relative.reference.pose_w[:, None]) @ desired_world)
                    if tick == 0:
                        rest = env.relative.eef_pose_r.clone()
                        world_rest = env.world.eef_pose_w.clone()
                        base_start = env.world.pelvis_pose_w.clone()
                        if name == "peg":
                            wrist = world_rest[:, 1]
                            tip = wrist[:, :3, 3] + env.peg_length * wrist[:, :3, 0]
                            depth = ((tip - fixture[:, :3, 3]) * fixture[:, :3, 0]).sum(-1)
                            prepared = peg_state(wrist, fixture, length=env.peg_length)["withdrawn"]
                            preparation_depth = depth.clone()
                    if tick >= 0:
                        t = tick * env.step_dt * args.speed_scale
                        if name in ("world", "peg"):
                            desired_world = world_rest.clone()
                            if name == "world":
                                import math

                                desired_world[..., 1, 3] += (
                                    0.04 * args.amplitude_scale * math.sin(2 * math.pi * 0.1 * t)
                                )
                                desired_world[..., 2, 3] += (
                                    0.03 * args.amplitude_scale * math.sin(2 * math.pi * 0.2 * t)
                                )
                                target_xy = base_start[:, :2, 3].clone()
                                target_xy[:, 0] += 0.20 * math.sin(2 * math.pi * 0.1 * t)
                                initial_yaw = torch.atan2(base_start[:, 1, 0], base_start[:, 0, 0])
                                target_yaw = initial_yaw + 0.15 * math.sin(2 * math.pi * 0.1 * t)
                                env.commands.velocity.copy_(
                                    locomotion_pd(
                                        env.world.pelvis_pose_w,
                                        env.robot.data.root_link_vel_w.torch,
                                        target_xy,
                                        target_yaw,
                                        limit=0.3,
                                    )
                                )
                            else:
                                env.commands.velocity.zero_()
                                fixture = env.fixture_pose_local.to(env.device).expand(args.num_envs, 4, 4).clone()
                                fixture[:, :3, 3] += env.scene.env_origins
                                depth = -0.04 if t < 3 else -0.04 + 0.07 * min(1.0, (t - 3) / 4)
                                desired_world[:, 1, :3, :3] = fixture[:, :3, :3]
                                desired_world[:, 1, :3, 3] = (
                                    fixture[:, :3, 3] + registration + (depth - env.peg_length) * fixture[:, :3, 0]
                                )
                            env.commands.desired.copy_(inverse(env.relative.reference.pose_w[:, None]) @ desired_world)
                        else:
                            desired = trajectory(name, t, rest)
                            desired[..., :3, 3] = rest[..., :3, 3] + args.amplitude_scale * (
                                desired[..., :3, 3] - rest[..., :3, 3]
                            )
                            rv = so3_log(rest[..., :3, :3].transpose(-1, -2) @ desired[..., :3, :3])
                            desired[..., :3, :3] = rest[..., :3, :3] @ so3_exp(args.amplitude_scale * rv)
                            env.commands.desired.copy_(desired)
                    obs = env._get_observations()
                    with torch.no_grad():
                        action, mean = (
                            agent.act(obs["policy"], deterministic=True)
                            if mode == "residual" and tick >= 0
                            else (zeros, zeros)
                        )
                        env.set_policy_mean(mean)
                        _, _, failed, timeout, extras = env.step(action)
                    active &= ~(failed | timeout)
                    if tick < 0:
                        if not active.all():
                            raise RuntimeError("Standing calibration failed")
                        continue
                    survival += active
                    push_counts = torch.maximum(push_counts, env.push_count)
                    contact = env.contacts.data.net_forces_w
                    if hasattr(contact, "torch"):
                        contact = contact.torch
                    if name == "peg":
                        wrist = extras["tracking"]["eef_world"][:, 1]
                        geometry = peg_state(wrist, fixture, length=env.peg_length)
                        inserted = active & prepared & geometry["inserted"]
                        consecutive = torch.where(inserted, consecutive + 1, 0)
                        longest_insertion = torch.maximum(longest_insertion, consecutive)
                        success |= consecutive >= 10
                        peak_wrist_force = torch.maximum(peak_wrist_force, contact[:, wrist_sensor_ids[0]].norm(dim=-1))
                    values = {
                        "error": inverse(desired_world) @ extras["tracking"]["eef_world"]
                        if name in ("world", "peg")
                        else extras["tracking"]["error"],
                        "mask": active & (tick >= 50),
                        "pelvis_world": extras["tracking"]["pelvis_world"],
                        "foot_z": env.robot.data.body_link_pos_w.torch[:, env.foot_ids, 2]
                        - env.scene.env_origins[:, None, 2],
                        "foot_contact": contact[:, env.foot_sensor_ids, 2] > 5,
                        "arm_residual": action * cfg.residual_scale,
                        "commands": env.commands.velocity.clone(),
                        "eef_world": extras["tracking"]["eef_world"],
                        "desired_world": desired_world
                        if name in ("world", "peg")
                        else extras["tracking"]["desired_world"],
                        "base_velocity_body": (
                            extras["tracking"]["pelvis_world"][:, :3, :3].transpose(-1, -2)
                            @ env.robot.data.root_link_lin_vel_w.torch[..., None]
                        ).squeeze(-1),
                        "base_angular_velocity_body": (
                            extras["tracking"]["pelvis_world"][:, :3, :3].transpose(-1, -2)
                            @ env.robot.data.root_link_ang_vel_w.torch[..., None]
                        ).squeeze(-1),
                    }
                    if wrist_camera is not None:
                        values["wrist_camera_world"] = wrist_camera.update(values["eef_world"][0, 1])
                    if name == "peg":
                        values.update(
                            peg_tip_depth=geometry["tip_depth"],
                            peg_radial=geometry["radial"],
                            peg_eligible_inserted=inserted,
                        )
                    if name == "setpoint":
                        values["mask"] &= (tick * env.step_dt * args.speed_scale) % 2 >= 1
                    if command_axes is not None:
                        command_axes.update(values["desired_world"])
                    for key, value in values.items():
                        trace[key].append(value.clone().cpu())
                    if video is not None and tick % 2 == 0:
                        center = values["pelvis_world"][0, :3, 3].cpu().tolist()
                        ViewportManager.set_camera_view(
                            cfg.viewer.cam_prim_path,
                            eye=(center[0] + 3, center[1] - 3.5, 2),
                            target=(center[0], center[1], 0.7),
                        )
                        if args.camera_distance is not None:
                            scale = args.camera_distance / (3**2 + 3.5**2) ** 0.5
                            offset_x, offset_y = 3 * scale, -3.5 * scale
                            if args.camera_follow_heading:
                                import math

                                pose = values["pelvis_world"][0]
                                heading = torch.atan2(pose[1, 0], pose[0, 0]).item()
                                c, s = math.cos(heading), math.sin(heading)
                                offset_x, offset_y = c * offset_x - s * offset_y, s * offset_x + c * offset_y
                            ViewportManager.set_camera_view(
                                cfg.viewer.cam_prim_path,
                                eye=(center[0] + offset_x, center[1] + offset_y, center[2] + 0.65),
                                target=(center[0], center[1], center[2] + 0.05),
                            )
                        if name == "peg":
                            c = fixture[0, :3, 3].cpu().tolist()
                            axes = fixture[0, :3, :3]
                            eye = (
                                (fixture[0, :3, 3] + 0.45 * axes[:, 0] - 0.60 * axes[:, 1] + 0.35 * axes[:, 2])
                                .cpu()
                                .tolist()
                            )
                            ViewportManager.set_camera_view(cfg.viewer.cam_prim_path, eye=tuple(eye), target=tuple(c))
                        speed = (values["pelvis_world"][0, :3, :3].T @ env.robot.data.root_link_lin_vel_w.torch[0])[
                            0
                        ].item()
                        m = error_metrics(
                            values["error"][:1][None], torch.ones(1, 1, dtype=torch.bool, device=env.device)
                        )
                        frame = env.render()
                        status = None
                        if args.command_sequence:
                            vx, vy, wz = values["commands"][0].tolist()
                            video.subtitle = (
                                f"{phase} | cmd vx {vx:+.2f}, vy {vy:+.2f} m/s, yaw {wz:+.2f} rad/s | wrists: RGB = XYZ"
                            )
                            velocity = values["base_velocity_body"][0].tolist()
                            yaw_rate = values["base_angular_velocity_body"][0, 2].item()
                            state = "Active" if active[0].item() else "Fallen / reset"
                            status = (
                                f"t={(tick + 1) * env.step_dt:06.2f}s | measured vx {velocity[0]:+.2f}, vy {velocity[1]:+.2f} m/s, "
                                f"yaw {yaw_rate:+.2f} rad/s | hand error {m['position_mm_mean']:.1f} mm / "
                                f"{m['orientation_deg_mean']:.1f} deg | {state}"
                            )
                        video_args = (
                            (tick + 1) * env.step_dt,
                            values["commands"][0, 0].item(),
                            speed,
                            m["position_mm_mean"],
                            m["orientation_deg_mean"],
                            active[0].item(),
                        )
                        video.append(frame, *video_args, status=status)
                        if wrist_camera is not None:
                            from resgac.tasks.video import side_by_side

                            wrist_frame = wrist_camera.capture()
                            wrist_video.subtitle = combined_video.subtitle = video.subtitle
                            wrist_video.append(wrist_frame, *video_args, status=status)
                            combined_video.append(side_by_side(frame, wrist_frame), *video_args, status=status)
                        if tick % 500 == 0:
                            print(
                                json.dumps(
                                    {
                                        "recording": name,
                                        "seconds": round((tick + 1) * env.step_dt, 2),
                                        "active": bool(active[0]),
                                    }
                                ),
                                flush=True,
                            )
                trace = {k: torch.stack(v) for k, v in trace.items()}
                rows = []
                for i, cmd in enumerate(command_list):
                    mask = trace["mask"][:, i : i + 1]
                    row = {
                        "command": None
                        if name == "world" or args.command_sequence
                        else [0.0, 0.0, 0.0]
                        if name == "peg"
                        else cmd,
                        "survived": active[i].item(),
                        "survival_seconds": survival[i].item() * env.step_dt,
                    }
                    row.update(error_metrics(trace["error"][:, i : i + 1], mask))
                    row.update(
                        base_motion_metrics(
                            trace["pelvis_world"][:, i : i + 1],
                            mask,
                            env.step_dt,
                            None if name in ("world", "peg") or args.command_sequence else cmd[:2],
                        )
                    )
                    valid = mask[:, 0]
                    if valid.any():
                        feet = trace["foot_z"][valid, i]
                        row["foot_height_peak_to_peak_m"] = (feet.amax(0) - feet.amin(0)).tolist()
                        row["foot_contact_fraction"] = trace["foot_contact"][valid, i].float().mean(0).tolist()
                        row["arm_residual_rms_rad"] = trace["arm_residual"][valid, i].square().mean().sqrt().item()
                        pp = trace["pelvis_world"][:, i]
                        yaw = torch.atan2(pp[:, 1, 0], pp[:, 0, 0])
                        delta = yaw[1:] - yaw[:-1]
                        row["mean_yaw_rate_rad_s"] = (
                            ((torch.atan2(delta.sin(), delta.cos()) / env.step_dt)[valid[1:] & valid[:-1]])
                            .mean()
                            .item()
                        )
                    rows.append(row)
                    row["push_count"] = push_counts[i].item()
                result = error_metrics(trace["error"], trace["mask"])
                result.update(
                    trials=rows, survival_fraction=active.float().mean().item(), horizon_seconds=trial_seconds
                )
                if name == "peg":
                    result.update(
                        successes=success.sum().item(),
                        success_rate=success.float().mean().item(),
                        peak_wrist_contact_force_n=peak_wrist_force.max().item(),
                        success_definition="25mm tip depth and cylinder fits both bore faces for ten ticks, while upright",
                        peg_diameter_m=0.025,
                        bore_diameter_m=0.035,
                        preparation_seconds=4.0,
                        preparation_target_tip_depth_m=-0.05,
                        preparation_success_fraction=prepared.float().mean().item(),
                        preparation_tip_depth_m=preparation_depth.cpu().tolist(),
                        fixture_distance_from_relaxed_wrist_m=env.fixture_distance,
                        peg_length_m=env.peg_length,
                        final_tip_depth_m=trace["peg_tip_depth"][-1].tolist(),
                        final_axis_radial_at_bore_faces_m=trace["peg_radial"][-1].tolist(),
                        longest_insertion_ticks=longest_insertion.cpu().tolist(),
                        registration_offset_world_m=registration.cpu().tolist(),
                    )
                if name in ("peg", "world"):
                    result["command_description"] = (
                        "standing insertion" if name == "peg" else "world-frame base PD, each axis clipped to +/-0.3"
                    )
                if video is not None:
                    video.close()
                    result["video"] = {"path": str(video.path.resolve()), "frames": video.frames, "fps": 25}
                    video = None
                if wrist_camera is not None:
                    result["wrist_camera"] = wrist_camera.audit()
                    for key, recording in (("wrist_video", wrist_video), ("combined_video", combined_video)):
                        recording.close()
                        result[key] = {"path": str(recording.path.resolve()), "frames": recording.frames, "fps": 25}
                    wrist_video = combined_video = None
                if args.command_sequence:
                    result["command_description"] = "time-varying four-direction, start/stop and yaw sequence"
                if command_axes is not None:
                    result["command_axes"] = command_axes.audit()
                report["results"][name][mode] = result
                traces[f"{name}_{mode}"] = trace
                print(
                    json.dumps(
                        {
                            "trajectory": name,
                            "mode": mode,
                            "survival_fraction": result["survival_fraction"],
                            "position_mm_mean": result["position_mm_mean"],
                            "orientation_deg_mean": result["orientation_deg_mean"],
                        }
                    ),
                    flush=True,
                )
        if args.mode == "both":
            report["acceptance"] = {
                name: compare_results(result["nominal"], result["residual"])
                for name, result in report["results"].items()
                if name not in ("world", "peg")
            }
            for name in ("world", "peg"):
                if name not in report["results"]:
                    continue
                a, b = (report["results"][name][m] for m in ("nominal", "residual"))
                checks = {"all_trials_survive": a["survival_fraction"] == b["survival_fraction"] == 1.0}
                if name == "world":
                    checks["hand_position_improves_at_least_5_percent"] = (
                        a["position_mm_mean"] is not None
                        and b["position_mm_mean"] is not None
                        and b["position_mm_mean"] <= 0.95 * a["position_mm_mean"]
                    )
                else:
                    checks["nonzero_success_at_least_nominal"] = (
                        b["success_rate"] > 0 and b["success_rate"] >= a["success_rate"]
                    )
                    checks["all_trials_start_outside_bore"] = (
                        a["preparation_success_fraction"] == b["preparation_success_fraction"] == 1.0
                    )
                report["acceptance"][name] = {"passed": all(checks.values()), "checks": checks}
            report["pilot_acceptance_passed"] = all(x["passed"] for x in report["acceptance"].values())
        report.update(
            state="completed",
            checkpoint=str(Path(args.checkpoint).resolve()),
            checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
            checkpoint_metadata=metadata,
            settle_seconds=1,
            metric_warmup_seconds=1,
        )
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        torch.save(traces, Path(args.output).with_suffix(".pt"))
        code = 0
    except Exception:
        import traceback

        report.update(state="failed", error=traceback.format_exc())
        print(report["error"], flush=True)
    finally:
        if video is not None:
            video.close()
        for recording in (wrist_video, combined_video):
            if recording is not None:
                recording.close()
        if wrist_camera is not None:
            wrist_camera.close()
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
        if env is not None:
            env.close()
        app.close(exit_code=code)


if __name__ == "__main__":
    main()
