#!/usr/bin/env python3
"""Evaluate frozen G16 locomotion with held arms or nominal ResGAC arm control.

This is a separate hybrid evaluation, not a resume of the whole-body SAC policy.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", default="pretrained/g16/unitree_g1_velocity_e2e.onnx")
    p.add_argument("--output", default="outputs/g16/evaluation.json")
    p.add_argument("--num-envs", type=int, default=6)
    p.add_argument("--seconds", type=float, default=20)
    p.add_argument(
        "--command", type=float, nargs=3, help="One command replicated across environments; otherwise command matrix"
    )
    p.add_argument("--arm-control", choices=["hold", "gac"], default="hold")
    p.add_argument("--trajectory", choices=["holding", "sweep", "infinity"], default="holding")
    p.add_argument("--video", help="Optional env-0 MP4; use --num-envs 1")
    p.add_argument("--quality-traces", action="store_true", help="Save common foot/joint/torque audit traces")
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if args.seconds <= 1 or args.num_envs < 1:
        p.error("Use positive env count and duration greater than one second")
    if args.video:
        if args.num_envs != 1:
            p.error("Video requires --num-envs 1")
        args.enable_cameras = True
    app = AppLauncher(args).app
    env = video = None
    report = {
        "state": "initializing",
        "variant": "frozen_g16",
        "paper_results_reproduced": False,
        "arguments": vars(args),
    }
    code = 1
    try:
        import torch

        from resgac.assets.joints import ACTION_JOINTS
        from resgac.controllers.g16 import CONTROLLED, JOINTS_29, G16Walker
        from resgac.controllers.gac import GeometricAdmittanceController
        from resgac.controllers.se3 import pose_error
        from resgac.envs.g16_env import G16Env, G16EnvCfg
        from resgac.tasks.evaluation import base_motion_metrics, error_metrics, trajectory
        from resgac.tasks.video import EvaluationVideo

        torch.set_num_threads(4)
        cfg = G16EnvCfg()
        cfg.scene.num_envs = args.num_envs
        cfg.sim.device = args.device
        cfg.episode_length_s = args.seconds + 10
        # Deployed relaxed arm posture; the source walker was trained with arm disturbances.
        cfg.scene.robot.init_state.joint_pos.update(
            {
                ".*_shoulder_pitch_joint": 0.2,
                "left_shoulder_roll_joint": 0.2,
                "right_shoulder_roll_joint": -0.2,
                ".*_elbow_joint": 0.9,
            }
        )
        if args.video:
            cfg.viewer.eye = (3.0, -3.5, 2.0)
            cfg.viewer.lookat = (0.0, 0.0, 0.7)
        env = G16Env(cfg, render_mode="rgb_array" if args.video else None)
        from resgac.tasks.walking_audit import WalkingAudit

        audit = WalkingAudit(env) if args.quality_traces else None
        walker = G16Walker(args.policy, args.num_envs, env.device, env.step_dt)
        all_ids = [env.robot.joint_names.index(n) for n in JOINTS_29]
        controlled_policy_ids = [ACTION_JOINTS.index(JOINTS_29[i]) for i in CONTROLLED]
        control = GeometricAdmittanceController()
        ids = env.action_joint_ids
        env.reset(seed=104729)
        walker.reset()
        foot_ids, _ = env.robot.find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)
        default = env.robot.data.default_joint_pos.torch[:, ids].clone()
        default_arm = default[:, 15:].reshape(-1, 2, 7)
        command_list = [[0, 0, 0], [0.3, 0, 0], [-0.3, 0, 0], [0, 0.3, 0], [0, -0.3, 0], [0, 0, 0.3]]
        command_list = [args.command or command_list[i % len(command_list)] for i in range(args.num_envs)]
        commands = torch.tensor(command_list, dtype=torch.float32, device=env.device)
        active = torch.ones(args.num_envs, dtype=torch.bool, device=env.device)
        trace = {k: [] for k in ("mask", "pelvis_world", "eef_world", "error", "foot_z", "foot_contact", "commands")}
        survived_steps = torch.zeros(args.num_envs, device=env.device)
        if args.video:
            from isaacsim.core.rendering_manager import ViewportManager

            video = EvaluationVideo(
                args.video,
                25,
                f"Unitree G1 | Frozen G16 | arms: {args.arm_control}",
                "Pretrained walker | 50 Hz control | real-time playback | separate hybrid evaluation",
            )
            for _ in range(5):
                env.render()
        rest = None
        settle_steps = 50
        steps = round(args.seconds / env.step_dt)
        for tick in range(-settle_steps, steps):
            world = env.kinematics.capture()
            relative = world.in_frame("H0")
            d = env.robot.data
            q = d.joint_pos.torch[:, all_ids]
            qd = d.joint_vel.torch[:, all_ids]
            quat = d.root_link_quat_w.torch[:, [3, 0, 1, 2]]
            omega = (world.pelvis_pose_w[:, :3, :3].transpose(-1, -2) @ d.root_link_ang_vel_w.torch[..., None]).squeeze(
                -1
            )
            cmd = commands if tick >= 0 else torch.zeros_like(commands)
            with torch.no_grad():
                lower = walker.step(quat, omega, cmd, q, qd)
                target = default.clone()
                target[:, controlled_policy_ids] = lower
                if tick == 0:
                    rest = relative.eef_pose_r.clone()
                desired = rest if tick < 0 else trajectory(args.trajectory, tick * env.step_dt, rest)
                if tick >= 0 and args.arm_control == "gac":
                    target[:, 15:] = control(
                        relative.eef_pose_r,
                        desired,
                        relative.actor_body_twist,
                        relative.arm_jacobian,
                        d.joint_pos.torch[:, ids[15:]].reshape(-1, 2, 7),
                        default_arm,
                    ).flatten(1)
                _, _, failed, timeout, _ = env.step(target)
            active &= ~(failed | timeout)
            if failed.any() or timeout.any():
                walker.reset((failed | timeout).nonzero().flatten())
            if tick < 0:
                continue
            if audit is not None:
                audit.append()
            survived_steps += active
            world = env.kinematics.capture()
            relative = world.in_frame("H0")
            error = pose_error(relative.eef_pose_r, desired)
            contact = env.contacts.data.net_forces_w
            if hasattr(contact, "torch"):
                contact = contact.torch
            values = {
                "mask": active & (tick >= 50),
                "pelvis_world": world.pelvis_pose_w,
                "eef_world": world.eef_pose_w,
                "error": error,
                "foot_z": d.body_link_pos_w.torch[:, foot_ids, 2] - env.scene.env_origins[:, None, 2],
                "foot_contact": contact[:, env.foot_sensor_ids, 2] > 5,
                "commands": cmd,
            }
            for key, value in values.items():
                trace[key].append(value.clone().cpu())
            if video is not None and tick % 2 == 0:
                # Follow pelvis translation while retaining a fixed viewing direction.
                center = world.pelvis_pose_w[0, :3, 3].cpu().tolist()
                ViewportManager.set_camera_view(
                    cfg.viewer.cam_prim_path,
                    eye=(center[0] + 3, center[1] - 3.5, 2.0),
                    target=(center[0], center[1], 0.7),
                )
                speed = (world.pelvis_pose_w[0, :3, :3].T @ d.root_link_lin_vel_w.torch[0]).tolist()[0]
                metrics = error_metrics(error[:1][None], torch.ones(1, 1, dtype=torch.bool, device=env.device))
                video.append(
                    env.render(),
                    (tick + 1) * env.step_dt,
                    cmd[0, 0].item(),
                    speed,
                    metrics["position_mm_mean"],
                    metrics["orientation_deg_mean"],
                    active[0].item(),
                )
            if tick % 250 == 0:
                print(f"[G16] {tick}/{steps} steps, {active.sum().item()}/{args.num_envs} active", flush=True)
        trace = {key: torch.stack(value) for key, value in trace.items()}
        rows = []
        for i, command in enumerate(command_list):
            mask = trace["mask"][:, i : i + 1]
            row = {
                "command": command,
                "survived": active[i].item(),
                "survival_seconds": survived_steps[i].item() * env.step_dt,
            }
            row.update(base_motion_metrics(trace["pelvis_world"][:, i : i + 1], mask, env.step_dt, command[:2]))
            row.update(error_metrics(trace["error"][:, i : i + 1], mask))
            valid = mask[:, 0]
            if valid.any():
                feet = trace["foot_z"][valid, i]
                row["foot_height_peak_to_peak_m"] = (feet.amax(0) - feet.amin(0)).tolist()
                row["foot_contact_fraction"] = trace["foot_contact"][valid, i].float().mean(0).tolist()
                a, b = valid.nonzero().flatten()[[0, -1]]
                pp = trace["pelvis_world"][:, i]
                row["net_displacement_world_m"] = (pp[b, :3, 3] - pp[a, :3, 3]).tolist()
                yaw = torch.atan2(pp[:, 1, 0], pp[:, 0, 0])
                delta = yaw[1:] - yaw[:-1]
                row["mean_yaw_rate_rad_s"] = (
                    (torch.atan2(delta.sin(), delta.cos()) / env.step_dt)[valid[1:] & valid[:-1]].mean().item()
                )
            rows.append(row)
        report.update(
            state="completed",
            policy_sha256=walker.sha256,
            trials=rows,
            arm_control=args.arm_control,
            residual_policy="none",
            settle_seconds=1,
            metric_warmup_seconds=1,
            physics_dt=cfg.sim.dt,
            control_dt=env.step_dt,
        )
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        torch.save(trace, Path(args.output).with_suffix(".pt"))
        if audit is not None:
            audit.save(Path(args.output).with_suffix(".quality.pt"))
        print(json.dumps(report), flush=True)
        code = 0
    except Exception:
        import traceback

        report.update(state="failed", error=traceback.format_exc())
        print(report["error"], flush=True)
    finally:
        if video is not None:
            video.close()
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
        if env is not None:
            env.close()
        app.close(exit_code=code)


if __name__ == "__main__":
    main()
