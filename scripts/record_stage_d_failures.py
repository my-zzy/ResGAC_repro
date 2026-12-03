#!/usr/bin/env python3
"""Record C35k moving-wrist failures at native termination, with slow replay."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="outputs/stage_d_comparison/initial.pt")
    parser.add_argument("--workspace", default="outputs/full_training/workspace.pt")
    parser.add_argument("--output-dir", default="outputs/stage_d_comparison/failure_videos")
    parser.add_argument("--failures-only", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.enable_cameras = True
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if list(output.glob("*.mp4")):
        parser.error("Use a fresh directory to preserve existing recordings.")
    app = AppLauncher(args).app
    env = video = None
    try:
        import numpy as np
        import torch
        from isaacsim.core.rendering_manager import ViewportManager
        from PIL import Image, ImageDraw
        from record_stage_c_comparison import add_grid

        from resgac.controllers.se3 import pose_error
        from resgac.envs.tracking_env import TrackingEnv
        from resgac.envs.tracking_env_cfg import TrackingEnvCfg
        from resgac.learning.fast_sac import FastSAC, SACConfig
        from resgac.tasks.command_profiles import resolve_command_profile
        from resgac.tasks.curriculum_profiles import restore_curriculum_cfg
        from resgac.tasks.evaluation import error_metrics, trajectory
        from resgac.tasks.reward_profiles import resolve_reward_profile
        from resgac.tasks.video import EvaluationVideo
        from resgac.tasks.wrist_visualization import WristCommandAxes

        class FailureRecordingEnv(TrackingEnv):
            def _get_dones(self):
                failed, timeout = super()._get_dones()
                self.native_failed = failed.detach().clone()
                self.native_timeout = timeout.detach().clone()
                if bool((failed | timeout)[0]):
                    d = self.robot.data
                    q = d.joint_pos.torch[0].detach().cpu()
                    limits = d.joint_pos_limits.torch[0].detach().cpu()
                    violations = []
                    for i in ((q < limits[:, 0]) | (q > limits[:, 1])).nonzero().flatten().tolist():
                        violations.append(
                            {
                                "joint": self.robot.joint_names[i],
                                "position_rad": float(q[i]),
                                "lower_limit_rad": float(limits[i, 0]),
                                "upper_limit_rad": float(limits[i, 1]),
                                "excess_rad": float(max(limits[i, 0] - q[i], q[i] - limits[i, 1])),
                            }
                        )
                    gravity_xy = -self.world.pelvis_pose_w[0, 2, :2].detach().cpu()
                    height = float(d.root_link_pos_w.torch[0, 2] - self.scene.env_origins[0, 2])
                    self.native_failure_details = {
                        "pelvis_height_m": height,
                        "projected_gravity_xy": gravity_xy.tolist(),
                        "low_pelvis": height < 0.35,
                        "excessive_tilt": bool((gravity_xy.abs() > 0.85).any()),
                        "joint_limit_violations": violations,
                        "timeout": bool(timeout[0]),
                    }
                # Preserve the first terminal pose for rendering. The caller stops
                # at that step; there are no post-failure simulation steps or resets.
                # No policy inputs/dynamics are modified before native termination.
                return torch.zeros_like(failed), torch.zeros_like(timeout)

        torch.set_num_threads(4)
        checkpoint_hash = digest(args.checkpoint)
        cp = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        meta = cp["metadata"]
        if meta["stage"] != "C" or meta["stage_iteration"] != 35000:
            raise ValueError("Expected the starting control C35k policy")
        if digest(args.workspace) != meta["workspace_sha256"]:
            raise ValueError("Workspace hash mismatch")
        sac = SACConfig(**cp["config"])
        sac.compile = sac.mixed_precision = False
        cfg = TrackingEnvCfg()
        cfg.scene.num_envs = 1
        cfg.sim.device, cfg.seed = args.device, 104729
        cfg.method, cfg.reference_frame = sac.method, meta["frame"]
        cfg.stage, cfg.gac_integration = meta["stage"], meta["gac_integration"]
        cfg.action_bounds, cfg.foot_height_offset = meta["action_bounds"], meta["foot_height_offset"]
        cfg.command_profile = resolve_command_profile(metadata=meta)
        cfg.reward_profile = resolve_reward_profile(metadata=meta)
        restore_curriculum_cfg(cfg, meta)
        cfg.domain_randomization = cfg.observation_noise = False
        cfg.workspace_path = args.workspace
        cfg.episode_length_s = 65
        cfg.viewer.eye, cfg.viewer.lookat = (2.2, -2.5, 1.55), (0, 0, 0.70)
        cfg.video_recorder.window_width, cfg.video_recorder.window_height = 1280, 720
        env = FailureRecordingEnv(cfg, render_mode="rgb_array")
        agent = FastSAC(sac, env.device)
        agent.load(args.checkpoint, optimizers=False)
        add_grid(env.sim.stage)
        axes = WristCommandAxes(env.sim.stage, 1, 0.10)
        cases = (
            ("standing_sweep", "Standing + moving wrists", (0, 0, 0), "sweep", 6.0),
            ("forward_sweep", "Forward + moving wrists", (0.3, 0, 0), "sweep", 6.0),
            ("left_sweep", "Left sidestep + moving wrists", (0, 0.3, 0), "sweep", 6.0),
            ("forward_holding", "Forward + fixed wrists", (0.3, 0, 0), "holding", 10.0),
        )
        reports = []
        for name, label, command, wrist, duration in cases:
            if args.failures_only and wrist == "holding":
                continue
            env.reset(seed=cfg.seed)
            env.commands.enabled = False
            env.commands.velocity[0] = torch.tensor(command, device=env.device)
            env.commands.height[:] = 0.73
            env.commands.desired.copy_(env.commands.fixed)
            rest = env.commands.fixed.clone()
            env.commands.advance(env.parameters)
            env._get_observations()
            env.native_failure_details = None
            axes.update(env.relative.reference.pose_w[:, None] @ env.commands.desired)
            ViewportManager.set_camera_view(cfg.viewer.cam_prim_path, eye=(2.2, -2.5, 1.55), target=(0, 0, 0.70))
            video = EvaluationVideo(
                output / f"{name}.mp4",
                50,
                f"C35k | {label} | 1x real time",
                f"Command vx/vy/yaw: {command[0]:+.2f}/{command[1]:+.2f}/{command[2]:+.2f} | Wrist targets: X red, Y green, Z blue",
            )
            for _ in range(5):
                env.sim.render()

            def decorate(frame, elapsed, hand, failure=None, video=video):
                picture = Image.fromarray(frame[..., :3])
                draw = ImageDraw.Draw(picture)
                draw.rounded_rectangle((16, 16, 435, 107), 7, fill=(18, 24, 34))
                draw.text((28, 25), f"Simulation time: {elapsed:.3f} s", font=video.font, fill="white")
                draw.text(
                    (28, 54),
                    f"Wrist error: {hand['position_mm_mean']:.1f} mm / {hand['orientation_deg_mean']:.1f} deg",
                    font=video.font,
                    fill="white",
                )
                draw.text((28, 82), "Same C35k checkpoint in every clip", font=video.small, fill=(180, 196, 216))
                if failure:
                    reasons = []
                    if failure["low_pelvis"]:
                        reasons.append(f"Pelvis height {failure['pelvis_height_m']:.3f} m < 0.35 m")
                    if failure["excessive_tilt"]:
                        reasons.append("Excessive pelvis tilt")
                    reasons += [
                        f"Joint limit: {v['joint']}  ({v['position_rad']:+.4f} rad)"
                        for v in failure["joint_limit_violations"]
                    ]
                    if failure["timeout"]:
                        reasons.append("Episode timeout")
                    draw.rounded_rectangle((460, 16, 1260, 157), 7, fill=(112, 24, 33))
                    draw.text((472, 26), f"NATIVE TERMINATION at {elapsed:.3f} s", font=video.font, fill="white")
                    for i, reason in enumerate(reasons[:3]):
                        draw.text((472, 57 + i * 27), reason, font=video.font, fill="white")
                return np.asarray(picture)

            initial_hand = error_metrics(
                pose_error(env.relative.eef_pose_r, env.commands.desired)[None],
                torch.ones(1, 1, dtype=torch.bool, device=env.device),
            )
            first = decorate(env.render(), 0.0, initial_hand)
            for _ in range(75):
                video.append(
                    first,
                    0,
                    command[0],
                    0,
                    initial_hand["position_mm_mean"],
                    initial_hand["orientation_deg_mean"],
                    True,
                    status="Initial pose (paused). Trial starts next; no settling interval was added.",
                )
            frames, trace = (
                [],
                {k: [] for k in ("time", "pelvis_world", "desired_world", "error", "joint_position", "native_failed")},
            )
            failed_at = None
            last_hand = initial_hand
            reset_count = int(env.reset_counts[0])
            for tick in range(round(duration / env.step_dt)):
                t = tick * env.step_dt
                env.commands.desired.copy_(trajectory(wrist, t, rest))
                obs = env._get_observations()
                torch.testing.assert_close(obs["policy"][:, 18:21], env.commands.velocity)
                with torch.no_grad():
                    action, mean = agent.act(obs["policy"], deterministic=True)
                    env.set_policy_mean(mean)
                    _, _, _, _, extras = env.step(action)
                failed = bool((env.native_failed | env.native_timeout)[0])
                elapsed = (tick + 1) * env.step_dt
                if failed:
                    failed_at = elapsed
                pose = extras["tracking"]["pelvis_world"]
                center = pose[0, :3, 3].detach().cpu().tolist()
                ViewportManager.set_camera_view(
                    cfg.viewer.cam_prim_path,
                    eye=(center[0] + 2.2, center[1] - 2.5, 1.55),
                    target=(center[0], center[1], 0.70),
                )
                axes.update(extras["tracking"]["desired_world"])
                hand = error_metrics(
                    extras["tracking"]["error"].detach().cpu()[None], torch.ones(1, 1, dtype=torch.bool)
                )
                failure = env.native_failure_details if failed else None
                frame = decorate(env.render(), elapsed, hand, failure)
                status = f"t={elapsed:.3f} s | {'Native termination; frame preserved before reset' if failed else 'Active'} | 1x real time"
                video.append(
                    frame,
                    elapsed,
                    command[0],
                    0,
                    hand["position_mm_mean"],
                    hand["orientation_deg_mean"],
                    not failed,
                    status=status,
                )
                if wrist == "sweep":
                    frames.append((frame, elapsed, hand, failed))
                for key, value in {
                    "time": torch.tensor(elapsed),
                    "pelvis_world": pose,
                    "desired_world": extras["tracking"]["desired_world"],
                    "error": extras["tracking"]["error"],
                    "joint_position": env.robot.data.joint_pos.torch[:, env.action_joint_ids],
                    "native_failed": torch.tensor([failed]),
                }.items():
                    trace[key].append(value.detach().cpu().clone())
                last_frame, last_hand = frame, hand
                if failed:
                    break
            assert int(env.reset_counts[0]) == reset_count, "A reset leaked into the recording"
            video.title = f"C35k | {label} | {'Native termination' if failed_at is not None else 'Trial complete'}"
            for _ in range(100):
                video.append(
                    last_frame,
                    elapsed,
                    command[0],
                    0,
                    last_hand["position_mm_mean"],
                    last_hand["orientation_deg_mean"],
                    failed_at is None,
                    status="Paused terminal frame; no reset or recovery is shown."
                    if failed_at
                    else f"Completed {duration:g}-second {wrist} comparison. Paused final frame.",
                )
            slow_start = None
            if frames:
                slow_start = video.frames / 50
                video.title = f"C35k | {label} | 0.25x slow-motion replay"
                for frame, elapsed, hand, failed in frames:
                    for _ in range(4):
                        video.append(
                            frame,
                            elapsed,
                            command[0],
                            0,
                            hand["position_mm_mean"],
                            hand["orientation_deg_mean"],
                            not failed,
                            status=f"0.25x replay of the SAME frames | simulation t={elapsed:.3f} s | {'Native termination' if failed else 'Active'}",
                        )
                for _ in range(150):
                    video.append(
                        last_frame,
                        elapsed,
                        command[0],
                        0,
                        last_hand["position_mm_mean"],
                        last_hand["orientation_deg_mean"],
                        failed_at is None,
                        status="Paused terminal frame. Exact triggering measurements are saved in the report.",
                    )
            video.close()
            total_frames = video.frames
            video = None
            tensor_trace = {k: torch.stack(v) for k, v in trace.items()}
            torch.save(tensor_trace, output / f"{name}.pt")
            report = {
                "state": "completed",
                "case": name,
                "command": command,
                "wrist_trajectory": wrist,
                "requested_duration_s": duration,
                "simulated_duration_s": len(trace["time"]) * env.step_dt,
                "survived": failed_at is None,
                "failed_at_s": failed_at,
                "failure_details": env.native_failure_details,
                "automatic_resets": int(env.reset_counts[0]) - reset_count,
                "video": str((output / f"{name}.mp4").resolve()),
                "fps": 50,
                "frames": total_frames,
                "video_duration_s": total_frames / 50,
                "slow_replay_start_s": slow_start,
                "checkpoint_sha256": checkpoint_hash,
                "checkpoint_metadata": meta,
                "axes": axes.audit(),
                "scope": "Fresh single-environment nominal recording, same commands as the failure evaluation. Native termination is detected unchanged; automatic reset is suppressed only to capture that terminal frame. No simulation advances beyond first termination. Replays duplicate recorded frames, not simulation steps. No training or compensating controller.",
                "last_frame_hand_errors": last_hand,
            }
            (output / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
            reports.append(report)
            print(
                json.dumps({k: report[k] for k in ("case", "survived", "failed_at_s", "failure_details", "frames")}),
                flush=True,
            )
        assert digest(args.checkpoint) == checkpoint_hash
        (output / "manifest.json").write_text(
            json.dumps(
                {
                    "checkpoint": str(Path(args.checkpoint).resolve()),
                    "checkpoint_sha256": checkpoint_hash,
                    "script_sha256": digest(__file__),
                    "cases": reports,
                },
                indent=2,
            )
            + "\n"
        )
    finally:
        if video is not None:
            video.close()
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
