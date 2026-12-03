#!/usr/bin/env python3
"""Record a whole-body checkpoint with changing commands and a sustained sidestep."""

import argparse
import hashlib
import json
import math
import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from record_stage_c_comparison import SEGMENTS, add_grid, command_at


def decorate(frame, path, heading, expected, hand, font):
    import numpy as np
    from PIL import Image, ImageDraw

    picture = Image.fromarray(frame[..., :3])
    draw = ImageDraw.Draw(picture)
    x0, y0 = picture.width - 270, 20
    draw.rounded_rectangle((x0, y0, x0 + 250, y0 + 295), 8, fill=(18, 24, 34))
    extent = max(3.0, max(abs(c) for p in path for c in p) * 1.2)
    scale = 95 / extent
    cx, cy = x0 + 125, y0 + 140
    draw.text((x0 + 10, y0 + 8), f"World path: +/-{extent:.1f} m", font=font, fill="white")
    draw.line((cx - 100, cy, cx + 100, cy), fill=(65, 80, 95))
    draw.line((cx, cy - 100, cx, cy + 100), fill=(65, 80, 95))
    draw.text((cx + 5, cy - 100), "+X", font=font, fill=(255, 150, 150))
    draw.text((cx + 70, cy + 5), "+Y", font=font, fill=(150, 255, 170))
    points = [(cx + scale * p[1], cy - scale * p[0]) for p in path]
    if len(points) > 1:
        draw.line(points, fill=(75, 214, 235), width=2)
    x, y = points[-1]
    for angle, color in ((expected, (250, 195, 80)), (heading, (75, 214, 235))):
        draw.line((x, y, x + 22 * math.sin(angle), y - 22 * math.cos(angle)), fill=color, width=3)
    draw.text((x0 + 10, y0 + 244), "Cyan: actual heading", font=font, fill=(75, 214, 235))
    draw.text((x0 + 10, y0 + 268), "Gold: integrated yaw cmd", font=font, fill=(250, 195, 80))
    draw.rounded_rectangle((20, 50, 365, 120), 8, fill=(18, 24, 34))
    draw.text((32, 59), f"Wrist position: {hand['position_mm_mean']:.1f} mm", font=font, fill="white")
    draw.text((32, 85), f"Wrist orientation: {hand['orientation_deg_mean']:.2f} deg", font=font, fill="white")
    return np.asarray(picture)


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--workspace", default="outputs/full_training/workspace.pt")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--label", default="Fresh paper-setting retry")
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument(
        "--scenarios", nargs="+", choices=("directions", "left_sidestep"), default=["directions", "left_sidestep"]
    )
    parser.add_argument("--wrist-camera", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not 1 < args.seconds <= 60:
        parser.error("--seconds must be in (1, 60]")
    args.enable_cameras = True
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app
    env = camera = None
    videos = []
    try:
        import numpy as np
        import torch
        from isaacsim.core.rendering_manager import ViewportManager

        from resgac.envs.tracking_env import TrackingEnv
        from resgac.envs.tracking_env_cfg import TrackingEnvCfg
        from resgac.learning.fast_sac import FastSAC, SACConfig
        from resgac.tasks.command_profiles import resolve_command_profile
        from resgac.tasks.curriculum_profiles import restore_curriculum_cfg
        from resgac.tasks.evaluation import error_metrics, trajectory
        from resgac.tasks.reward_profiles import resolve_reward_profile
        from resgac.tasks.video import EvaluationVideo, side_by_side
        from resgac.tasks.wrist_camera import WristCamera, add_visual_landmarks
        from resgac.tasks.wrist_visualization import WristCommandAxes

        class InspectionEnv(TrackingEnv):
            def _get_dones(self):
                failed, timeout = super()._get_dones()
                self.native_failed = failed.clone()
                self.native_timeout = timeout.clone()
                # Stop at the first native termination in the loop below. Suppress
                # auto-reset only to render its terminal pose, never to extend a trial.
                return torch.zeros_like(failed), torch.zeros_like(timeout)

        torch.set_num_threads(4)
        cp = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        meta = cp["metadata"]

        def digest(p):
            return hashlib.sha256(Path(p).read_bytes()).hexdigest()

        checkpoint_hash = digest(args.checkpoint)
        assert digest(args.workspace) == meta["workspace_sha256"]
        sac = SACConfig(**cp["config"])
        sac.compile = sac.mixed_precision = False
        cfg = TrackingEnvCfg()
        cfg.scene.num_envs = 1
        cfg.sim.device, cfg.seed = args.device, 104729
        cfg.method, cfg.reference_frame = sac.method, meta["frame"]
        cfg.stage, cfg.gac_integration = meta["stage"], meta["gac_integration"]
        cfg.action_bounds, cfg.foot_height_offset = meta["action_bounds"], meta["foot_height_offset"]
        cfg.reward_profile = resolve_reward_profile(metadata=meta)
        cfg.command_profile = resolve_command_profile(metadata=meta)
        restore_curriculum_cfg(cfg, meta)
        cfg.domain_randomization = cfg.observation_noise = False
        cfg.workspace_path = args.workspace
        cfg.episode_length_s = args.seconds + 5
        cfg.viewer.eye, cfg.viewer.lookat = (2.4, -2.8, 1.7), (0, 0, 0.65)
        cfg.video_recorder.window_width, cfg.video_recorder.window_height = 1280, 720
        env = InspectionEnv(cfg, render_mode="rgb_array")
        agent = FastSAC(sac, env.device)
        agent.load(args.checkpoint, optimizers=False)
        grid = add_visual_landmarks(env.sim.stage) if args.wrist_camera else add_grid(env.sim.stage)
        axes = WristCommandAxes(env.sim.stage, 1, 0.10)
        if args.wrist_camera:
            camera = WristCamera(env.sim.stage)
        reports = []
        for scenario in args.scenarios:
            folder = output / scenario
            folder.mkdir(exist_ok=True)
            env.reset(seed=cfg.seed)
            env.commands.enabled = False
            env.commands.velocity.zero_()
            env.commands.height[:] = 0.73
            rest = env.commands.fixed.clone()
            env.commands.desired.copy_(rest)
            env._get_observations()
            reset_count = int(env.reset_counts[0])
            previous_pose = env.world.pelvis_pose_w[0].detach().cpu().clone()
            origin = previous_pose[:2, 3].clone()
            initial_heading = math.atan2(float(previous_pose[1, 0]), float(previous_pose[0, 0]))
            previous_heading = initial_heading
            heading = expected = initial_heading
            title = f"{args.label} | {meta['stage']}{meta['stage_iteration'] // 1000}k"
            subtitle = "Whole-body policy | moving wrists; target axes X red / Y green / Z blue | 1x real time"
            video = EvaluationVideo(folder / "inspection.mp4", 25, title, subtitle)
            videos = [video]
            if camera:
                videos.append(EvaluationVideo(folder / "with_wrist_camera.mp4", 25, title, subtitle))
                camera.update(env.world.eef_pose_w[0, 1])
            axes.update(env.relative.reference.pose_w[:, None] @ env.commands.desired)
            for _ in range(5):
                env.sim.render()
            trace = {
                k: []
                for k in (
                    "time",
                    "command",
                    "pelvis_world",
                    "desired_world",
                    "eef_world",
                    "error",
                    "velocity_body",
                    "yaw_rate",
                    "heading_error",
                    "active",
                    "native_failed",
                    "wrist_camera_world",
                )
            }
            path, rolling = [(0.0, 0.0)], deque(maxlen=50)
            failed_at = None
            for tick in range(round(args.seconds / env.step_dt)):
                time = tick * env.step_dt
                command, phase = (
                    command_at(time) if scenario == "directions" else ((0, 0.3, 0), "Sustained left sidestep")
                )
                env.commands.velocity[0] = torch.tensor(command, device=env.device)
                env.commands.desired.copy_(trajectory("sweep", time, rest))
                obs = env._get_observations()
                torch.testing.assert_close(obs["policy"][:, 18:21], env.commands.velocity)
                with torch.no_grad():
                    action, mean = agent.act(obs["policy"], deterministic=True)
                    env.set_policy_mean(mean)
                    _, _, _, _, extras = env.step(action)
                values = extras["tracking"]
                failed = bool((env.native_failed | env.native_timeout)[0])
                elapsed = time + env.step_dt
                if failed:
                    failed_at = elapsed
                pose = values["pelvis_world"][0].detach().cpu()
                velocity = previous_pose[:3, :3].T @ ((pose[:3, 3] - previous_pose[:3, 3]) / env.step_dt)
                raw_heading = math.atan2(float(pose[1, 0]), float(pose[0, 0]))
                delta = math.atan2(math.sin(raw_heading - previous_heading), math.cos(raw_heading - previous_heading))
                heading += delta
                expected += command[2] * env.step_dt
                rolling.append([float(velocity[0]), float(velocity[1]), delta / env.step_dt])
                previous_pose, previous_heading = pose.clone(), raw_heading
                camera_pose = camera.update(values["eef_world"][0, 1]) if camera else torch.empty(0)
                for key, value in {
                    "time": torch.tensor(elapsed),
                    "command": env.commands.velocity,
                    "pelvis_world": values["pelvis_world"],
                    "desired_world": values["desired_world"],
                    "eef_world": values["eef_world"],
                    "error": values["error"],
                    "velocity_body": velocity[None],
                    "yaw_rate": torch.tensor([delta / env.step_dt]),
                    "heading_error": torch.tensor([heading - expected]),
                    "active": torch.tensor([not failed]),
                    "native_failed": torch.tensor([failed]),
                    "wrist_camera_world": camera_pose,
                }.items():
                    trace[key].append(value.detach().cpu().clone())
                if tick % 2 == 0 or failed:
                    axes.update(values["desired_world"])
                    center = pose[:3, 3].tolist()
                    ViewportManager.set_camera_view(
                        cfg.viewer.cam_prim_path,
                        eye=(center[0] + 2.4, center[1] - 2.8, 1.7),
                        target=(center[0], center[1], 0.65),
                    )
                    path.append((pose[:2, 3] - origin).tolist())
                    hand = error_metrics(values["error"].cpu()[None], torch.ones(1, 1, dtype=torch.bool))
                    frame = decorate(env.render(), path, heading, expected, hand, video.small)
                    frames = [frame] + ([side_by_side(frame, camera.capture())] if camera else [])
                    measured = np.mean(rolling, axis=0)
                    status = (
                        f"t={elapsed:05.2f}s | cmd vx/vy/yaw {command[0]:+.2f}/{command[1]:+.2f}/{command[2]:+.2f}"
                        f" | measured (1s) {measured[0]:+.2f}/{measured[1]:+.2f}/{measured[2]:+.2f}"
                        f" | yaw error {math.degrees(heading - expected):+.1f} deg"
                    )
                    for writer, picture in zip(videos, frames, strict=True):
                        writer.title = f"{title} | {phase}"
                        writer.append(
                            picture,
                            elapsed,
                            command[0],
                            measured[0],
                            hand["position_mm_mean"],
                            hand["orientation_deg_mean"],
                            not failed,
                            status=status,
                        )
                if tick % 250 == 0:
                    print(
                        f"[VIDEO] {scenario}: {time:.0f}/{args.seconds:g}s | yaw error {math.degrees(heading - expected):+.1f} deg",
                        flush=True,
                    )
                if failed:
                    for writer, picture in zip(videos, frames, strict=True):
                        writer.title = f"{title} | Native termination at {failed_at:.2f}s"
                        for _ in range(75):
                            writer.append(
                                picture,
                                elapsed,
                                0,
                                0,
                                hand["position_mm_mean"],
                                hand["orientation_deg_mean"],
                                False,
                                status="Native termination; frozen terminal pose. No reset or further simulation is shown.",
                            )
                    break
            assert int(env.reset_counts[0]) == reset_count, "Unexpected reset during recording"
            frames_written = video.frames
            for writer in videos:
                writer.close()
            video_paths = [str(writer.path.resolve()) for writer in videos]
            videos = []
            trace = {key: torch.stack(value) for key, value in trace.items()}
            assert all(torch.isfinite(value).all() for value in trace.values())
            torch.save(trace, folder / "trace.pt")
            mask = trace["active"] & (trace["time"][:, None] > 1)
            report = {
                "state": "completed",
                "checkpoint": str(Path(args.checkpoint).resolve()),
                "checkpoint_sha256": checkpoint_hash,
                "checkpoint_metadata": meta,
                "arguments": vars(args),
                "scenario": scenario,
                "segments": SEGMENTS if scenario == "directions" else None,
                "command_ramp_seconds": 0.6 if scenario == "directions" else 0,
                "wrist_trajectory": "sweep",
                "seed": cfg.seed,
                "nominal": True,
                "camera": "Follows pelvis position with fixed world azimuth; no heading compensation",
                "scope": "Separate one-env video diagnostic; no training, stabilization or corrective heading controller",
                "axes": axes.audit(),
                "visual_grid": grid,
                "wrist_camera": camera.audit() if camera else None,
                "survived": failed_at is None,
                "failed_at_s": failed_at,
                "resets_during_trial": 0,
                "hand_tracking": error_metrics(trace["error"], mask),
                "peak_heading_error_deg": float(trace["heading_error"].abs().max()) * 180 / math.pi,
                "final_heading_error_deg": math.degrees(heading - expected),
                "frames": frames_written,
                "fps": 25,
                "video_duration_s": frames_written / 25,
                "videos": video_paths,
            }
            (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            reports.append(report)
            print(
                json.dumps({k: report[k] for k in ("scenario", "survived", "failed_at_s", "frames", "videos")}),
                flush=True,
            )
        (output / "reports.json").write_text(json.dumps(reports, indent=2) + "\n")
    finally:
        for writer in videos:
            writer.close()
        if camera:
            camera.close()
        if env:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
