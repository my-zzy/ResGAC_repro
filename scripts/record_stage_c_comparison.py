#!/usr/bin/env python3
"""Record a frozen Stage C policy on a shared 60-second command sequence."""

import argparse
import hashlib
import json
import math
import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SEGMENTS = (
    (0, 4, "Stand", (0, 0, 0)),
    (4, 11, "Forward", (0.3, 0, 0)),
    (11, 13, "Stop", (0, 0, 0)),
    (13, 20, "Backward", (-0.3, 0, 0)),
    (20, 22, "Stop", (0, 0, 0)),
    (22, 29, "Left sidestep", (0, 0.3, 0)),
    (29, 31, "Stop", (0, 0, 0)),
    (31, 38, "Right sidestep", (0, -0.3, 0)),
    (38, 40, "Stop", (0, 0, 0)),
    (40, 47, "Turn left", (0, 0, 0.3)),
    (47, 49, "Stop", (0, 0, 0)),
    (49, 56, "Turn right", (0, 0, -0.3)),
    (56, 60, "Final stop", (0, 0, 0)),
)


def command_at(time):
    previous = (0, 0, 0)
    for start, end, phase, target in SEGMENTS:
        if start <= time < end:
            u = min(1.0, (time - start) / 0.6)
            blend = u**3 * (10 - 15 * u + 6 * u * u)
            return tuple(a + blend * (b - a) for a, b in zip(previous, target, strict=True)), phase
        previous = target
    return (0, 0, 0), "Final stop"


def add_grid(stage):
    from pxr import Gf, UsdGeom

    lines = UsdGeom.BasisCurves.Define(stage, "/World/InspectionGrid")
    points = []
    for n in range(-20, 21):
        points.extend((Gf.Vec3f(n, -20, 0.002), Gf.Vec3f(n, 20, 0.002)))
        points.extend((Gf.Vec3f(-20, n, 0.002), Gf.Vec3f(20, n, 0.002)))
    lines.CreateTypeAttr("linear")
    lines.CreateCurveVertexCountsAttr([2] * (len(points) // 2))
    lines.CreatePointsAttr(points)
    lines.CreateWidthsAttr([0.008])
    lines.SetWidthsInterpolation("constant")
    lines.CreateDisplayColorAttr([Gf.Vec3f(0.48, 0.51, 0.54)])
    return {"spacing_m": 1.0, "collision": False}


def decorate(frame, path, heading, expected_heading, hand, font):
    import numpy as np
    from PIL import Image, ImageDraw

    picture = Image.fromarray(frame[..., :3])
    draw = ImageDraw.Draw(picture)
    x0, y0, size = picture.width - 260, 16, 240
    draw.rounded_rectangle((x0, y0, x0 + size, y0 + size + 64), 8, fill=(18, 24, 34))
    draw.text((x0 + 12, y0 + 7), "World path / 1 m grid", font=font, fill="white")
    center_x, center_y, scale = x0 + size / 2, y0 + 140, 32
    for i in range(-3, 4):
        draw.line((center_x + i * scale, y0 + 40, center_x + i * scale, y0 + 236), fill=(48, 61, 75))
        draw.line((x0 + 20, center_y + i * scale, x0 + 220, center_y + i * scale), fill=(48, 61, 75))

    def project(point):
        return center_x + scale * point[1], center_y - scale * point[0]

    draw.text((center_x + 5, y0 + 40), "+X", font=font, fill=(255, 150, 150))
    draw.text((x0 + 190, center_y), "+Y", font=font, fill=(150, 255, 170))
    points = [project(point) for point in path]
    if len(points) > 1:
        draw.line(points, fill=(75, 214, 235), width=2)
    x, y = points[-1]
    draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(75, 214, 235))
    for angle, color in ((expected_heading, (250, 195, 80)), (heading, (75, 214, 235))):
        draw.line((x, y, x + 22 * math.sin(angle), y - 22 * math.cos(angle)), fill=color, width=3)
    draw.text((x0 + 12, y0 + 243), "Cyan: actual heading", font=font, fill=(75, 214, 235))
    draw.text((x0 + 12, y0 + 267), "Gold: integrated yaw cmd", font=font, fill=(250, 195, 80))
    draw.rounded_rectangle((20, 16, 345, 86), 8, fill=(18, 24, 34))
    draw.text((32, 25), f"Wrist position error: {hand['position_mm_mean']:.1f} mm", font=font, fill="white")
    draw.text((32, 51), f"Wrist orientation: {hand['orientation_deg_mean']:.2f} deg", font=font, fill="white")
    return np.asarray(picture)


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--workspace", default="outputs/full_training/workspace.pt")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--seconds", type=float, default=60.0)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not 0 < args.seconds <= 60:
        parser.error("--seconds must be in (0, 60]")
    args.enable_cameras = True
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args).app
    env = video = None
    try:
        import numpy as np
        import torch
        from isaacsim.core.rendering_manager import ViewportManager

        from resgac.envs.tracking_env import TrackingEnv
        from resgac.envs.tracking_env_cfg import TrackingEnvCfg
        from resgac.learning.fast_sac import FastSAC, SACConfig
        from resgac.tasks.command_profiles import resolve_command_profile
        from resgac.tasks.curriculum_profiles import restore_curriculum_cfg
        from resgac.tasks.evaluation import error_metrics
        from resgac.tasks.reward_profiles import resolve_reward_profile
        from resgac.tasks.video import EvaluationVideo
        from resgac.tasks.wrist_visualization import WristCommandAxes

        torch.set_num_threads(4)
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        meta = checkpoint["metadata"]
        if meta["stage"] != "C":
            raise ValueError("This recording sequence is intended for Stage C")
        sac = SACConfig(**checkpoint["config"])
        sac.compile = sac.mixed_precision = False
        cfg = TrackingEnvCfg()
        cfg.scene.num_envs = 1
        cfg.sim.device, cfg.seed = args.device, 104729
        cfg.method, cfg.reference_frame = sac.method, meta["frame"]
        cfg.stage, cfg.gac_integration = meta["stage"], meta["gac_integration"]
        cfg.action_bounds = meta.get("action_bounds", "unit")
        cfg.foot_height_offset = meta.get("foot_height_offset", 0)
        cfg.reward_profile = resolve_reward_profile(metadata=meta)
        restore_curriculum_cfg(cfg, meta)
        cfg.command_profile = resolve_command_profile(metadata=meta)
        cfg.domain_randomization = cfg.observation_noise = False
        cfg.workspace_path = args.workspace
        cfg.episode_length_s = args.seconds + 5
        cfg.viewer.eye, cfg.viewer.lookat = (2.4, -2.8, 1.7), (0, 0, 0.65)
        cfg.video_recorder.window_width, cfg.video_recorder.window_height = 1280, 720
        env = TrackingEnv(cfg, render_mode="rgb_array")
        agent = FastSAC(sac, env.device)
        agent.load(args.checkpoint, optimizers=False)
        grid = add_grid(env.sim.stage)
        axes = WristCommandAxes(env.sim.stage, 1, 0.10)
        env.reset(seed=cfg.seed)
        env.commands.enabled = False
        env.commands.velocity.zero_()
        env.commands.height[:] = 0.73
        env.commands.desired.copy_(env.commands.fixed)
        env._get_observations()
        axes.update(env.relative.reference.pose_w[:, None] @ env.commands.desired)
        origin = env.world.pelvis_pose_w[0, :2, 3].cpu().clone()
        video = EvaluationVideo(
            output / "inspection.mp4",
            25,
            f"{args.label} | Stage C {meta['stage_iteration']:,} | Stand",
            "Whole-body ResGAC | fixed wrist targets: X red / Y green / Z blue | 1x real-time | 0.6 s command ramps",
        )
        for _ in range(5):
            env.sim.render()
        trace = {k: [] for k in ("command", "pelvis_world", "error", "velocity_body", "yaw_rate", "active")}
        rolling = deque(maxlen=50)
        path = [(0.0, 0.0)]
        expected_heading = 0.0
        survived = True
        failed_at = None
        last_frame = None
        for tick in range(round(args.seconds / env.step_dt)):
            time = tick * env.step_dt
            command, phase = command_at(time)
            env.commands.velocity[0] = torch.tensor(command, device=env.device)
            obs = env._get_observations()
            torch.testing.assert_close(obs["policy"][:, 18:21], env.commands.velocity)
            with torch.no_grad():
                action, policy_mean = agent.act(obs["policy"], deterministic=True)
                env.set_policy_mean(policy_mean)
                _, _, failed, timeout, extras = env.step(action)
            if bool((failed | timeout)[0]):
                survived, failed_at = False, time + env.step_dt
                break
            pose = extras["tracking"]["pelvis_world"]
            velocity = (pose[0, :3, :3].T @ env.robot.data.root_link_lin_vel_w.torch[0]).cpu()
            omega = (pose[0, :3, :3].T @ env.robot.data.root_link_ang_vel_w.torch[0]).cpu()
            rolling.append([float(velocity[0]), float(velocity[1]), float(omega[2])])
            expected_heading += command[2] * env.step_dt
            for key, value in {
                "command": env.commands.velocity,
                "pelvis_world": pose,
                "error": extras["tracking"]["error"],
                "velocity_body": velocity[None],
                "yaw_rate": omega[2:3],
                "active": torch.tensor([True]),
            }.items():
                trace[key].append(value.detach().clone().cpu())
            if tick % 2 == 0:
                axes.update(extras["tracking"]["desired_world"])
                center = pose[0, :3, 3].cpu().tolist()
                ViewportManager.set_camera_view(
                    cfg.viewer.cam_prim_path,
                    eye=(center[0] + 2.4, center[1] - 2.8, 1.7),
                    target=(center[0], center[1], 0.65),
                )
                heading = math.atan2(float(pose[0, 1, 0]), float(pose[0, 0, 0]))
                heading_error = math.atan2(math.sin(heading - expected_heading), math.cos(heading - expected_heading))
                path.append((pose[0, :2, 3].cpu() - origin).tolist())
                hand = error_metrics(extras["tracking"]["error"].cpu()[None], torch.ones(1, 1, dtype=torch.bool))
                frame = decorate(env.render(), path, heading, expected_heading, hand, video.small)
                measured = np.mean(rolling, axis=0)
                video.title = f"{args.label} | Stage C {meta['stage_iteration']:,} | {phase}"
                status = (
                    f"t={time + env.step_dt:05.2f}s  |  cmd vx/vy/yaw: {command[0]:+.2f}/{command[1]:+.2f}/{command[2]:+.2f}"
                    f"  |  measured (1s): {measured[0]:+.2f}/{measured[1]:+.2f}/{measured[2]:+.2f}"
                    f"  |  yaw error: {math.degrees(heading_error):+.1f} deg"
                )
                video.append(
                    frame,
                    time,
                    command[0],
                    measured[0],
                    hand["position_mm_mean"],
                    hand["orientation_deg_mean"],
                    True,
                    status=status,
                )
                last_frame = frame
            if tick % 250 == 0:
                print(f"[VIDEO] {args.label}: {time:.0f}/{args.seconds:g} seconds, {phase}", flush=True)
        if not survived and last_frame is not None:
            video.title = f"{args.label} | Trial ended at {failed_at:.2f}s"
            for _ in range(75):
                video.append(
                    last_frame,
                    failed_at,
                    0,
                    0,
                    0,
                    0,
                    False,
                    status="Trial ended: fall / joint limit. Frozen at last valid frame; no reset is shown.",
                )
        video.close()
        frames = video.frames
        video = None
        trace = {key: torch.stack(value) for key, value in trace.items()}
        torch.save(trace, output / "trace.pt")
        hand = error_metrics(trace["error"], trace["active"] & (torch.arange(len(trace["active"]))[:, None] >= 50))
        report = {
            "state": "completed",
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "checkpoint_sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
            "checkpoint_metadata": meta,
            "arguments": vars(args),
            "segments": SEGMENTS,
            "command_ramp_seconds": 0.6,
            "camera": "Position follows pelvis; world azimuth remains fixed; no heading compensation",
            "scope": "Fresh nominal simulation with changing commands; separate from the fixed-command evaluation. No training or corrective heading controller.",
            "axes": axes.audit(),
            "visual_grid": grid,
            "survived": survived,
            "failed_at_s": failed_at,
            "hand_tracking": hand,
            "frames": frames,
            "fps": 25,
            "video_duration_s": frames / 25,
            "video": str((output / "inspection.mp4").resolve()),
        }
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({k: report[k] for k in ("state", "survived", "failed_at_s", "frames", "video")}), flush=True)
    finally:
        if video is not None:
            video.close()
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
