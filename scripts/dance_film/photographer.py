"""Command the trained F60k photographer to truck left/right and dolly in/out while aiming at the dancer."""

import argparse
import hashlib
import math
import sys
from pathlib import Path

import numpy as np
from orbit import OrbitShot
from timeline import shot_cuts

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
# The photographer starts behind the stage origin, facing positive X.
ORIGIN = np.array([-2.5, -0.10, 0.0])
LENS = np.array([0.12, 0.0, 0.03])
VELOCITIES = ((0, 0.58), (0, -0.58), (0.48, 0), (-0.48, 0))


def shot_velocity(t, cuts):
    i = min(3, int(np.searchsorted(cuts[1:], t, side="right")))
    u = np.clip((t - cuts[i]) / (cuts[i + 1] - cuts[i]), 0, 1)
    # Short ease in/out leaves time at the commanded speed for each camera move.
    ramp = min(u, 1 - u, 0.21) / 0.21
    return np.array(VELOCITIES[i]) * (ramp * ramp * (3 - 2 * ramp))


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "outputs/dance_film")
    parser.add_argument("--orbit", action="store_true", help="Circle the stage, then dolly in and out.")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app
    env = None
    try:
        import torch
        from scipy.spatial.transform import Rotation

        from resgac.envs.tracking_env import TrackingEnv
        from resgac.envs.tracking_env_cfg import TrackingEnvCfg
        from resgac.learning.fast_sac import FastSAC, SACConfig
        from resgac.tasks.command_profiles import resolve_command_profile
        from resgac.tasks.curriculum_profiles import restore_curriculum_cfg
        from resgac.tasks.reward_profiles import resolve_reward_profile

        dance = np.load(args.folder / "dancer.npz")
        dancer_poses = dance["qpos"]
        duration = len(dancer_poses) * float(dance["dt"])
        cuts = shot_cuts(duration)
        origin = ORIGIN.copy()
        # Allow room for the longer push-in when filming the two-pass version.
        orbit = OrbitShot() if args.orbit else None
        if orbit:
            origin[:2] = [-orbit.radius, 0]
        elif duration > 10:
            origin[0] -= 0.65
        cp = ROOT / "outputs/paper_setting_retry/training/stage_F.pt"
        digest = hashlib.sha256(cp.read_bytes()).hexdigest()
        assert digest == "46da274a7b7567fcb31928ce2d438ab264da054471ac8321e62b21a407323d2a"
        blob = torch.load(cp, weights_only=True, map_location="cpu")
        meta = blob["metadata"]
        sac = SACConfig(**blob["config"])
        sac.compile = sac.mixed_precision = False
        cfg = TrackingEnvCfg()
        cfg.scene.num_envs = 1
        cfg.sim.device = args.device
        cfg.seed = 104729
        cfg.method, cfg.reference_frame = sac.method, meta["frame"]
        cfg.stage, cfg.gac_integration = meta["stage"], meta["gac_integration"]
        cfg.action_bounds, cfg.foot_height_offset = meta["action_bounds"], meta["foot_height_offset"]
        cfg.reward_profile = resolve_reward_profile(metadata=meta)
        cfg.command_profile = resolve_command_profile(metadata=meta)
        restore_curriculum_cfg(cfg, meta)
        workspace = ROOT / "outputs/full_training/workspace.pt"
        assert hashlib.sha256(workspace.read_bytes()).hexdigest() == meta["workspace_sha256"]
        cfg.workspace_path = str(workspace)
        cfg.domain_randomization = cfg.observation_noise = False
        cfg.episode_length_s = max(30, duration + 3)
        env = TrackingEnv(cfg)
        agent = FastSAC(sac, env.device)
        agent.load(str(cp), optimizers=False)
        assert math.isclose(env.step_dt, float(dance["dt"]))
        env.reset(seed=cfg.seed)
        env.commands.enabled = False
        env.commands.height[:] = 0.73
        rest = env.commands.fixed.clone()
        env.commands.desired.copy_(rest)
        env._get_observations()
        roots = []
        qs = []
        wrists = []
        commands = []
        targets = []
        shots = []
        aim = dancer_poses[0, :3].copy()
        for i in range(-75, len(dancer_poses)):
            dancer = dancer_poses[max(i, 0)]
            t = max(i, 0) * env.step_dt
            H = env.relative.reference.pose_w[0].cpu().numpy().copy()
            pelvis = H[:3, 3] + origin
            yaw = math.atan2(H[1, 0], H[0, 0])
            aim += 0.10 * (dancer[:3] - aim)
            subject = np.array([aim[0], aim[1], 0.69 + 0.25 * (aim[2] - 0.73)])
            delta = subject - pelvis
            bearing = math.atan2(delta[1], delta[0]) - yaw
            bearing = math.atan2(math.sin(bearing), math.cos(bearing))
            yaw_rate = float(np.clip(1.4 * bearing, -0.40, 0.40))
            # Convert the stage-space dolly/truck request into the robot's heading frame.
            if orbit:
                stage_velocity = np.zeros(2)
                if wrists:
                    previous_lens = wrists[-1][:3, 3] + wrists[-1][:3, :3] @ LENS
                    stage_velocity = orbit.velocity(
                        t, roots[-1][:2, 3], previous_lens[:2], dancer_poses[i - 1, :2], bearing
                    )
                    lead = -0.16 * min(1, t) if orbit.shot == 0 else 0
                    yaw_rate = float(np.clip(1.8 * bearing + lead, -0.65, 0.65))
            else:
                stage_velocity = shot_velocity(t, cuts)
                if duration > 10:
                    # Limit dolly travel so outstretched arms still fit the portrait frame.
                    stage_velocity[0] *= 0.65
            vx, vy = H[:2, :2].T @ stage_velocity
            env.commands.velocity[0] = rest.new_tensor([vx, vy, yaw_rate])
            pos = rest[0, 1, :3, 3].cpu().numpy().copy()
            pos[0] += 0.035
            pos[2] += 0.025 * np.sin(t * 0.9)
            lens_guess = pelvis + H[:3, :3] @ (pos + LENS)
            ray = H[:3, :3].T @ (subject - lens_guess)
            az = np.clip(np.arctan2(ray[1], ray[0]), -0.52, 0.52)
            el = np.clip(np.arctan2(ray[2], np.hypot(*ray[:2])), -0.32, 0.32)
            rot = Rotation.from_euler("ZY", [az, -el]).as_matrix()
            env.commands.desired[0, 1, :3, 3] = rest.new_tensor(pos)
            env.commands.desired[0, 1, :3, :3] = rest.new_tensor(rot)
            obs = env._get_observations()
            with torch.inference_mode():
                act, mean = agent.act(obs["policy"], deterministic=True)
                env.set_policy_mean(mean)
                _, _, failed, timeout, extra = env.step(act)
            if bool((failed | timeout)[0]):
                raise RuntimeError(f"Photographer terminated at {t:.2f} s")
            if i < 0:
                continue
            pose = extra["tracking"]["pelvis_world"][0].cpu().numpy().copy()
            pose[:3, 3] += origin
            wrist = extra["tracking"]["eef_world"][0, 1].cpu().numpy().copy()
            wrist[:3, 3] += origin
            roots.append(pose)
            wrists.append(wrist)
            qs.append(env.robot.data.joint_pos.torch[0].cpu().numpy().copy())
            targets.append(subject)
            commands.append([vx, vy, yaw_rate])
            if orbit:
                shots.append(orbit.shot)
                if i % 500 == 0:
                    print(f"t={t:.2f}, orbit={np.rad2deg(orbit.sweep[0]):.1f} degrees, shot={orbit.shot}", flush=True)
                if orbit.finished(t):
                    break
        arrays = dict(root=roots, wrist=wrists, q=qs, commands=commands, focus=targets)
        if orbit:
            if not orbit.finished(t):
                raise RuntimeError(f"Dance ended before completing orbit and dolly (sweep {np.rad2deg(orbit.sweep)}).")
            arrays["shot_ids"] = np.asarray(shots, dtype=np.int8)
        assert all(np.isfinite(v).all() for v in arrays.values())
        np.savez_compressed(
            args.folder / "photographer.npz",
            **arrays,
            joints=env.robot.joint_names,
            dt=env.step_dt,
            checkpoint_sha256=digest,
        )
        print(f"Saved {len(qs)} F60k steps without a termination.", flush=True)
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
