#!/usr/bin/env python3
"""Prepare a physically verified, withdrawn arm pose without a nearby fixture."""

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
    p.add_argument("--output", required=True)
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    app = AppLauncher(args).app
    env = None
    report = {"state": "initializing"}
    code = 1
    try:
        import torch

        from resgac.assets.joints import ACTION_JOINTS
        from resgac.controllers.se3 import inverse, so3_exp, so3_log
        from resgac.envs.g16_residual_env import G16ResidualEnv, G16ResidualEnvCfg
        from resgac.tasks.peg import G16_FIXTURE_DISTANCE_M, G16_PEG_LENGTH_M, peg_state

        torch.set_num_threads(4)
        metadata = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["metadata"]
        cfg = G16ResidualEnvCfg()
        cfg.scene.num_envs = 1
        cfg.sim.device = args.device
        cfg.residual_scale = metadata["contract"]["residual_scale_rad"]
        cfg.gac_integration = metadata["contract"]["gac_integration"]
        env = G16ResidualEnv(cfg)
        env.reset(seed=104729)
        env.commands.enabled = False
        zeros = torch.zeros(1, 14, device=env.device)
        rest = torch.tensor(metadata["rest_pose"][1], device=env.device)
        fixture = rest.clone()
        fixture[:3, 3] += G16_FIXTURE_DISTANCE_M * fixture[:3, 0]
        goal = fixture[:3, 3] - (G16_PEG_LENGTH_M + 0.05) * fixture[:3, 0]
        for tick in range(-50, 200):
            env.calibrating = tick < 0
            env.commands.velocity.zero_()
            if tick == 0:
                start = env.world.eef_pose_w.clone()
                delta = so3_log(start[:, 1, :3, :3].transpose(-1, -2) @ fixture[:3, :3])
            if tick >= 0:
                u = min(1.0, tick / 100)
                blend = u**3 * (10 - 15 * u + 6 * u * u)
                target = start.clone()
                target[:, 1, :3, 3] += blend * (goal - start[:, 1, :3, 3])
                target[:, 1, :3, :3] = start[:, 1, :3, :3] @ so3_exp(blend * delta)
                env.commands.desired.copy_(inverse(env.relative.reference.pose_w[:, None]) @ target)
            env._get_observations()
            env.set_policy_mean(zeros)
            with torch.no_grad():
                _, _, failed, timeout, _ = env.step(zeros)
            if (failed | timeout).any():
                raise RuntimeError("Standing preparation failed")
        wrist = env.world.eef_pose_w[0, 1]
        tip = wrist[:3, 3] + G16_PEG_LENGTH_M * wrist[:3, 0]
        depth = ((tip - fixture[:3, 3]) * fixture[:3, 0]).sum().item()
        geometry = peg_state(wrist, fixture, length=G16_PEG_LENGTH_M)
        angle = so3_log(fixture[:3, :3].T @ wrist[:3, :3]).norm().item() * 180 / torch.pi
        error = (wrist[:3, 3] - goal).norm().item() * 1000
        report.update(
            state="completed",
            arm_joint_names=list(ACTION_JOINTS[15:]),
            arm_q=env.robot.data.joint_pos.torch[0, env.action_joint_ids[15:]].cpu().tolist(),
            fixture_rest_pose=metadata["rest_pose"][1],
            fixture_distance_m=G16_FIXTURE_DISTANCE_M,
            peg_length_m=G16_PEG_LENGTH_M,
            initial_tip_depth_m=depth,
            orientation_error_deg=angle,
            position_error_mm=error,
            checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
            initial_tip_front_depth_m=geometry["front_depth"].item(),
            verified_outside_bore=geometry["withdrawn"].item() and angle < 3.0,
            procedure="One second stand, two second retraction and two second hold; nominal GAC, no fixture contact",
        )
        if not report["verified_outside_bore"]:
            raise RuntimeError(f"No verified withdrawn pose: depth={depth}, angle={angle}")
        print(json.dumps(report), flush=True)
        code = 0
    except Exception:
        import traceback

        report.update(state="failed", error=traceback.format_exc())
        print(report["error"], flush=True)
    finally:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
        if env is not None:
            env.close()
        app.close(exit_code=code)


if __name__ == "__main__":
    main()
