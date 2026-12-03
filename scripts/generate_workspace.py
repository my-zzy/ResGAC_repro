#!/usr/bin/env python3
"""Sample joint-feasible arm endpoints using the actual G1 simulator FK."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--output", default="outputs/workspace.pt")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app
    env = None
    code = 1
    try:
        import torch

        from resgac.envs.base_env import G1BaseEnv
        from resgac.envs.base_env_cfg import G1BaseEnvCfg
        from resgac.runtime import environment_snapshot

        cfg = G1BaseEnvCfg()
        cfg.scene.num_envs = args.num_envs
        cfg.seed = args.seed
        env = G1BaseEnv(cfg)
        env.reset()
        robot = env.robot
        ids = env.action_joint_ids[15:]
        default = robot.data.default_joint_pos.torch.clone()
        limits = robot.data.soft_joint_pos_limits.torch[:, ids]
        collected = {frame: [] for frame in ("P", "H", "H0")}
        rest_world = env.kinematics.capture()
        rest = {frame: rest_world.in_frame(frame).eef_pose_r[0].cpu() for frame in collected}
        joints = []
        # Deliberately conservative joint ranges; original dataset unavailable.
        radius = torch.tensor([0.65, 0.45, 0.65, 0.65, 0.5, 0.35, 0.35] * 2, device=env.device)
        for _ in range((args.samples + args.num_envs - 1) // args.num_envs):
            q = default.clone()
            q[:, ids] += (2 * torch.rand(args.num_envs, 14, device=env.device) - 1) * radius
            q[:, ids] = q[:, ids].clamp(min=limits[..., 0] + 0.02, max=limits[..., 1] - 0.02)
            robot.write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q))
            world = env.kinematics.capture()
            for frame in collected:
                collected[frame].append(world.in_frame(frame).eef_pose_r.cpu())
            joints.append(q[:, ids].cpu())
        poses = {k: torch.cat(v)[: args.samples] for k, v in collected.items()}
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "seed": args.seed,
            "samples": args.samples,
            "radius_rad": radius.cpu().tolist(),
            "tool_frame": "wrist_yaw_link",
            "root_height": 0.76,
            "feasibility": "Joint limits only; no collision-free path claim",
            "runtime": environment_snapshot(),
        }
        torch.save(
            {"poses": poses, "rest": rest, "arm_q": torch.cat(joints)[: args.samples], "metadata": metadata}, out
        )
        out.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
        print(f"Saved {args.samples} FK samples to {out}", flush=True)
        code = 0
    finally:
        if env is not None:
            env.close()
        app.close(exit_code=code)


if __name__ == "__main__":
    main()
