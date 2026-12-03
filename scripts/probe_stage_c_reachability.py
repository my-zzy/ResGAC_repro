#!/usr/bin/env python3
"""Compare attainable swing-foot poses under legacy and joint-range bounds."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/stage_c_investigation/reachability.json")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app
    env = None
    try:
        import torch

        from resgac.controllers.se3 import quat_xyzw_to_matrix, so3_log
        from resgac.envs.base_env import G1BaseEnv
        from resgac.envs.base_env_cfg import G1BaseEnvCfg

        torch.set_num_threads(4)
        cfg = G1BaseEnvCfg()
        cfg.scene.num_envs = 96
        cfg.sim.device = args.device
        env = G1BaseEnv(cfg)
        env.reset()
        robot = env.robot
        foot = robot.find_bodies("left_ankle_roll_link")[0][0]
        joints = env.action_joint_ids[:6]
        cols = torch.tensor(joints, device=env.device) + 6
        q0 = robot.data.default_joint_pos.torch.clone()
        root = robot.data.default_root_pose.torch.clone()
        root[:, :3] += env.scene.env_origins
        root[:, 2] = 0.73
        robot.write_root_pose_to_sim_index(root_pose=root)
        robot.write_joint_state_to_sim_index(position=q0, velocity=torch.zeros_like(q0))
        foot0 = robot.data.body_link_pos_w.torch[:, foot].clone()
        # 3 heights x 4 fore/aft offsets x 8 initial guesses, all at fixed pelvis.
        targets = [(x, z) for z in (0.036, 0.063, 0.09) for x in (-0.10, 0.0, 0.10, 0.15)]
        target = foot0.clone()
        for i, (x, z) in enumerate(targets):
            target[i * 8 : (i + 1) * 8, 0] += x
            target[i * 8 : (i + 1) * 8, 2] = z
        hard = robot.data.joint_pos_limits.torch[:, joints].clone()
        result = {"pelvis_height_m": 0.73, "foot_frame": "left_ankle_roll_link", "orientation": "flat", "cases": {}}
        for mode in ("unit", "joint_range"):
            lo = torch.maximum(hard[..., 0], q0[:, joints] - 0.25) if mode == "unit" else hard[..., 0]
            hi = torch.minimum(hard[..., 1], q0[:, joints] + 0.25) if mode == "unit" else hard[..., 1]
            torch.manual_seed(11)
            q = q0.clone()
            q[:, joints] = (q[:, joints] + 0.1 * torch.randn_like(q[:, joints])).clamp(lo, hi)
            best_loss = torch.full((len(q),), float("inf"), device=env.device)
            best_q = q.clone()
            for _ in range(500):
                robot.write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q))
                pose = robot.data.body_link_pose_w.torch[:, foot]
                rotation = quat_xyzw_to_matrix(pose[:, 3:])
                error = torch.cat((target - pose[:, :3], so3_log(rotation.transpose(-1, -2))), -1)
                jacobian = robot.data.body_link_jacobian_w.torch[:, foot].index_select(-1, cols)
                error[:, 3:] *= 0.3
                jacobian = jacobian.clone()
                jacobian[:, 3:] *= 0.3
                loss = error.square().sum(-1)
                improved = loss < best_loss
                best_q[improved] = q[improved]
                best_loss = torch.minimum(best_loss, loss)
                gradient = (jacobian.transpose(-1, -2) @ error[..., None]).squeeze(-1)
                free = ((q[:, joints] > lo + 1e-5) | (gradient > 0)) & ((q[:, joints] < hi - 1e-5) | (gradient < 0))
                jacobian *= free[:, None]
                delta = (
                    jacobian.transpose(-1, -2)
                    @ torch.linalg.solve(
                        jacobian @ jacobian.transpose(-1, -2) + 1e-4 * torch.eye(6, device=env.device),
                        error[..., None],
                    )
                ).squeeze(-1)
                q[:, joints] = (q[:, joints] + 0.5 * delta.clamp(-0.15, 0.15)).clamp(lo, hi)
            q = best_q
            robot.write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q))
            pose = robot.data.body_link_pose_w.torch[:, foot]
            position_error = (target - pose[:, :3]).norm(dim=-1)
            angle_error = so3_log(quat_xyzw_to_matrix(pose[:, 3:])).norm(dim=-1)
            rows = []
            for i, (x, z) in enumerate(targets):
                best = i * 8 + (position_error + 0.1 * angle_error)[i * 8 : (i + 1) * 8].argmin().item()
                rows.append(
                    {
                        "fore_aft_offset_m": x,
                        "target_foot_height_m": z,
                        "position_error_mm": position_error[best].item() * 1000,
                        "orientation_error_deg": torch.rad2deg(angle_error[best]).item(),
                        "joint_solution_rad": q[best, joints].tolist(),
                    }
                )
            result["cases"][mode] = rows
        result["interpretation"] = (
            "Bounded numerical IK at fixed upright pelvis; a feasibility probe, not proof about all possible dynamic gaits."
        )
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
