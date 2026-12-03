#!/usr/bin/env python3
"""GAC arm tracking under physics with gravity off and a held root/non-arm pose.

This isolates nominal arm convergence; it does not test floating-base balance.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--output", default="outputs/gac.json")
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    app = AppLauncher(args).app
    env = None
    code = 1
    result = {"passed": False}
    try:
        import torch

        from resgac.controllers.gac import GeometricAdmittanceController
        from resgac.controllers.se3 import pose_error, so3_exp, so3_log
        from resgac.envs.base_env import G1BaseEnv
        from resgac.envs.base_env_cfg import G1BaseEnvCfg

        cfg = G1BaseEnvCfg()
        cfg.scene.num_envs = args.num_envs
        cfg.scene.robot.spawn.rigid_props.disable_gravity = True
        env = G1BaseEnv(cfg)
        env.reset()
        r = env.robot
        root = r.data.default_root_pose.torch.clone()
        root[:, :3] += env.scene.env_origins
        root[:, 2] = 1.5
        qdefault = r.data.default_joint_pos.torch.clone()
        arms, others = env.action_joint_ids[15:], env.action_joint_ids[:15]
        r.write_root_pose_to_sim_index(root_pose=root)
        relative = env.kinematics.capture().in_frame("P")
        desired = relative.eef_pose_r.clone()
        desired[..., :3, 3] += torch.tensor([0.04, 0.0, 0.02], device=env.device)
        desired[..., :3, :3] = desired[..., :3, :3] @ so3_exp(torch.tensor([0.08, -0.05, 0.03], device=env.device))
        controller = GeometricAdmittanceController()
        errors = []
        for _ in range(args.steps):
            q, qd = r.data.joint_pos.torch.clone(), r.data.joint_vel.torch.clone()
            q[:, others] = qdefault[:, others]
            qd[:, others] = 0
            r.write_root_pose_to_sim_index(root_pose=root)
            r.write_root_velocity_to_sim_index(root_velocity=torch.zeros(args.num_envs, 6, device=env.device))
            r.write_joint_state_to_sim_index(position=q, velocity=qd)
            relative = env.kinematics.capture().in_frame("P")
            nominal = controller(
                relative.eef_pose_r,
                desired,
                relative.body_twist,
                relative.arm_jacobian,
                q[:, arms].reshape(-1, 2, 7),
                qdefault[:, arms].reshape(-1, 2, 7),
            )
            target = qdefault.clone()
            target[:, arms] = nominal.flatten(1)
            r.set_joint_position_target_index(target=target)
            for _ in range(4):
                env.scene.write_data_to_sim()
                env.sim.step(render=False)
                env.scene.update(0.005)
            error = pose_error(env.kinematics.capture().in_frame("P").eef_pose_r, desired)
            errors.append(torch.stack((error[..., :3, 3].norm(dim=-1), so3_log(error[..., :3, :3]).norm(dim=-1)), -1))
        e = torch.stack(errors)
        result.update(
            initial_error=e[0].mean((0, 1)).tolist(),
            final_error=e[-50:].mean((0, 1, 2)).tolist(),
            max_joint_target_rad=target.abs().max().item(),
            steps=args.steps,
            conditions="Gravity off, root and non-arm joints held at reset every control tick",
        )
        assert torch.isfinite(e).all()
        assert e[-50:, ..., 0].mean() < 0.01, result
        assert e[-50:, ..., 1].mean() < 0.04, result
        result["passed"] = True
        code = 0
    except Exception:
        import traceback

        result["error"] = traceback.format_exc()
        print(result["error"], flush=True)
    finally:
        Path(args.output).write_text(json.dumps(result, indent=2))
        print(result, flush=True)
        if env is not None:
            env.close()
        app.close(exit_code=code)


if __name__ == "__main__":
    main()
