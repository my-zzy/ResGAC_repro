#!/usr/bin/env python3
"""Validate G1 reference-frame Jacobians against simulator forward kinematics.

Perturb all 35 generalized coordinates in varied floating-base postures, then
compare Jacobian velocities against simulator velocities. No learned policy.
"""

import argparse
import hashlib
import json
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from resgac.runtime import check_versions, environment_snapshot


def validate(env, epsilon, checks):
    import torch

    from resgac.controllers.isaaclab_kinematics import IsaacLabKinematics
    from resgac.controllers.relative_kinematics import relative_body_twist
    from resgac.controllers.se3 import (
        geometric_feedback,
        make_transform,
        matrix_to_quat_xyzw,
        quat_xyzw_to_matrix,
        so3_exp,
        vee,
    )

    robot, device, n = env.robot, env.device, env.num_envs
    env.reset()
    gen = torch.Generator(device=device).manual_seed(31)
    pose = robot.data.default_root_pose.torch.clone()
    pose[:, :3] += env.scene.env_origins
    pose[:, 2] = 1.5
    root_rotvec = (torch.rand(n, 3, generator=gen, device=device) - 0.5) * torch.tensor([0.6, 0.7, 4.0], device=device)
    pose[:, 3:] = matrix_to_quat_xyzw(so3_exp(root_rotvec))
    positions = robot.data.default_joint_pos.torch.clone()
    positions += 0.3 * (torch.rand(n, 29, generator=gen, device=device) - 0.5)
    limits = robot.data.soft_joint_pos_limits.torch
    positions.clamp_(min=limits[..., 0] + 0.02, max=limits[..., 1] - 0.02)

    def write_state(root_pose, joint_pos, root_com_velocity=None, joint_velocity=None):
        robot.write_joint_state_to_sim_index(
            position=joint_pos,
            velocity=torch.zeros_like(joint_pos) if joint_velocity is None else joint_velocity,
        )
        robot.write_root_pose_to_sim_index(root_pose=root_pose)
        robot.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros(n, 6, device=device) if root_com_velocity is None else root_com_velocity
        )

    write_state(pose, positions)
    # Nonzero translations AND rotations ensure the tool-offset pathway is tested.
    tools = make_transform(
        so3_exp(torch.tensor([[0.2, -0.1, 0.3], [-0.1, 0.3, -0.2]], device=device)),
        torch.tensor([[0.08, 0.03, -0.02], [0.10, -0.04, 0.025]], device=device),
    )
    adapter = IsaacLabKinematics(robot, tools, env.scene.env_origins[:, 2])
    nominal_world = adapter.capture()
    nominal = {frame: nominal_world.in_frame(frame) for frame in ("P", "H", "H0")}
    numeric_columns = {frame: [] for frame in nominal}
    root_rotation = quat_xyzw_to_matrix(pose[:, 3:])
    for column in range(35):
        pair = []
        for sign in (1, -1):
            root, joints = pose.clone(), positions.clone()
            if column < 3:
                root[:, column] += sign * epsilon
            elif column < 6:
                axis = torch.eye(3, device=device)[column - 3]
                root[:, 3:] = matrix_to_quat_xyzw(so3_exp(sign * epsilon * axis) @ root_rotation)
            else:
                joints[:, column - 6] += sign * epsilon
            write_state(root, joints)
            state = adapter.capture()
            pair.append({frame: state.in_frame(frame).eef_pose_r.double() for frame in nominal})
        for frame, reference in nominal.items():
            derivative = (pair[0][frame] - pair[1][frame]) / (2 * epsilon)
            rotation_t = reference.eef_pose_r[..., :3, :3].double().transpose(-1, -2)
            linear = (rotation_t @ derivative[..., :3, 3:4]).squeeze(-1)
            angular = vee(rotation_t @ derivative[..., :3, :3])
            numeric_columns[frame].append(torch.cat((linear, angular), dim=-1))

    checks["finite_difference"] = {}
    failures = []
    for frame, reference in nominal.items():
        numeric = torch.stack(numeric_columns[frame], dim=-1)
        analytic = reference.body_jacobian.double()
        error = (numeric - analytic).abs()
        checks["finite_difference"][frame] = {
            "maximum_linear_error_m_per_unit": error[..., :3, :].max().item(),
            "maximum_angular_error_rad_per_unit": error[..., 3:, :].max().item(),
            "per_column_max_error": error.amax(dim=(0, 1, 2)).cpu().tolist(),
        }
        # Float32 PhysX poses at separated world origins limit finite-difference precision.
        if not torch.allclose(numeric, analytic, atol=0.004, rtol=0.01):
            failures.append(f"{frame} finite-difference mismatch; max={error.max().item():.6g}")
        if reference.arm_jacobian.shape != (n, 2, 6, 7):
            failures.append(f"{frame} arm Jacobian shape")
        for arm, columns in enumerate(adapter.arm_columns):
            torch.testing.assert_close(
                reference.arm_jacobian[:, arm], reference.body_jacobian[:, arm].index_select(-1, columns)
            )

    # The public base-coordinate contract is root-link world velocity.
    expected_root_jacobian = torch.zeros(n, 6, 35, device=device)
    expected_root_jacobian[..., :6] = torch.eye(6, device=device)
    torch.testing.assert_close(nominal_world.pelvis_jacobian_w, expected_root_jacobian, atol=2e-6, rtol=2e-6)
    checks["root_link_coordinate_contract"] = True

    # Pelvis representation removes every rigid base motion. H0 retains vertical
    # relative motion; the actor must not leak simulator base linear velocity.
    torch.testing.assert_close(
        nominal["P"].body_jacobian[..., :6], torch.zeros_like(nominal["P"].body_jacobian[..., :6]), atol=2e-5, rtol=0
    )
    v = torch.zeros_like(nominal_world.generalized_velocity)
    v[:, 2] = 0.2
    nominal_world.generalized_velocity = v
    relative = nominal_world.in_frame("H0")
    torch.testing.assert_close(relative.actor_body_twist, torch.zeros_like(relative.actor_body_twist))
    torch.testing.assert_close(
        relative.body_twist[..., :3].norm(dim=-1), torch.full((n, 2), 0.2, device=device), atol=2e-6, rtol=2e-6
    )
    checks["actor_base_linear_velocity_omitted"] = True

    # Confirm common-coordinate invariance on the real articulated poses.
    current = nominal["H0"].eef_pose_r
    change = make_transform(
        so3_exp(torch.tensor([0.4, -0.6, 0.8], device=device)), torch.tensor([0.7, 0.3, -0.5], device=device)
    )
    delta = make_transform(
        so3_exp(torch.tensor([0.03, -0.02, 0.04], device=device)), torch.tensor([0.01, -0.02, 0.03], device=device)
    )
    desired = current @ delta
    kp = torch.diag(torch.tensor([2.0, 3.0, 5.0], device=device))
    kr = torch.diag(torch.tensor([7.0, 11.0, 13.0], device=device))
    torch.testing.assert_close(
        geometric_feedback(current, desired, kp, kr),
        geometric_feedback(change @ current, change @ desired, kp, kr),
        atol=1e-5,
        rtol=1e-4,
    )
    checks["left_invariant_feedback"] = True

    # Verify measured velocities after actual physics updates, away from contacts.
    root_velocity = 0.2 * torch.randn(n, 6, generator=gen, device=device)
    joint_velocity = 0.25 * torch.randn(n, 29, generator=gen, device=device)
    write_state(pose, positions, root_velocity, joint_velocity)
    robot.set_joint_position_target_index(target=positions)
    maximum_world_error = 0.0
    maximum_relative_error = {frame: 0.0 for frame in nominal}
    for _ in range(8):
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(env.physics_dt)
        state = adapter.capture()
        predicted = (state.eef_jacobian_w @ state.generalized_velocity[:, None, :, None]).squeeze(-1)
        maximum_world_error = max(maximum_world_error, (predicted - state.eef_twist_w).abs().max().item())
        for frame in nominal:
            relative = state.in_frame(frame)
            ref_velocity = (relative.reference.jacobian_w @ state.generalized_velocity[..., None]).squeeze(-1)
            observed = relative_body_twist(
                state.eef_pose_w, state.eef_twist_w, relative.reference.pose_w[:, None], ref_velocity[:, None]
            )
            maximum_relative_error[frame] = max(
                maximum_relative_error[frame], (relative.body_twist - observed).abs().max().item()
            )
    checks["measured_velocity"] = {
        "world_max_abs_error": maximum_world_error,
        "relative_max_abs_errors": maximum_relative_error,
        "physics_steps": 8,
        "tolerance": 0.015,
    }
    if maximum_world_error > 0.015 or max(maximum_relative_error.values()) > 0.015:
        failures.append("Jacobian velocity differs from measured simulator velocity")
    # Validate the RL symmetry against actual G1 FK, not just a signed-permutation
    # involution. Custom asymmetric tools above are deliberately excluded here.
    from resgac.tasks.observations import joint_reflection, mirror_actions

    symmetric_adapter = IsaacLabKinematics(robot, ground_height=env.scene.env_origins[:, 2])
    write_state(pose, positions)
    original = symmetric_adapter.capture()
    reflection = torch.diag(torch.tensor([1.0, -1.0, 1.0, 1.0], device=device))
    mirrored_pose = pose.clone()
    mirrored_pose[:, :3] = env.scene.env_origins + (pose[:, :3] - env.scene.env_origins) * pose.new_tensor(
        [1.0, -1.0, 1.0]
    )
    mirrored_pose[:, 3:] = matrix_to_quat_xyzw(reflection[:3, :3] @ root_rotation @ reflection[:3, :3])
    mirrored_q = positions.clone()
    mirrored_q[:, env.action_joint_ids] = mirror_actions(positions[:, env.action_joint_ids])
    write_state(mirrored_pose, mirrored_q)
    mirrored = symmetric_adapter.capture()
    _, arm_sign = joint_reflection(device=device, arm_only=True)
    twist_sign = pose.new_tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    checks["sagittal_reflection"] = {}
    for frame in ("P", "H", "H0"):
        a, b = original.in_frame(frame), mirrored.in_frame(frame)
        expected = reflection @ a.eef_pose_r[:, [1, 0]] @ reflection
        expected_j = twist_sign[None, None, :, None] * a.arm_jacobian[:, [1, 0]] * arm_sign.reshape(1, 2, 1, 7)
        checks["sagittal_reflection"][frame] = {
            "pose_max_error": (b.eef_pose_r - expected).abs().max().item(),
            "arm_jacobian_max_error": (b.arm_jacobian - expected_j).abs().max().item(),
        }
        torch.testing.assert_close(b.eef_pose_r, expected, atol=2e-5, rtol=1e-4)
        torch.testing.assert_close(b.arm_jacobian, expected_j, atol=2e-5, rtol=1e-4)
    checks["num_envs"] = n
    checks["columns_tested"] = ["root_vx", "root_vy", "root_vz", "root_wx", "root_wy", "root_wz", *robot.joint_names]
    checks["epsilon"] = epsilon
    checks["tool_transforms"] = tools.cpu().tolist()
    checks["agile_imported"] = any(name == "agile" or name.startswith("agile.") for name in sys.modules)
    if checks["agile_imported"]:
        failures.append("AGILE imported")
    env.reset()
    if failures:
        raise AssertionError("; ".join(failures))


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--epsilon", type=float, default=0.002)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs" / "kinematics.json")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.num_envs < 1 or not 0 < args.epsilon <= 0.01:
        parser.error("Use positive num-envs and 0 < epsilon <= 0.01")
    report = environment_snapshot()
    report.update(status="running", checks={})
    report["source_sha256"] = {
        str(p.relative_to(REPO_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [*sorted((REPO_ROOT / "resgac").rglob("*.py")), Path(__file__).resolve()]
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    app = env = None
    try:
        check_versions(report)
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Run the validation on the GPU host.")
        report["gpu"] = torch.cuda.get_device_name(0)
        app = AppLauncher(args).app
        from resgac.envs.base_env import G1BaseEnv
        from resgac.envs.base_env_cfg import G1BaseEnvCfg

        cfg = G1BaseEnvCfg()
        cfg.scene.num_envs = args.num_envs
        cfg.sim.device = args.device
        env = G1BaseEnv(cfg)
        with torch.inference_mode():
            validate(env, args.epsilon, report["checks"])
        report["status"] = "passed"
        print(f"KINEMATICS PASSED: {args.num_envs} poses, 35 columns, P/H/H0; report: {args.output}", flush=True)
    except Exception:
        report["status"] = "failed"
        report["error"] = traceback.format_exc()
        print(report["error"], file=sys.stderr, flush=True)
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        try:
            if env is not None:
                env.close()
        finally:
            if app is not None:
                app.close(exit_code=0 if report["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
