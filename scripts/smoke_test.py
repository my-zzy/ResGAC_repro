#!/usr/bin/env python3
"""Validate the independent G1 scene, actuator contracts, contacts and resets.

This exercises joint PD targets only; it does not evaluate a balance/RL policy.
"""

import argparse
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from resgac.runtime import check_versions, environment_snapshot


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def validate_env(env, steps):
    import torch

    from resgac.assets.joints import ACTION_JOINTS

    obs, _ = env.reset()
    require(obs["policy"].shape == (env.num_envs, 58), "Diagnostic observation shape")
    require(env.max_episode_length == 1000, "20 seconds must equal 1000 control steps")
    require(abs(env.step_dt - 0.02) < 1e-12, "Control rate must be 50 Hz")
    require(env.contacts.data.net_forces_w_history.torch.shape[1] == 4, "Four physics samples in contact history")
    require(tuple(env.robot.joint_names[i] for i in env.action_joint_ids) == ACTION_JOINTS, "Action ordering")
    data = env.robot.data
    require(bool((data.joint_stiffness.torch > 0).all()), "Every joint needs positive stiffness")
    require(bool((data.joint_damping.torch > 0).all()), "Every joint needs positive damping")
    limits = data.joint_pos_limits.torch
    require(
        bool(
            ((data.default_joint_pos.torch >= limits[..., 0]) & (data.default_joint_pos.torch <= limits[..., 1])).all()
        ),
        "Default posture violates joint limits",
    )

    # Probe all channels with distinct values to catch silently permuted actions.
    probe = torch.linspace(-0.1, 0.1, 29, device=env.device).expand(env.num_envs, -1)
    env._pre_physics_step(probe)
    expected = data.default_joint_pos.torch[:, env.action_joint_ids] + env.cfg.action_scale * probe
    torch.testing.assert_close(env.joint_targets[:, env.action_joint_ids], expected)
    env.reset()

    seen_contacts = torch.zeros((env.num_envs, 2), dtype=torch.bool, device=env.device)
    peak_forces = torch.zeros((env.num_envs, 2), device=env.device)
    actions = torch.zeros((env.num_envs, 29), device=env.device)
    failures = 0
    started = time.perf_counter()
    for step in range(steps):
        obs, reward, terminated, truncated, _ = env.step(actions)
        require(bool(torch.isfinite(obs["policy"]).all()), f"Nonfinite observation at step {step}")
        require(bool(torch.isfinite(data.root_link_pose_w.torch).all()), f"Nonfinite root pose at step {step}")
        require(bool(torch.isfinite(reward).all()), f"Nonfinite reward at step {step}")
        forces = env.contacts.data.net_forces_w_history.torch[:, :, env.foot_sensor_ids].norm(dim=-1).amax(dim=1)
        require(bool(torch.isfinite(forces).all()), f"Nonfinite contact forces at step {step}")
        seen_contacts |= forces > 1.0
        peak_forces = torch.maximum(peak_forces, forces)
        failures += int(terminated.sum())
        # Repeated reset exercise, independent of incidental falls in the PD-only run.
        if (step + 1) % 100 == 0:
            env.reset()
    elapsed = time.perf_counter() - started
    require(bool(seen_contacts.all()), "Both feet must report ground contact in every environment")
    jacobians = data.body_link_jacobian_w.torch[:, env.wrist_body_ids]
    require(jacobians.shape == (env.num_envs, 2, 6, 35), f"Unexpected wrist Jacobians: {jacobians.shape}")
    require(bool(torch.isfinite(jacobians).all()), "Nonfinite wrist Jacobians")
    torch.testing.assert_close(data.root_link_quat_w.torch.norm(dim=-1), torch.ones(env.num_envs, device=env.device))

    # Selected resets must clear selected buffers while preserving all other envs.
    env.step(probe)
    untouched = torch.arange(1, env.num_envs, 2, device=env.device)
    selected = torch.arange(0, env.num_envs, 2, device=env.device)
    q_before = data.joint_pos.torch[untouched].clone()
    root_before = data.root_link_pose_w.torch[untouched].clone()
    actions_before = env.actions[untouched].clone()
    counts_before = env.reset_counts.clone()
    env._reset_idx(selected)
    torch.testing.assert_close(data.joint_pos.torch[untouched], q_before)
    torch.testing.assert_close(data.root_link_pose_w.torch[untouched], root_before)
    torch.testing.assert_close(env.actions[untouched], actions_before)
    torch.testing.assert_close(env.reset_counts[untouched], counts_before[untouched])
    torch.testing.assert_close(env.reset_counts[selected], counts_before[selected] + 1)
    torch.testing.assert_close(data.joint_pos.torch[selected], data.default_joint_pos.torch[selected])
    expected_root = data.default_root_pose.torch[selected, :3] + env.scene.env_origins[selected]
    torch.testing.assert_close(data.root_link_pos_w.torch[selected], expected_root)
    require(bool((env.actions[selected] == 0).all()), "Selected action history not cleared")
    require(bool((env.episode_length_buf[selected] == 0).all()), "Selected episode timers not cleared")

    # Verify timeout handling independently of the short contact rollout.
    env.reset()
    env.episode_length_buf[0] = env.max_episode_length - 1
    _, _, terminated, truncated, _ = env.step(actions)
    require(bool(truncated[0]) and not bool(terminated[0]), "Timeout must be distinct from failure")
    require(int(env.episode_length_buf[0]) == 0, "Timeout must reset the episode")

    # Verify the failure predicate without producing a large ground penetration impulse.
    env.reset()
    pose = data.root_link_pose_w.torch[:1].clone()
    pose[:, 2] = 0.30
    env.robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=torch.tensor([0], device=env.device))
    terminated, truncated = env._get_dones()
    require(bool(terminated[0]) and not bool(truncated[0]), "Low pelvis must be a failure, not a timeout")
    env.reset()
    require(not any(name == "agile" or name.startswith("agile.") for name in sys.modules), "Imported AGILE")
    return {
        "num_envs": env.num_envs,
        "control_steps": steps,
        "physics_dt": env.physics_dt,
        "control_dt": env.step_dt,
        "episode_steps": env.max_episode_length,
        "rollout_wall_seconds": elapsed,
        "environment_transitions_per_second": env.num_envs * steps / elapsed,
        "joint_names_native": env.robot.joint_names,
        "joint_names_action": list(ACTION_JOINTS),
        "action_joint_ids": env.action_joint_ids,
        "wrist_body_ids": env.wrist_body_ids,
        "wrist_jacobian_shape": list(jacobians.shape),
        "foot_peak_forces_N": peak_forces.cpu().tolist(),
        "all_feet_contacted": bool(seen_contacts.all()),
        "fall_resets_during_pd_only_rollout": failures,
        "selective_reset_passed": True,
        "timeout_reset_passed": True,
        "failure_predicate_passed": True,
        "agile_imported": False,
        "robot_usd": env.cfg.scene.robot.spawn.usd_path,
        "stiffness_native": data.joint_stiffness.torch[0].cpu().tolist(),
        "damping_native": data.joint_damping.torch[0].cpu().tolist(),
    }


def main():
    # The check-only path deliberately does not initialize Isaac Sim or its caches.
    if "--check-only" in sys.argv:
        snapshot = environment_snapshot()
        check_versions(snapshot)
        print(json.dumps(snapshot, indent=2))
        return

    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--usd-path", help="Optional local G1 USD with the same hands-free 29-DoF joint contract")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs" / "smoke_test.json")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.num_envs < 1 or args.steps < 50:
        parser.error("Use --num-envs >= 1 and --steps >= 50 to allow foot contact")
    report = environment_snapshot()
    report["status"] = "running"
    report["source_sha256"] = {
        str(p.relative_to(REPO_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((REPO_ROOT / "resgac").rglob("*.py"))
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    app = env = None
    try:
        check_versions(report)
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Run on the GPU host; this sandbox may hide NVIDIA devices.")
        report["gpu"] = torch.cuda.get_device_name(0)
        app = AppLauncher(args).app
        from resgac.envs.base_env import G1BaseEnv
        from resgac.envs.base_env_cfg import G1BaseEnvCfg

        cfg = G1BaseEnvCfg()
        cfg.scene.num_envs = args.num_envs
        cfg.sim.device = args.device
        if args.usd_path:
            cfg.scene.robot.spawn.usd_path = args.usd_path
        env = G1BaseEnv(cfg)
        with torch.inference_mode():
            report["checks"] = validate_env(env, args.steps)
        report["status"] = "passed"
        print(f"SMOKE TEST PASSED: {args.num_envs} environment(s); report: {args.output}", flush=True)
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
