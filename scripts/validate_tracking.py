#!/usr/bin/env python3
"""Exercise all stages, methods, action/reset contracts and terminal observations."""

import argparse
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--num-envs", type=int, default=32)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--method", choices=["resgac", "e2e", "decoupled"], default="resgac")
    p.add_argument("--no-randomization", action="store_true")
    p.add_argument("--gac-integration", default="explicit", choices=["explicit", "implicit_damping"])
    p.add_argument("--output", default="outputs/tracking.json")
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    app = AppLauncher(args).app
    env = None
    report = {"passed": False}
    code = 1
    try:
        import torch

        from resgac.envs.tracking_env import TrackingEnv
        from resgac.envs.tracking_env_cfg import TrackingEnvCfg
        from resgac.runtime import environment_snapshot
        from resgac.tasks.observations import observation_size

        cfg = TrackingEnvCfg()
        cfg.scene.num_envs = args.num_envs
        cfg.method = args.method
        cfg.domain_randomization = not args.no_randomization
        cfg.gac_integration = args.gac_integration
        env = TrackingEnv(cfg)
        obs, _ = env.reset()
        report.update(runtime=environment_snapshot(), method=args.method, stages={}, integration=args.gac_integration)
        for stage in "ABCDEF":
            env.set_stage(stage)
            obs, _ = env.reset()
            failed_count = 0
            maximum_target = 0.0
            returns = torch.zeros(args.num_envs, device=env.device)
            for _step in range(args.steps):
                action = torch.zeros(args.num_envs, cfg.action_space, device=env.device)
                nominal = env.nominal.clone()
                env.set_policy_mean(action)
                obs, reward, failed, timeout, extras = env.step(action)
                for key, critic in (("policy", False), ("critic", True)):
                    assert obs[key].shape == (args.num_envs, observation_size(args.method, critic))
                    assert torch.isfinite(obs[key]).all()
                assert torch.isfinite(reward).all() and torch.isfinite(env.joint_targets).all()
                assert all(torch.isfinite(v).all() for v in env.last_terms.values())
                if args.method != "e2e":
                    live = ~(failed | timeout)
                    torch.testing.assert_close(env.joint_targets[live][:, env.action_joint_ids[15:]], nominal[live])
                returns += reward
                failed_count += failed.sum().item()
                maximum_target = max(maximum_target, env.joint_targets.abs().max().item())
            # Force a timeout and ensure replay receives the terminal state,
            # rather than the auto-reset state, with no failure penalty.
            env.reset()
            env.episode_length_buf[:] = env.max_episode_length - 1
            action.zero_()
            env.set_policy_mean(action)
            obs, reward, failed, timeout, extras = env.step(action)
            assert timeout.all()
            assert extras["terminal_observation"]["critic"].shape == obs["critic"].shape
            assert torch.equal(env.last_terms["termination"], -200 * failed.float())
            assert not env.raw.any() and not env.previous_mean.any()
            report["stages"][stage] = {
                "steps": args.steps,
                "failures": failed_count,
                "mean_return": returns.mean().item(),
                "maximum_target_rad": maximum_target,
            }
        assert not any(m == "agile" or m.startswith("agile.") for m in sys.modules)
        # Exactly vertical forward axes are terminal, not a crash of the entire
        # vectorized job. The geometry library itself remains strict.
        env.reset()
        root = env.robot.data.root_link_pose_w.torch.clone()
        root[:, 3:] = root.new_tensor([0.0, 2**-0.5, 0.0, 2**-0.5])
        env.robot.write_root_pose_to_sim_index(root_pose=root)
        failed, _ = env._get_dones()
        assert failed.all() and torch.isfinite(env.relative.body_jacobian).all()
        report["undefined_heading_terminates"] = True
        report["passed"] = True
        code = 0
    except Exception:
        report["error"] = traceback.format_exc()
        print(report["error"], flush=True)
    finally:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
        if env is not None:
            env.close()
        app.close(exit_code=code)


if __name__ == "__main__":
    main()
