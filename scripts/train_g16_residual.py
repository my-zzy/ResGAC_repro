#!/usr/bin/env python3
"""Train only arm residuals around frozen G16 and nominal GAC."""

import argparse
import hashlib
import json
import signal
import sys
import time
import zipfile
from collections import deque
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", default="outputs/g16/residual_pilot")
    p.add_argument("--policy", default="pretrained/g16/unitree_g1_velocity_e2e.onnx")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--iterations", type=int, default=5000, help="Total target iteration, including a resumed run")
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--buffer-steps", type=int, default=512)
    p.add_argument("--updates", type=int, default=4)
    p.add_argument("--residual-scale", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume")
    p.add_argument(
        "--profile",
        choices=["nominal", "initial", "mass", "friction", "gains", "push", "mild", "stress"],
        default="nominal",
    )
    p.add_argument("--compile", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--log-interval", type=int, default=100)
    p.add_argument("--save-interval", type=int, default=1000)
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if (
        min(
            args.num_envs,
            args.iterations,
            args.batch_size,
            args.buffer_steps,
            args.updates,
            args.log_interval,
            args.save_interval,
        )
        < 1
    ):
        p.error("Counts and intervals must be positive")
    if args.batch_size % args.num_envs:
        p.error("Batch size must be divisible by environment count")
    if not 0 < args.residual_scale <= 0.75:
        p.error("Residual scale must be in (0, 0.75] radians")
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    if (run / "latest.pt").exists() and not args.resume:
        p.error("Run has a checkpoint; use --resume or a fresh directory")
    if (run / "STOP").exists():
        p.error("Remove the run's STOP file before starting")
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    status = {"state": "initializing", "variant": "g16_residual_v1", "paper_results_reproduced": False}
    (run / "status.json").write_text(json.dumps(status, indent=2))
    app = AppLauncher(args).app
    env = agent = log = None
    metadata = {}
    code = 1
    try:
        import torch

        from resgac.envs.g16_residual_env import G16ResidualEnv, G16ResidualEnvCfg
        from resgac.learning.fast_sac import FastSAC, SACConfig
        from resgac.learning.replay import ReplayBuffer
        from resgac.runtime import environment_snapshot

        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("high")
        cfg = G16ResidualEnvCfg()
        cfg.scene.num_envs = args.num_envs
        cfg.scene.env_spacing = 4.0
        cfg.sim.device = args.device
        cfg.seed = args.seed
        cfg.walker_path = args.policy
        cfg.residual_scale = args.residual_scale
        cfg.robustness_profile = args.profile
        env = G16ResidualEnv(cfg)
        env.calibrate_rest()
        contract = env.contract()
        status["variant"] = contract["variant"]
        sac_cfg = SACConfig(
            method="g16_residual",
            batch_size=args.batch_size,
            buffer_steps=args.buffer_steps,
            updates=args.updates,
            compile=args.compile,
            mixed_precision=not args.no_amp,
            # The supplied G16 network is not guaranteed to be reflection-equivariant.
            symmetry_augmentation=False,
            actor_symmetry=0.0,
            critic_symmetry=0.0,
        )
        agent = FastSAC(sac_cfg, env.device)
        previous = {}
        if args.resume:
            saved = torch.load(args.resume, map_location="cpu", weights_only=True)
            if saved["metadata"].get("contract") != contract:
                raise ValueError("Cannot resume a different frozen-walker/task/action contract")
            previous = agent.load(args.resume)
            env.commands.fixed.copy_(torch.tensor(previous["rest_pose"], device=env.device)[None])
        start = previous.get("iteration", 0)
        if start >= args.iterations:
            raise ValueError("--iterations must exceed the checkpoint's iteration")
        frozen = {key: value.clone() for key, value in env.walker.model.state_dict().items()}
        initial_actor = {key: value.clone() for key, value in agent.actor.state_dict().items()}
        assert not any(x.requires_grad for x in env.walker.model.parameters())
        configuration = {
            "arguments": vars(args),
            "sac": asdict(sac_cfg),
            "contract": contract,
            "runtime": environment_snapshot(),
            "resume_semantics": "Continue networks/optimizers/normalizers; fresh replay and simulator",
        }
        paths = [*sorted((ROOT / "resgac").rglob("*.py")), *sorted((ROOT / "scripts").glob("*.py"))]
        configuration["source_sha256"] = {
            str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths
        }
        prefix = f"resume_{start}" if args.resume else "initial"
        (run / f"{prefix}_config.json").write_text(json.dumps(configuration, indent=2) + "\n")
        with zipfile.ZipFile(run / f"{prefix}_source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for f in [*paths, ROOT / "pyproject.toml"]:
                archive.write(f, f.relative_to(ROOT))
        metadata = {
            "method": "g16_residual",
            "frame": "H0",
            "gac_integration": cfg.gac_integration,
            "contract": contract,
            "rest_pose": env.commands.fixed[0].cpu().tolist(),
            "iteration": start,
            "seed": args.seed,
            "paper_results_reproduced": False,
        }
        if not args.resume:
            agent.save(run / "initial.pt", metadata)
        obs, _ = env.reset()
        replay = ReplayBuffer(
            args.num_envs, args.buffer_steps, agent.actor_dim, agent.critic_dim, agent.action_dim, env.device
        )
        lengths, returns = deque(maxlen=1000), deque(maxlen=1000)
        log = (run / "metrics.jsonl").open("a", buffering=1)
        started = time.monotonic()
        metrics = {}
        for iteration in range(start, args.iterations):
            with torch.no_grad():
                action, mean = agent.act(obs["policy"])
                env.set_policy_mean(mean)
                following, reward, failed, timeout, extras = env.step(action)
                replay.add(obs, action, reward, following, failed, timeout, extras["terminal_observation"])
                obs = {k: v.clone() for k, v in following.items()}
            lengths.extend(extras["completed_lengths"].cpu().tolist())
            returns.extend(extras["completed_returns"].cpu().tolist())
            if replay.size >= sac_cfg.learning_starts:
                batches = replay.sample(args.batch_size, args.updates)
                for update in range(args.updates):
                    metrics.update(agent.update({k: v[update] for k, v in batches.items()}))
            metadata["iteration"] = iteration + 1
            if (iteration + 1) % args.log_interval == 0 or iteration == start:
                if not all(torch.isfinite(v).all() for v in metrics.values()):
                    raise FloatingPointError("Nonfinite learning metrics")
                record = {
                    "iteration": iteration + 1,
                    "target_iterations": args.iterations,
                    **{k: float(v) for k, v in metrics.items()},
                    "mean_step_reward": reward.mean().item(),
                    "hand_position_mm": env.last_reward_state["error"][..., :3, 3].norm(dim=-1).mean().item() * 1000,
                    "mean_episode_length": sum(lengths) / len(lengths) if lengths else None,
                    "mean_episode_return": sum(returns) / len(returns) if returns else None,
                    "completed_episodes_in_window": len(lengths),
                    "residual_rms_rad": (cfg.residual_scale * action).square().mean().sqrt().item(),
                    "steps_per_second": (iteration + 1 - start) / (time.monotonic() - started),
                    "elapsed_seconds": time.monotonic() - started,
                    "gpu_allocated_gib": torch.cuda.memory_allocated() / 2**30,
                }
                log.write(json.dumps(record) + "\n")
                print(json.dumps(record), flush=True)
                status.update(state="training", **record)
                (run / "status.json").write_text(json.dumps(status, indent=2) + "\n")
            if (iteration + 1) % args.save_interval == 0:
                agent.save(run / "latest.pt", metadata)
                agent.save(run / f"iteration_{iteration + 1}.pt", metadata)
            if stopping or (run / "STOP").exists():
                stopping = True
                break
        unchanged = all(torch.equal(value, frozen[key]) for key, value in env.walker.model.state_dict().items())
        changed = any(not torch.equal(value, initial_actor[key]) for key, value in agent.actor.state_dict().items())
        if not unchanged:
            raise RuntimeError("Frozen walker weights changed")
        agent.save(run / "latest.pt", metadata)
        agent.export(run / "arm_policy.ts")
        status.update(
            state="stopped" if stopping else "completed",
            iteration=metadata["iteration"],
            elapsed_seconds=time.monotonic() - started,
            walker_weights_unchanged=unchanged,
            arm_actor_updated=changed,
            learning_updates=agent.update_count,
            checkpoint=str((run / "latest.pt").resolve()),
            contract=contract,
        )
        code = 0
    except Exception:
        import traceback

        status.update(state="failed", error=traceback.format_exc())
        print(status["error"], flush=True)
        if agent is not None and metadata:
            agent.save(run / "recovery.pt", metadata)
    finally:
        if log is not None:
            log.close()
        (run / "status.json").write_text(json.dumps(status, indent=2) + "\n")
        if env is not None:
            env.close()
        app.close(exit_code=code)


if __name__ == "__main__":
    main()
