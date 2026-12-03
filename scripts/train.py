#!/usr/bin/env python3
"""Train all six ResGAC stages or either local baseline; checkpoint and export."""

import argparse
import hashlib
import json
import shutil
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
    p.add_argument("--run-dir", default="outputs/resgac_h0")
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--method", choices=["resgac", "e2e", "decoupled"], default="resgac")
    p.add_argument("--frame", choices=["P", "H", "H0"], default="H0")
    p.add_argument("--start-stage", choices=list("ABCDEF"))
    p.add_argument("--end-stage", choices=list("ABCDEF"), default="F")
    p.add_argument(
        "--iterations-per-stage", type=int, help="Override stage budgets for validation; recorded as a deviation"
    )
    p.add_argument("--batch-size", type=int, default=8192)
    p.add_argument("--buffer-steps", type=int, default=1024)
    p.add_argument("--updates", type=int, default=8)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--no-randomization", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workspace", default="outputs/workspace.pt")
    p.add_argument("--resume")
    p.add_argument("--log-interval", type=int, default=100)
    p.add_argument("--save-interval", type=int, default=1000)
    p.add_argument("--keep-checkpoints", action="store_true", help="Preserve numbered periodic checkpoints")
    p.add_argument(
        "--command-profile",
        choices=["baseline", "balanced_c", "targeted_d"],
        help="Default baseline; inherited on resume",
    )
    p.add_argument(
        "--curriculum-profile",
        choices=["baseline", "gradual_d", "frozen_d25k"],
        help="Default baseline; inherited on resume",
    )
    p.add_argument(
        "--reward-profile",
        choices=["baseline", "tracking", "smoothing", "combined"],
        help="Default baseline; inherited on resume",
    )
    p.add_argument("--gac-integration", choices=["explicit", "implicit_damping"], default="explicit")
    p.add_argument(
        "--action-bounds",
        choices=["unit", "joint_range"],
        help="New runs default to joint_range; resume inherits the checkpoint contract",
    )
    p.add_argument("--optimizer-beta2", type=float, help="Default 0.999 for new runs; inherited on resume")
    p.add_argument(
        "--foot-height-offset",
        type=float,
        help="Foot point below ankle in meters; new runs use 0.037, resume inherits the checkpoint",
    )
    p.add_argument("--disable-early-stopping", action="store_true")
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if min(args.num_envs, args.batch_size, args.buffer_steps, args.updates, args.log_interval, args.save_interval) < 1:
        p.error("Environment, replay, batch, update and interval sizes must be positive")
    if args.iterations_per_stage is not None and args.iterations_per_stage < 1:
        p.error("--iterations-per-stage must be positive")
    if args.batch_size % args.num_envs:
        p.error("--batch-size must be divisible by --num-envs")
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    if (run / "latest.pt").exists() and not args.resume:
        p.error("Run already has a checkpoint; use --resume or choose a fresh --run-dir")
    app = AppLauncher(args).app
    env = None
    agent = None
    code = 1
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    metadata = {}
    status = {"state": "initializing", "paper_results_reproduced": False}
    try:
        import torch

        from resgac.envs.tracking_env import TrackingEnv
        from resgac.envs.tracking_env_cfg import TrackingEnvCfg
        from resgac.learning.fast_sac import FastSAC, SACConfig
        from resgac.learning.replay import ReplayBuffer
        from resgac.runtime import environment_snapshot, training_action_contract
        from resgac.tasks.command_profiles import (
            CATEGORIES,
            command_categories,
            command_profile_definition,
            resolve_command_profile,
        )
        from resgac.tasks.curriculum import STAGES
        from resgac.tasks.curriculum_profiles import curriculum_profile_definition, resolve_curriculum_profile
        from resgac.tasks.reward_profiles import resolve_reward_profile, reward_overrides

        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("high")
        resume_checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
        resume_metadata = resume_checkpoint["metadata"] if resume_checkpoint is not None else None
        args.action_bounds, args.foot_height_offset = training_action_contract(
            args.action_bounds, args.foot_height_offset, resume_metadata
        )
        args.reward_profile = resolve_reward_profile(args.reward_profile, resume_metadata)
        args.command_profile = resolve_command_profile(args.command_profile, resume_metadata)
        args.curriculum_profile = resolve_curriculum_profile(args.curriculum_profile, resume_metadata)
        if args.optimizer_beta2 is None:
            args.optimizer_beta2 = (resume_checkpoint or {}).get("config", {}).get("optimizer_beta2", 0.999)
        del resume_checkpoint
        cfg = TrackingEnvCfg()
        cfg.scene.num_envs = args.num_envs
        cfg.sim.device = args.device
        cfg.seed = args.seed
        cfg.method = args.method
        cfg.reference_frame = args.frame
        cfg.workspace_path = args.workspace
        cfg.domain_randomization = not args.no_randomization
        cfg.gac_integration = args.gac_integration
        cfg.action_bounds = args.action_bounds
        cfg.foot_height_offset = args.foot_height_offset
        cfg.reward_profile = args.reward_profile
        cfg.command_profile = args.command_profile
        cfg.curriculum_profile = args.curriculum_profile
        cfg.stage = args.start_stage or (resume_metadata or {}).get("stage", "A")
        cfg.stage_iteration = (resume_metadata or {}).get("stage_iteration", 0) if args.start_stage is None else 0
        if args.reward_profile != "baseline" and (cfg.stage != "C" or args.end_stage != "C"):
            raise ValueError("Reward ablations must start and end in Stage C")
        if args.command_profile == "balanced_c" and (cfg.stage != "C" or args.end_stage != "C"):
            raise ValueError("balanced_c must start and end in Stage C")
        if args.command_profile == "targeted_d" and (cfg.stage != "D" or args.end_stage != "D"):
            raise ValueError("targeted_d must start and end in Stage D")
        if args.curriculum_profile != "baseline" and (
            cfg.stage != "D"
            or args.end_stage != "D"
            or args.method != "resgac"
            or args.reward_profile != "baseline"
            or (args.curriculum_profile == "gradual_d" and args.command_profile != "baseline")
        ):
            raise ValueError(
                "D curriculum profiles require D-only ResGAC and baseline rewards; gradual_d requires baseline commands"
            )
        env = TrackingEnv(cfg)
        sac_cfg = SACConfig(
            method=args.method,
            batch_size=args.batch_size,
            buffer_steps=args.buffer_steps,
            updates=args.updates,
            compile=not args.no_compile,
            mixed_precision=not args.no_amp,
            critic_symmetry=1.0 if args.method == "e2e" else 0.5,
            optimizer_beta2=args.optimizer_beta2,
            action_scales=env.action_bounds[: cfg.action_space].cpu().tolist()
            if args.action_bounds != "unit"
            else None,
        )
        agent = FastSAC(sac_cfg, env.device)
        previous = agent.load(args.resume) if args.resume else {}
        metadata = previous.copy()
        if previous and (previous["frame"] != args.frame or previous["gac_integration"] != args.gac_integration):
            raise ValueError("Cannot resume with a different manipulation frame or GAC integrator")
        if previous and previous.get("action_bounds", "unit") != args.action_bounds:
            raise ValueError("Cannot silently change action bounds when resuming")
        start_stage = args.start_stage or previous.get("stage", "A")
        stage_names = list("ABCDEF")
        selected = stage_names[stage_names.index(start_stage) : stage_names.index(args.end_stage) + 1]
        if not selected:
            raise ValueError("End stage precedes start stage")
        workspace_hash = (
            hashlib.sha256(Path(args.workspace).read_bytes()).hexdigest() if Path(args.workspace).is_file() else None
        )
        source_paths = [*sorted((ROOT / "resgac").rglob("*.py")), *sorted((ROOT / "scripts").glob("*.py"))]
        source_hashes = {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in source_paths}
        snapshot_name = "resume_source.zip" if args.resume else "source.zip"
        with zipfile.ZipFile(run / snapshot_name, "w", zipfile.ZIP_DEFLATED) as archive:
            for f in [*source_paths, ROOT / "pyproject.toml", *sorted((ROOT / "third_party").glob("*"))]:
                if f.is_file():
                    archive.write(f, f.relative_to(ROOT))
        configuration = {
            "arguments": vars(args),
            "sac": asdict(sac_cfg),
            "stages": {k: asdict(v) for k, v in STAGES.items()},
            "runtime": environment_snapshot(),
            "source_sha256": source_hashes,
            "workspace_sha256": workspace_hash,
            "resume_semantics": "Optimizer/network/normalization continuation; replay and simulator restart",
            "reward_overrides": reward_overrides(args.reward_profile),
            "command_profile_definition": command_profile_definition(args.command_profile),
            "curriculum_profile_definition": curriculum_profile_definition(args.curriculum_profile),
            "resume_checkpoint_sha256": hashlib.sha256(Path(args.resume).read_bytes()).hexdigest()
            if args.resume
            else None,
        }
        (run / ("resume_config.json" if args.resume else "config.json")).write_text(json.dumps(configuration, indent=2))
        metrics_file = (run / "metrics.jsonl").open("a", buffering=1)
        start_time = time.monotonic()
        total_steps = previous.get("total_steps", 0)
        invocation_steps = 0
        for stage_name in selected:
            stage = STAGES[stage_name]
            stage_start = 0
            if previous.get("stage") == stage_name and args.start_stage is None:
                stage_start = previous.get("stage_iteration", 0)
            env.set_stage(stage_name, stage_start)
            observation, _ = env.reset()
            replay = ReplayBuffer(
                args.num_envs, args.buffer_steps, agent.actor_dim, agent.critic_dim, agent.action_dim, env.device
            )
            lengths, returns = deque(maxlen=1000), deque(maxlen=1000)
            sustained = 0
            budget = args.iterations_per_stage or stage.iterations
            metrics = {}
            for iteration in range(stage_start, budget):
                env.set_stage(stage_name, iteration)
                with torch.no_grad():
                    action, mean = agent.act(observation["policy"])
                    env.set_policy_mean(mean)
                    following, reward, failed, timeout, extras = env.step(action)
                    replay.add(observation, action, reward, following, failed, timeout, extras["terminal_observation"])
                    observation = {k: v.clone() for k, v in following.items()}
                lengths.extend(extras["completed_lengths"].cpu().tolist())
                returns.extend(extras["completed_returns"].cpu().tolist())
                if replay.size >= sac_cfg.learning_starts:
                    samples = replay.sample(args.batch_size, args.updates)
                    for update in range(args.updates):
                        metrics.update(agent.update({k: v[update] for k, v in samples.items()}))
                total_steps += 1
                invocation_steps += 1
                metadata = {
                    "method": args.method,
                    "frame": args.frame,
                    "gac_integration": args.gac_integration,
                    "stage": stage_name,
                    "stage_iteration": iteration + 1,
                    "total_steps": total_steps,
                    "seed": args.seed,
                    "workspace_sha256": workspace_hash,
                    "workspace_path": str(Path(args.workspace).resolve()),
                    "domain_randomization": cfg.domain_randomization,
                    "validation_budget": args.iterations_per_stage,
                    "action_bounds": args.action_bounds,
                    "optimizer_beta2": args.optimizer_beta2,
                    "foot_height_offset": args.foot_height_offset,
                    "reward_profile": args.reward_profile,
                    "reward_overrides": reward_overrides(args.reward_profile),
                    "command_profile": args.command_profile,
                    "command_profile_definition": command_profile_definition(args.command_profile),
                    "curriculum_profile": args.curriculum_profile,
                    "curriculum_profile_definition": curriculum_profile_definition(args.curriculum_profile),
                    "parameter_iteration": iteration,
                    "effective_stage_parameters": env.parameters.copy(),
                }
                if (iteration + 1) % args.log_interval == 0 or iteration == stage_start:
                    record = {
                        **metadata,
                        **{k: float(v) for k, v in metrics.items()},
                        "mean_step_reward": reward.mean().item(),
                        "mean_episode_length": sum(lengths) / len(lengths) if lengths else 0.0,
                        "mean_episode_return": sum(returns) / len(returns) if returns else 0.0,
                        "steps_per_second": invocation_steps / (time.monotonic() - start_time),
                        "replay_gib": replay.bytes / 2**30,
                        "gpu_allocated_gib": torch.cuda.memory_allocated() / 2**30,
                        "elapsed_seconds": time.monotonic() - start_time,
                    }
                    state = env.last_reward_state
                    categories = command_categories(state["command"])
                    record["command_category_fractions"] = {
                        name: (categories == index).float().mean().item() for index, name in enumerate(CATEGORIES)
                    }
                    moving = state["command"][:, :2].norm(dim=-1) > 0.1
                    if moving.any():
                        direction = state["command"][moving, :2]
                        direction = direction / direction.norm(dim=-1, keepdim=True)
                        record.update(
                            moving_velocity_along_command=(state["velocity"][moving, :2] * direction)
                            .sum(-1)
                            .mean()
                            .item(),
                            moving_velocity_error=(state["velocity"][moving, :2] - state["command"][moving, :2])
                            .norm(dim=-1)
                            .mean()
                            .item(),
                            moving_foot_airborne_fraction=(state["foot_force"][moving] < 5).float().mean().item(),
                            moving_foot_height_max=state["foot_height"][moving].max().item(),
                        )
                    if not all(torch.isfinite(v).all() for v in metrics.values()):
                        raise FloatingPointError("Nonfinite learning loss; see last checkpoint")
                    metrics_file.write(json.dumps(record) + "\n")
                    print(json.dumps(record), flush=True)
                    status.update(state="training", **record)
                    (run / "status.json").write_text(json.dumps(status, indent=2))
                if (iteration + 1) % args.save_interval == 0:
                    agent.save(run / "latest.pt", metadata)
                    if args.keep_checkpoints:
                        numbered = run / f"checkpoint_{stage_name}_{iteration + 1}.pt"
                        temporary = numbered.with_suffix(".tmp")
                        shutil.copy2(run / "latest.pt", temporary)
                        temporary.replace(numbered)
                if stopping or (run / "STOP").exists():
                    stopping = True
                    break
                # Evaluation is a running window of completed training episodes.
                # The original supplement does not specify evaluation frequency.
                sustained = sustained + 1 if lengths and sum(lengths) / len(lengths) >= 990 else 0
                if (
                    not args.disable_early_stopping
                    and stage.early_patience
                    and iteration + 1 >= stage.early_minimum
                    and sustained >= stage.early_patience
                ):
                    break
            agent.save(run / "latest.pt", metadata)
            agent.save(run / f"stage_{stage_name}.pt", metadata)
            agent.export(run / "policy.ts")
            if stopping:
                break
            # Explicitly clear stage replay; learning state and normalizers carry.
            del replay
        metrics_file.close()
        status.update(
            state="stopped" if stopping else "completed", **metadata, elapsed_seconds=time.monotonic() - start_time
        )
        code = 0
    except Exception:
        import traceback

        status.update(state="failed", error=traceback.format_exc())
        print(status["error"], flush=True)
        if agent is not None and metadata:
            agent.save(run / "recovery.pt", metadata)
    finally:
        (run / "status.json").write_text(json.dumps(status, indent=2))
        if env is not None:
            env.close()
        app.close(exit_code=code)


if __name__ == "__main__":
    main()
