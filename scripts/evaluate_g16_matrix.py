#!/usr/bin/env python3
"""Batch holding/sweep/infinity trials in one scene, with paired controller modes."""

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
    p.add_argument(
        "--profile",
        default="nominal",
        choices=["nominal", "initial", "mass", "friction", "gains", "push", "mild", "stress"],
    )
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=104729)
    p.add_argument("--command-scale", type=float, default=1.0)
    p.add_argument("--speed-scale", type=float, default=1.0)
    p.add_argument("--amplitude-scale", type=float, default=1.0)
    p.add_argument("--save-traces", action="store_true")
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if args.repeats < 1 or args.seconds <= 1 or min(args.command_scale, args.speed_scale, args.amplitude_scale) <= 0:
        p.error("Invalid duration, repeats, or scales")
    app = AppLauncher(args).app
    env = None
    report = {"state": "initializing", "arguments": vars(args), "results": {}, "paper_results_reproduced": False}
    code = 1
    try:
        import torch

        from resgac.controllers.se3 import so3_exp, so3_log
        from resgac.envs.g16_residual_env import G16ResidualEnv, G16ResidualEnvCfg
        from resgac.learning.fast_sac import FastSAC, SACConfig
        from resgac.tasks.evaluation import trajectory
        from resgac.tasks.g16_metrics import summarize_trials
        from resgac.tasks.g16_residual import compare_results
        from resgac.tasks.g16_robustness import compatible_control

        torch.set_num_threads(4)
        cp = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        metadata = cp["metadata"]
        if metadata["method"] != "g16_residual":
            raise ValueError("Expected arm residual checkpoint")
        names = ("holding", "sweep", "infinity")
        n = 6 * args.repeats
        cfg = G16ResidualEnvCfg()
        cfg.scene.num_envs = n * len(names)
        cfg.scene.env_spacing = 8.0
        cfg.sim.device = args.device
        cfg.seed = args.seed
        cfg.robustness_profile = args.profile
        cfg.residual_scale = metadata["contract"]["residual_scale_rad"]
        cfg.gac_integration = metadata["contract"]["gac_integration"]
        cfg.episode_length_s = args.seconds + 10
        env = G16ResidualEnv(cfg)
        if not compatible_control(metadata["contract"], env.contract()):
            raise ValueError("Controller contract mismatch")
        sc = SACConfig(**cp["config"])
        sc.compile = sc.mixed_precision = False
        agent = FastSAC(sc, env.device)
        agent.load(args.checkpoint, optimizers=False)
        env.commands.fixed.copy_(torch.tensor(metadata["rest_pose"], device=env.device)[None])
        choices = [[0, 0, 0], [0.3, 0, 0], [-0.3, 0, 0], [0, 0.3, 0], [0, -0.3, 0], [0, 0, 0.3]] * args.repeats
        command = torch.tensor(choices * len(names), dtype=torch.float32, device=env.device) * args.command_scale
        command_list = command[:n].cpu().tolist()
        zeros = torch.zeros(env.num_envs, 14, device=env.device)
        steps = round(args.seconds / env.step_dt)
        traces = {}
        for mode in ("nominal", "residual"):
            env.reset(seed=args.seed)
            report.setdefault("domain_realization", {})[mode] = env.domain_snapshot()
            env.commands.enabled = False
            active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
            survival = torch.zeros(env.num_envs, device=env.device)
            pushes = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
            trace = {k: [] for k in ("error", "mask", "pelvis_world", "foot_z", "foot_contact", "arm_residual")}
            for tick in range(-50, steps):
                env.calibrating = tick < 0
                env.commands.velocity.copy_(torch.zeros_like(command) if tick < 0 else command)
                if tick == 0:
                    rest = env.relative.eef_pose_r.clone()
                if tick >= 0:
                    for index, name in enumerate(names):
                        sl = slice(index * n, (index + 1) * n)
                        desired = trajectory(name, tick * env.step_dt * args.speed_scale, rest[sl])
                        desired[..., :3, 3] = rest[sl, ..., :3, 3] + args.amplitude_scale * (
                            desired[..., :3, 3] - rest[sl, ..., :3, 3]
                        )
                        rv = so3_log(rest[sl, ..., :3, :3].transpose(-1, -2) @ desired[..., :3, :3])
                        desired[..., :3, :3] = rest[sl, ..., :3, :3] @ so3_exp(args.amplitude_scale * rv)
                        env.commands.desired[sl] = desired
                obs = env._get_observations()
                with torch.no_grad():
                    action, mean = (
                        agent.act(obs["policy"], deterministic=True)
                        if mode == "residual" and tick >= 0
                        else (zeros, zeros)
                    )
                    env.set_policy_mean(mean)
                    _, _, failed, timeout, extras = env.step(action)
                active &= ~(failed | timeout)
                if tick < 0:
                    if not active.all():
                        raise RuntimeError("Standing calibration failed")
                    continue
                survival += active
                pushes = torch.maximum(pushes, env.push_count)
                contact = env.contacts.data.net_forces_w
                if hasattr(contact, "torch"):
                    contact = contact.torch
                values = {
                    "error": extras["tracking"]["error"],
                    "mask": active & (tick >= 50),
                    "pelvis_world": extras["tracking"]["pelvis_world"],
                    "foot_z": env.robot.data.body_link_pos_w.torch[:, env.foot_ids, 2]
                    - env.scene.env_origins[:, None, 2],
                    "foot_contact": contact[:, env.foot_sensor_ids, 2] > 5,
                    "arm_residual": action * cfg.residual_scale,
                }
                for key, value in values.items():
                    trace[key].append(value.clone().cpu())
                if tick % 250 == 0:
                    print(
                        json.dumps({"mode": mode, "step": tick, "active": int(active.sum()), "total": env.num_envs}),
                        flush=True,
                    )
            trace = {k: torch.stack(v) for k, v in trace.items()}
            for index, name in enumerate(names):
                sl = slice(index * n, (index + 1) * n)
                part = {k: v[:, sl] for k, v in trace.items()}
                result = summarize_trials(
                    part, command_list, active[sl].cpu(), survival[sl].cpu(), pushes[sl].cpu(), env.step_dt
                )
                report["results"].setdefault(name, {})[mode] = result
                if args.save_traces:
                    traces[f"{name}_{mode}"] = part
                print(
                    json.dumps(
                        {
                            "mode": mode,
                            "task": name,
                            "position_mm": result["position_mm_mean"],
                            "survival": result["survival_fraction"],
                        }
                    ),
                    flush=True,
                )
        report["acceptance"] = {
            name: compare_results(modes["nominal"], modes["residual"]) for name, modes in report["results"].items()
        }
        report.update(
            state="completed",
            pilot_acceptance_passed=all(x["passed"] for x in report["acceptance"].values()),
            checkpoint=str(Path(args.checkpoint).resolve()),
            checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
            checkpoint_metadata=metadata,
            evaluation_contract=env.contract(),
            settle_seconds=1,
            metric_warmup_seconds=1,
            batching="Each trajectory occupies its own environment group; nominal/residual reset with the same evaluation seed",
        )
        if args.save_traces:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            torch.save(traces, Path(args.output).with_suffix(".pt"))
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
