"""Run ScaleBFM whole-body mode on a 50 Hz G1 dance reference and save the measured poses."""

import argparse
import hashlib
import os
import sys
from pathlib import Path

import hydra
import mujoco
import numpy as np
import torch
from hydra.utils import instantiate
from scipy.spatial.transform import Rotation


def repeat_reference(source, dest, passes, centered):
    """Join passes in the standing section, keeping the feet near their landing marks."""
    with np.load(source) as motion:
        first = dict(motion)
    pos = first["body_pos_w"]
    offset = pos[-1, 0, :2] - pos[0, 0, :2]
    if centered:
        # Spread the small net reference translation across the entire phrase.
        pos[:, :, :2] -= np.linspace(0, 1, len(pos))[:, None, None] * offset
        first["body_lin_vel_w"][:, :, :2] -= offset * float(first["fps"]) / (len(pos) - 1)
        offset = np.zeros(2)
    second = {key: value.copy() for key, value in first.items() if key != "fps"}
    second["body_pos_w"][:, :, :2] += offset
    # Keep the first pass intact. Fade the small remaining end/start posture
    # difference over the first half second of the second pass.
    count = min(len(pos), round(float(first["fps"]) * 0.5))
    u = np.linspace(0, 1, count)
    weight = 1 - u**3 * (10 - 15 * u + 6 * u**2)
    for key in ("joint_pos", "body_pos_w"):
        gap = first[key][-1] - second[key][0]
        second[key][:count] += weight.reshape((-1,) + (1,) * gap.ndim) * gap
    q = second["body_quat_w"]
    initial = Rotation.from_quat(q[0][:, [1, 2, 3, 0]])
    final = Rotation.from_quat(q[-1][:, [1, 2, 3, 0]])
    delta = (final * initial.inv()).as_rotvec()
    for i, w in enumerate(weight):
        ori = Rotation.from_rotvec(w * delta) * Rotation.from_quat(q[i][:, [1, 2, 3, 0]])
        q[i] = ori.as_quat()[:, [3, 0, 1, 2]]
    fps = float(first["fps"])
    for key, velocity in (("joint_pos", "joint_vel"), ("body_pos_w", "body_lin_vel_w")):
        second[velocity][:count] = np.gradient(second[key][: count + 1], axis=0)[:count] * fps
    rotations = [Rotation.from_quat(row[:, [1, 2, 3, 0]]) for row in q[: count + 1]]
    for i in range(count):
        second["body_ang_vel_w"][i] = (rotations[i + 1] * rotations[i].inv()).as_rotvec() * fps
    repeats = {k: [first[k]] for k in second}
    for i in range(passes - 1):
        for k, value in second.items():
            block = value.copy()
            if k == "body_pos_w":
                block[:, :, :2] += i * offset
            repeats[k].append(block)
    np.savez_compressed(dest, fps=first["fps"], **{k: np.concatenate(v) for k, v in repeats.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge", type=Path, default=Path.home() / "ScaleBFM/ScaleBridge")
    parser.add_argument("--reference", type=Path, default=Path("outputs/dance_film/choreography.npz"))
    parser.add_argument("--out", type=Path, default=Path("outputs/dance_film/dancer.npz"))
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument(
        "--center-stage", action="store_true", help="Track the dance's stage position using the simulated pelvis."
    )
    args = parser.parse_args()
    bridge, source, out = (item.resolve() for item in (args.bridge, args.reference, args.out))
    out.parent.mkdir(exist_ok=True, parents=True)
    if args.passes < 1:
        parser.error("--passes must be positive")
    if args.passes > 1:
        repeated = out.with_name(
            "choreography_twice.npz" if args.passes == 2 else f"choreography_{args.passes}_passes.npz"
        )
        if repeated == source:
            parser.error("--reference must point to the single-pass choreography")
        repeat_reference(source, repeated, args.passes, args.center_stage)
        source = repeated
    sys.path[:0] = [str(bridge / "scalebridge"), str(bridge)]
    os.chdir(bridge)
    with hydra.initialize_config_dir(version_base=None, config_dir=str(bridge / "scalebridge/config")):
        cfg = hydra.compose(
            config_name="base",
            overrides=[
                "simulator.config.headless=True",
                "+env.config.rsi=True",
                "agent.config.control_mode=7",
                f"env.config.reference_forcing={not args.center_stage}",
                f"env.config.motion_path={source}",
            ],
        )
    policy = instantiate(cfg.agent)
    env = instantiate(cfg.env, metadata_dict=policy.get_meta_data())
    sim = env.simulator
    obs = env.reset()
    poses = []
    try:
        for _ in range(env.motion_len):
            with torch.inference_mode():
                policy.before_step(obs)
                target, action = policy.get_action(obs)
                obs = env.step(target, action)
                policy.after_step(obs, action)
            poses.append(sim.mujoco_data.qpos.copy())
        names = [
            mujoco.mj_id2name(sim.mujoco_model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, sim.mujoco_model.njnt)
        ]
    finally:
        sim.close()
    poses = np.stack(poses)
    # One fixed rigid transform places this take at the stage center facing the photographer.
    ori = Rotation.from_quat(poses[:, [4, 5, 6, 3]])
    yaw = np.arctan2(ori.as_matrix()[0, 1, 0], ori.as_matrix()[0, 0, 0])
    stage = Rotation.from_euler("z", np.pi - yaw)
    poses[:, :3] = stage.apply(poses[:, :3])
    poses[:, :2] -= (poses[:, :2].min(0) + poses[:, :2].max(0)) / 2
    poses[:, 3:7] = (stage * ori).as_quat()[:, [3, 0, 1, 2]]
    assert np.isfinite(poses).all() and poses[:, 2].min() > 0.5
    np.savez_compressed(
        out,
        qpos=poses,
        joints=names,
        dt=env.dt,
        checkpoint_sha256=hashlib.sha256(Path(cfg.agent.config.checkpoint).read_bytes()).hexdigest(),
    )
    print(f"Saved {len(poses)} ScaleBFM steps to {out}", flush=True)


if __name__ == "__main__":
    main()
