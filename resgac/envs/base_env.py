"""Minimal floating-base G1 environment with explicit action mapping and resets."""

from collections.abc import Sequence

import isaaclab.sim as sim_utils
import torch
from isaaclab.envs import DirectRLEnv
from pxr import Gf, UsdGeom, UsdPhysics

from resgac.assets.joints import ACTION_JOINTS, FOOT_BODIES, WRIST_BODIES, resolve_joint_order
from resgac.controllers.isaaclab_kinematics import IsaacLabKinematics
from resgac.envs.base_env_cfg import G1BaseEnvCfg


class G1BaseEnv(DirectRLEnv):
    cfg: G1BaseEnvCfg

    def __init__(self, cfg: G1BaseEnvCfg, **kwargs):
        super().__init__(cfg, **kwargs)
        self.action_joint_ids = resolve_joint_order(self.robot.joint_names)
        self.wrist_body_ids, wrist_names = self.robot.find_bodies(list(WRIST_BODIES), preserve_order=True)
        if tuple(wrist_names) != WRIST_BODIES:
            raise ValueError(f"Unexpected wrist bodies: {wrist_names}")
        self.foot_sensor_ids, foot_names = self.contacts.find_bodies(list(FOOT_BODIES), preserve_order=True)
        if tuple(foot_names) != FOOT_BODIES:
            raise ValueError(f"Unexpected foot contact bodies: {foot_names}")
        if self.robot.is_fixed_base or self.robot.num_base_dofs != 6:
            raise ValueError("ResGAC requires a floating-base G1")
        self.joint_targets = self.robot.data.default_joint_pos.torch.clone()
        self.reset_counts = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.kinematics = IsaacLabKinematics(self.robot, ground_height=self.scene.env_origins[:, 2])

    def _setup_scene(self):
        self.robot = self.scene["robot"]
        self.contacts = self.scene["contact_forces"]
        # A local flat collision mesh avoids beta2's obsolete ground-USD prim paths.
        # It also avoids any dependency on AGILE's terrain monkey patches.
        half_size = max(100.0, self.cfg.scene.env_spacing * self.cfg.scene.num_envs**0.5)
        ground = UsdGeom.Mesh.Define(self.sim.stage, "/World/ground")
        ground.CreatePointsAttr(
            [
                Gf.Vec3f(-half_size, -half_size, 0),
                Gf.Vec3f(half_size, -half_size, 0),
                Gf.Vec3f(half_size, half_size, 0),
                Gf.Vec3f(-half_size, half_size, 0),
            ]
        )
        ground.CreateFaceVertexCountsAttr([4])
        ground.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        ground.CreateSubdivisionSchemeAttr("none")
        ground.CreateDisplayColorAttr([Gf.Vec3f(0.25, 0.28, 0.30)])
        UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
        material_path = "/World/groundMaterial"
        material = self.cfg.sim.physics_material
        material.func(material_path, material)
        sim_utils.bind_physics_material("/World/ground", material_path)
        self.scene.filter_collisions(global_prim_paths=["/World/ground"])

    def _pre_physics_step(self, actions: torch.Tensor):
        if actions.shape != (self.num_envs, len(ACTION_JOINTS)):
            raise ValueError(f"Expected {(self.num_envs, len(ACTION_JOINTS))} actions, got {actions.shape}")
        if not torch.isfinite(actions).all():
            raise ValueError("Actions must be finite")
        self.actions = actions.clamp(-1.0, 1.0)
        ids = self.action_joint_ids
        self.joint_targets[:, ids] = (
            self.robot.data.default_joint_pos.torch[:, ids] + self.cfg.action_scale * self.actions
        )
        limits = self.robot.data.soft_joint_pos_limits.torch
        self.joint_targets.clamp_(min=limits[..., 0], max=limits[..., 1])

    def _apply_action(self):
        self.robot.set_joint_position_target_index(target=self.joint_targets)

    def _get_observations(self) -> dict[str, torch.Tensor]:
        ids = self.action_joint_ids
        data = self.robot.data
        return {
            "policy": torch.cat(
                ((data.joint_pos.torch - data.default_joint_pos.torch)[:, ids], data.joint_vel.torch[:, ids]), dim=-1
            )
        }

    def _get_rewards(self) -> torch.Tensor:
        # No learning objective until the paper's reward terms are implemented.
        return torch.zeros(self.num_envs, device=self.device)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        height = self.robot.data.root_link_pos_w.torch[:, 2] - self.scene.env_origins[:, 2]
        failed = height < 0.35
        timeout = self.episode_length_buf >= self.max_episode_length
        return failed, timeout

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        super()._reset_idx(env_ids)
        root = self.robot.data.default_root_pose.torch[env_ids].clone()
        root[:, :3] += self.scene.env_origins[env_ids]
        q = self.robot.data.default_joint_pos.torch[env_ids].clone()
        qd = self.robot.data.default_joint_vel.torch[env_ids].clone()
        self.robot.write_root_pose_to_sim_index(root_pose=root, env_ids=env_ids)
        self.robot.write_root_velocity_to_sim_index(
            root_velocity=self.robot.data.default_root_vel.torch[env_ids].clone(), env_ids=env_ids
        )
        self.robot.write_joint_state_to_sim_index(position=q, velocity=qd, env_ids=env_ids)
        self.joint_targets[env_ids] = q
        self.robot.set_joint_position_target_index(target=q, env_ids=env_ids)
        self.actions[env_ids] = 0
        self.reset_counts[env_ids] += 1
