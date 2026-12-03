"""Asymmetric residual whole-body G1 task, 50 Hz, with terminal-state replay data."""

from dataclasses import replace
from pathlib import Path

import torch

from resgac.assets.joints import FOOT_BODIES
from resgac.controllers.gac import GACConfig, GeometricAdmittanceController, compose_actions
from resgac.controllers.se3 import pose_error, pose_features, quat_xyzw_to_matrix
from resgac.tasks.commands import Commands
from resgac.tasks.curriculum import STAGES
from resgac.tasks.curriculum_profiles import stage_parameters
from resgac.tasks.foot_geometry import foot_point
from resgac.tasks.observations import action_size, observation_size, pack_observations
from resgac.tasks.rewards import compute_rewards, swing_height

from .base_env import G1BaseEnv
from .tracking_env_cfg import TrackingEnvCfg


class TrackingEnv(G1BaseEnv):
    cfg: TrackingEnvCfg

    def __init__(self, cfg: TrackingEnvCfg, **kwargs):
        cfg.observation_space = observation_size(cfg.method)
        cfg.state_space = observation_size(cfg.method, critic=True)
        cfg.action_space = action_size(cfg.method)
        # A shared plane cannot have per-environment material coefficients.
        # Randomize robot contact materials instead and multiply by plane mu=1.
        cfg.sim.physics_material.friction_combine_mode = "multiply"
        if not cfg.domain_randomization:
            cfg.events = None
        super().__init__(cfg, **kwargs)
        if cfg.action_bounds not in ("unit", "joint_range"):
            raise ValueError("Unknown action-bound contract")
        if not 0 <= cfg.foot_height_offset <= 0.1:
            raise ValueError("Foot point offset must be in [0, 0.1] meters")
        self.action_bounds = torch.ones(29, device=self.device)
        if cfg.action_bounds == "joint_range":
            ids = self.action_joint_ids[:15]
            default = self.robot.data.default_joint_pos.torch[0, ids]
            limits = self.robot.data.joint_pos_limits.torch[0, ids]
            self.action_bounds[:15] = (limits - default[:, None]).abs().amax(-1) / 0.25
        if cfg.scene.contact_forces.history_length < cfg.decimation:
            raise ValueError("Contact history must cover all control substeps")
        self.foot_ids, _ = self.robot.find_bodies(list(FOOT_BODIES), preserve_order=True)
        self.torso_ids, _ = self.robot.find_bodies("torso_link", preserve_order=True)
        self.controller = GeometricAdmittanceController(GACConfig(dt=self.step_dt, integration=cfg.gac_integration))
        self.stage = STAGES[cfg.stage]
        self.parameters = stage_parameters(
            cfg.stage, cfg.stage_iteration, cfg.method, cfg.reward_profile, cfg.curriculum_profile
        )
        self.world = self.kinematics.capture()
        self.relative = self.world.in_frame(cfg.reference_frame)
        workspace = None
        if cfg.workspace_path and Path(cfg.workspace_path).is_file():
            bank = torch.load(cfg.workspace_path, map_location=self.device, weights_only=True)
            workspace = bank["poses"][cfg.reference_frame]
        self.commands = Commands(
            self.relative.eef_pose_r,
            workspace,
            self.stage,
            dt=self.step_dt,
            gait_period=cfg.gait_period,
            randomize_phase=cfg.domain_randomization,
            command_profile=cfg.command_profile,
        )
        for name in (
            "raw",
            "previous_raw",
            "previous_previous_raw",
            "processed",
            "policy_mean",
            "previous_mean",
            "previous_previous_mean",
            "torque_noise",
        ):
            setattr(self, name, torch.zeros(self.num_envs, 29, device=self.device))
        self.nominal = torch.zeros(self.num_envs, 14, device=self.device)
        self.rfi_scale = torch.ones(self.num_envs, 29, device=self.device)
        self.push_at = torch.zeros(self.num_envs, device=self.device)
        self.episode_return = torch.zeros(self.num_envs, device=self.device)
        self.last_terms = {}
        self._mean_pending = None

    def set_stage(self, name, iteration=0):
        self.stage = STAGES[name]
        self.cfg.stage = name
        self.cfg.stage_iteration = iteration
        self.parameters = stage_parameters(
            name, iteration, self.cfg.method, self.cfg.reward_profile, self.cfg.curriculum_profile
        )

    def set_policy_mean(self, mean):
        """Supply deterministic tanh(mean), separately from exploration samples."""
        self._mean_pending = mean.detach()

    def _refresh(self):
        self.world = self.kinematics.capture()
        self.relative = self._relative_snapshot()
        q = self.robot.data.joint_pos.torch[:, self.action_joint_ids[15:]].reshape(-1, 2, 7)
        rest = self.robot.data.default_joint_pos.torch[:, self.action_joint_ids[15:]].reshape(-1, 2, 7)
        # GAC uses the deployable twist, with base linear velocity excluded.
        self.nominal = self.controller(
            self.relative.eef_pose_r,
            self.commands.desired,
            self.relative.actor_body_twist,
            self.relative.arm_jacobian,
            q,
            rest,
        ).flatten(1)

    def _relative_snapshot(self):
        """Keep undefined heading in already-failed poses from aborting a batch.

        A vertical forward axis necessarily exceeds the tilt termination limit.
        Only those terminal rows hold their last valid heading until auto-reset;
        the strict public geometry API continues to reject undefined headings.
        """
        if self.cfg.reference_frame == "P":
            return self.world.in_frame("P")
        invalid = self.world.pelvis_pose_w[:, :2, 0].square().sum(-1) < 1e-8
        if invalid.any():
            pose = self.world.pelvis_pose_w.clone()
            pose[invalid, :3, :3] = self.relative.reference.pose_w[invalid, :3, :3]
            return replace(self.world, pelvis_pose_w=pose).in_frame(self.cfg.reference_frame)
        return self.world.in_frame(self.cfg.reference_frame)

    def _pre_physics_step(self, actions):
        if actions.shape != (self.num_envs, self.cfg.action_space):
            raise ValueError(f"Wrong action shape {actions.shape}")
        if not torch.isfinite(actions).all():
            raise ValueError("Nonfinite policy action")
        self.previous_previous_raw.copy_(self.previous_raw)
        self.previous_raw.copy_(self.raw)
        self.raw.zero_()
        action_slice = slice(15, 29) if self.cfg.method == "g16_residual" else slice(0, actions.shape[-1])
        self.raw[:, action_slice] = actions.clamp(-self.action_bounds[action_slice], self.action_bounds[action_slice])
        self.previous_previous_mean.copy_(self.previous_mean)
        self.previous_mean.copy_(self.policy_mean)
        if self._mean_pending is None:
            raise RuntimeError("Call set_policy_mean before step, including deterministic evaluation")
        self.policy_mean.zero_()
        self.policy_mean[:, action_slice] = self._mean_pending
        self._mean_pending = None
        self.actions = actions
        default = self.robot.data.default_joint_pos.torch[:, self.action_joint_ids]
        targets, self.processed = self._compose_targets(default)
        self.joint_targets[:, self.action_joint_ids] = targets
        self.torque_noise.zero_()
        self._apply_disturbances()

    def _apply_disturbances(self):
        if self.cfg.domain_randomization:
            self.torque_noise = (
                (2 * torch.rand_like(self.torque_noise) - 1)
                * 0.1
                * self.rfi_scale
                * self.robot.data.joint_effort_limits.torch
            )
            ids = (self.episode_length_buf * self.step_dt >= self.push_at).nonzero().flatten()
            if len(ids):
                velocity = self.robot.data.root_com_vel_w.torch[ids].clone()
                velocity[:, :2] = torch.rand(len(ids), 2, device=self.device) - 0.5
                self.robot.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=ids)
                self.push_at[ids] += 5 + 5 * torch.rand(len(ids), device=self.device)

    def _compose_targets(self, default):
        return compose_actions(self.raw, self.nominal, default, self.cfg.method, self.action_bounds)

    def _apply_action(self):
        super()._apply_action()
        self.robot.set_joint_effort_target_index(target=self.torque_noise)

    def _get_dones(self):
        self.world = self.kinematics.capture()
        self.relative = self._relative_snapshot()
        data = self.robot.data
        gravity = -self.world.pelvis_pose_w[:, 2, :3]
        q, limits = data.joint_pos.torch, data.joint_pos_limits.torch
        failed = (
            (data.root_link_pos_w.torch[:, 2] - self.scene.env_origins[:, 2] < 0.35)
            | (gravity[:, :2].abs() > 0.85).any(-1)
            | ((q < limits[..., 0]) | (q > limits[..., 1])).any(-1)
        )
        return failed, self.episode_length_buf >= self.max_episode_length

    def _get_rewards(self):
        d, ids = self.robot.data, self.action_joint_ids
        rt = self.world.pelvis_pose_w[:, :3, :3].transpose(-1, -2)
        velocity = (rt @ d.root_link_lin_vel_w.torch[..., None]).squeeze(-1)
        omega = (rt @ d.root_link_ang_vel_w.torch[..., None]).squeeze(-1)
        self.commands.update_gait_average(velocity, omega)
        feet = d.body_link_pose_w.torch[:, self.foot_ids]
        foot_rotation = quat_xyzw_to_matrix(feet[..., 3:])
        torso_rotation = quat_xyzw_to_matrix(d.body_link_quat_w.torch[:, self.torso_ids[0]])
        foot_position = feet[..., :3]
        foot_velocity = d.body_link_lin_vel_w.torch[:, self.foot_ids]
        if self.cfg.foot_height_offset:
            foot_position, foot_velocity = foot_point(
                foot_position,
                foot_rotation,
                foot_velocity,
                d.body_link_ang_vel_w.torch[:, self.foot_ids],
                self.cfg.foot_height_offset,
            )
        foot_height = foot_position[..., 2] - self.scene.env_origins[:, None, 2]
        delta = feet[:, 0, :3] - feet[:, 1, :3]
        heading = torch.atan2(self.world.pelvis_pose_w[:, 1, 0], self.world.pelvis_pose_w[:, 0, 0])
        history = self.contacts.data.net_forces_w_history
        if hasattr(history, "torch"):
            history = history.torch
        forces = history[:, :, self.foot_sensor_ids, 2]
        moving = self.commands.velocity.norm(dim=-1) > 0.03
        state = {
            "error": pose_error(self.relative.eef_pose_r, self.commands.desired),
            "command": self.commands.velocity,
            "velocity": velocity,
            "omega": omega,
            "gait_penalty_average": self.commands.penalty_average,
            "raw": self.raw,
            "previous_raw": self.previous_raw,
            "processed": self.processed,
            "mean": self.policy_mean,
            "previous_mean": self.previous_mean,
            "previous_previous_mean": self.previous_previous_mean,
            "q": d.joint_pos.torch[:, ids],
            "qd": d.joint_vel.torch[:, ids],
            "default_q": d.default_joint_pos.torch[:, ids],
            "soft_limits": d.soft_joint_pos_limits.torch[:, ids],
            "gravity": -self.world.pelvis_pose_w[:, 2, :3],
            "torso_gravity": -torso_rotation[:, 2, :],
            "foot_gravity": -foot_rotation[..., 2, :],
            "foot_separation_lateral": heading.cos() * delta[:, 1] - heading.sin() * delta[:, 0],
            "foot_height": foot_height,
            "foot_reference": moving[:, None] * swing_height(self.commands.phase),
            "foot_force": forces[:, 0],
            "foot_peak_force": forces.amax(1),
            "foot_vertical_velocity": foot_velocity[..., 2],
            "height_error": d.root_link_pos_w.torch[:, 2] - self.scene.env_origins[:, 2] - self.commands.height[:, 0],
            "twist": self.relative.body_twist,
            "failed": self.reset_terminated,
        }
        self.last_terms = self._reward_terms(state)
        self.last_reward_state = state
        self.extras["tracking"] = {
            "error": state["error"].clone(),
            "eef_world": self.world.eef_pose_w.clone(),
            "pelvis_world": self.world.pelvis_pose_w.clone(),
            "desired_world": self.relative.reference.pose_w[:, None] @ self.commands.desired,
        }
        reward = torch.stack(list(self.last_terms.values())).sum(0) * self.step_dt
        self.episode_return += reward
        self.extras["completed_lengths"] = self.episode_length_buf[self.reset_buf].clone()
        self.extras["completed_returns"] = self.episode_return[self.reset_buf].clone()
        # Advance commands before producing next-state observations. Preserve the
        # pre-reset terminal observation, especially for timeout bootstrapping.
        self.commands.advance(self.parameters)
        self._refresh()
        self.extras["terminal_observation"] = self._observations()
        return reward

    def _reward_terms(self, state):
        return compute_rewards(state, self.parameters, self.cfg.method)

    def _observations(self):
        d, ids, c = self.robot.data, self.action_joint_ids, self.commands
        error = pose_error(self.relative.eef_pose_r, c.desired)
        rt = self.world.pelvis_pose_w[:, :3, :3].transpose(-1, -2)
        height_error = d.root_link_pos_w.torch[:, 2:3] - self.scene.env_origins[:, 2:3] - c.height
        values = {
            "command_pose": pose_features(c.desired).flatten(1),
            "command_xy": c.velocity[:, :2],
            "command_yaw": c.velocity[:, 2:3],
            "command_height": c.height,
            "error_pose": pose_features(error).flatten(1),
            "error_position_tanh": torch.tanh(100 * error[..., :3, 3]).flatten(1),
            "nominal": (self.nominal - d.default_joint_pos.torch[:, ids[15:]]) / 0.25,
            "twist": self.relative.actor_body_twist.flatten(1),
            "joint_offset": (d.joint_pos.torch - d.default_joint_pos.torch)[:, ids],
            "joint_velocity": d.joint_vel.torch[:, ids],
            "gravity": -self.world.pelvis_pose_w[:, 2, :3],
            "angular_velocity": (rt @ d.root_link_ang_vel_w.torch[..., None]).squeeze(-1),
            "last_action": self.processed,
            "previous_action": self.previous_raw,
            "sin_phase": c.phase.sin(),
            "cos_phase": c.phase.cos(),
            "linear_velocity": (rt @ d.root_link_lin_vel_w.torch[..., None]).squeeze(-1),
            "height_error": height_error,
            "full_twist": self.relative.body_twist.flatten(1),
            "gait_average": c.gait_state,
        }
        return pack_observations(values, self.cfg.method, self.cfg.observation_noise)

    def _get_observations(self):
        self._refresh()
        return self._observations()

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        super()._reset_idx(env_ids)
        p = self.parameters
        q = self.robot.data.default_joint_pos.torch[env_ids].clone()
        if self.cfg.domain_randomization:
            q *= p["initial_scale"][0] + torch.rand_like(q) * (p["initial_scale"][1] - p["initial_scale"][0])
        limits = self.robot.data.soft_joint_pos_limits.torch[env_ids]
        q.clamp_(min=limits[..., 0], max=limits[..., 1])
        self.robot.write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q), env_ids=env_ids)
        self.joint_targets[env_ids] = q
        self.robot.set_joint_position_target_index(target=q, env_ids=env_ids)
        for name in (
            "raw",
            "previous_raw",
            "previous_previous_raw",
            "processed",
            "policy_mean",
            "previous_mean",
            "previous_previous_mean",
            "torque_noise",
        ):
            getattr(self, name)[env_ids] = 0
        self.episode_return[env_ids] = 0
        self.rfi_scale[env_ids] = 0.5 + torch.rand(len(env_ids), 29, device=self.device)
        self.push_at[env_ids] = 5 + 5 * torch.rand(len(env_ids), device=self.device)
        self.commands.reset(env_ids, p)
