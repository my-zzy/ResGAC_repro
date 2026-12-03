"""Trainable arm residuals with an immutable, recurrent G16 lower controller."""

import torch
from isaaclab.utils import configclass

from resgac.controllers.g16 import JOINTS_29, G16Walker
from resgac.controllers.se3 import matrix_to_quat_xyzw, so3_exp
from resgac.tasks.g16_residual import REWARD_TERMS, G16Commands, compose_g16_targets, parameters
from resgac.tasks.g16_robustness import PROFILES, profile_dict
from resgac.tasks.rewards import compute_rewards

from .g16_env import G16EnvCfg
from .tracking_env import TrackingEnv
from .tracking_env_cfg import TrackingEnvCfg


@configclass
class G16ResidualEnvCfg(TrackingEnvCfg):
    scene = G16EnvCfg().scene
    method = "g16_residual"
    stage = "C"  # Only used by parent construction; this task has its own schedule.
    reference_frame = "H0"
    workspace_path = ""
    gait_period = 0.7
    domain_randomization = False
    observation_noise = False
    events = None
    walker_path = "pretrained/g16/unitree_g1_velocity_e2e.onnx"
    residual_scale = 0.25
    robustness_profile = "nominal"
    peg_fixture_rest_pose = None
    peg_initial_arm_q = None


class G16ResidualEnv(TrackingEnv):
    cfg: G16ResidualEnvCfg

    def __init__(self, cfg, **kwargs):
        if cfg.method != "g16_residual" or cfg.reference_frame != "H0":
            raise ValueError("G16 residual task requires method=g16_residual and frame=H0")
        from .g16_randomization import events_for_profile

        self.profile = PROFILES[cfg.robustness_profile]
        cfg.domain_randomization = cfg.robustness_profile != "nominal"
        cfg.observation_noise = self.profile.observation_noise
        cfg.events = events_for_profile(cfg.robustness_profile) if cfg.domain_randomization else None
        if not 0 < cfg.residual_scale <= 0.75:
            raise ValueError("Residual scale must be in (0, 0.75]")
        cfg.scene.robot.init_state.joint_pos.update(
            {
                ".*_shoulder_pitch_joint": 0.2,
                "left_shoulder_roll_joint": 0.2,
                "right_shoulder_roll_joint": -0.2,
                ".*_elbow_joint": 0.9,
            }
        )
        super().__init__(cfg, **kwargs)
        self.walker = G16Walker(cfg.walker_path, self.num_envs, self.device, self.step_dt)
        self.walker_joint_ids = [self.robot.joint_names.index(n) for n in JOINTS_29]
        self.parameters = parameters()
        self.commands = G16Commands(
            self.relative.eef_pose_r,
            None,
            self.stage,
            dt=self.step_dt,
            gait_period=0.7,
            randomize_phase=False,
        )
        self.calibrating = False
        self.push_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def set_stage(self, name, iteration=0):
        raise ValueError("Frozen G16 uses a separate arm task, not the original A–F curriculum")

    @torch.no_grad()
    def calibrate_rest(self):
        """Measure the settled arm reference once, before training/evaluation."""
        self.reset()
        self.calibrating = True
        self.commands.enabled = False
        zeros = torch.zeros(self.num_envs, 14, device=self.device)
        try:
            for _ in range(50):
                self.commands.velocity.zero_()
                self.set_policy_mean(zeros)
                _, _, failed, timeout, _ = self.step(zeros)
                if (failed | timeout).any():
                    raise RuntimeError("G16 failed during standing calibration")
            # One common reference, independent of environment placement/count.
            self.commands.fixed.copy_(self.relative.eef_pose_r[:1].expand_as(self.commands.fixed))
        finally:
            self.calibrating = False
            self.commands.enabled = True

    def _compose_targets(self, default):
        d = self.robot.data
        world = self.kinematics.capture()
        omega = (world.pelvis_pose_w[:, :3, :3].transpose(-1, -2) @ d.root_link_ang_vel_w.torch[..., None]).squeeze(-1)
        lower = self.walker.step(
            d.root_link_quat_w.torch[:, [3, 0, 1, 2]],
            omega,
            self.commands.velocity,
            d.joint_pos.torch[:, self.walker_joint_ids],
            d.joint_vel.torch[:, self.walker_joint_ids],
        )
        nominal = default[:, 15:] if self.calibrating else self.nominal
        action = torch.zeros_like(self.raw[:, 15:]) if self.calibrating else self.raw[:, 15:]
        return compose_g16_targets(default, lower, nominal, action, self.cfg.residual_scale)

    def _observations(self):
        # Expose the actual next G16 clock; observation queries never advance it.
        phase = 2 * torch.pi * self.walker.state["gait_phase"]
        self.commands.phase = torch.cat((phase, phase + torch.pi), -1)
        standing = self.commands.velocity.norm(dim=-1) <= 0.1
        self.commands.phase[standing] = 0
        return super()._observations()

    def _reward_terms(self, state):
        terms = compute_rewards(state, self.parameters, self.cfg.method)
        return {key: terms[key] for key in REWARD_TERMS}

    def _get_dones(self):
        # Match the verified G16 baseline's height/tilt termination. PhysX may
        # transiently overshoot a joint constraint; the joint-limit reward still
        # penalizes violations, without declaring every numerical overshoot a fall.
        self.world = self.kinematics.capture()
        self.relative = self._relative_snapshot()
        height = self.world.pelvis_pose_w[:, 2, 3] - self.scene.env_origins[:, 2]
        gravity = -self.world.pelvis_pose_w[:, 2, :3]
        failed = (height < 0.35) | (gravity[:, :2].abs() > 0.85).any(-1)
        return failed, self.episode_length_buf >= self.max_episode_length

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self.walker.reset(env_ids)
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
        self.push_count[ids] = 0
        p = self.profile
        if p.initial_joint_rad:
            q = self.robot.data.joint_pos.torch[ids].clone()
            q += (2 * torch.rand_like(q) - 1) * p.initial_joint_rad
            limits = self.robot.data.soft_joint_pos_limits.torch[ids]
            q.clamp_(min=limits[..., 0], max=limits[..., 1])
            self.robot.write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q), env_ids=ids)
            self.joint_targets[ids] = q
            self.robot.set_joint_position_target_index(target=q, env_ids=ids)
        if p.initial_xy_m or p.initial_yaw_rad or p.initial_tilt_rad:
            root = self.robot.data.default_root_pose.torch[ids].clone()
            root[:, :3] += self.scene.env_origins[ids]
            root[:, :2] += (2 * torch.rand(len(ids), 2, device=self.device) - 1) * p.initial_xy_m
            rv = (2 * torch.rand(len(ids), 3, device=self.device) - 1) * root.new_tensor(
                [p.initial_tilt_rad, p.initial_tilt_rad, p.initial_yaw_rad]
            )
            root[:, 3:] = matrix_to_quat_xyzw(so3_exp(rv))
            self.robot.write_root_pose_to_sim_index(root_pose=root, env_ids=ids)

    def _apply_disturbances(self):
        if self.calibrating:
            return
        p = self.profile
        if p.torque_fraction:
            self.torque_noise = (
                (2 * torch.rand_like(self.torque_noise) - 1)
                * p.torque_fraction
                * self.robot.data.joint_effort_limits.torch
            )
        if p.push_velocity_m_s:
            ids = (self.episode_length_buf * self.step_dt >= self.push_at).nonzero().flatten()
            if len(ids):
                velocity = self.robot.data.root_com_vel_w.torch[ids].clone()
                velocity[:, :2] += (2 * torch.rand(len(ids), 2, device=self.device) - 1) * p.push_velocity_m_s
                self.robot.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=ids)
                self.push_at[ids] += 5 + 5 * torch.rand(len(ids), device=self.device)
                self.push_count[ids] += 1

    def contract(self):
        result = {
            "variant": "g16_residual_v1",
            "walker_sha256": self.walker.sha256,
            "residual_scale_rad": self.cfg.residual_scale,
            "frame": self.cfg.reference_frame,
            "gac_integration": self.cfg.gac_integration,
            "control_dt": self.step_dt,
            "physics_dt": self.cfg.sim.dt,
            "reward_terms": list(REWARD_TERMS),
            "parameters": self.parameters,
            "domain_randomization": self.cfg.domain_randomization,
            "observation_noise": self.cfg.observation_noise,
        }
        if self.cfg.robustness_profile != "nominal":
            result.update(
                variant="g16_residual_v2",
                robustness_profile=self.cfg.robustness_profile,
                robustness=profile_dict(self.cfg.robustness_profile),
            )
        return result

    def domain_snapshot(self):
        """Read actual simulator/actuator values to audit that variation is applied."""
        import warp as wp

        mass = wp.to_torch(self.robot.root_view.get_masses())
        material = wp.to_torch(self.robot.root_view.get_material_properties())
        stiffness = torch.cat([a.stiffness for a in self.robot.actuators.values()], dim=-1)
        return {
            "total_mass_kg_range": [mass.sum(-1).min().item(), mass.sum(-1).max().item()],
            "mean_per_link_mass_std_across_envs": mass.std(0, unbiased=False).mean().item(),
            "static_friction_range": [material[..., 0].min().item(), material[..., 0].max().item()],
            "dynamic_friction_range": [material[..., 1].min().item(), material[..., 1].max().item()],
            "mean_per_joint_stiffness_std_across_envs": stiffness.std(0, unbiased=False).mean().item(),
        }
