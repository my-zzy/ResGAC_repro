"""Isaac Lab task and domain-randomization configuration."""

from isaaclab.envs import mdp
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from .base_env_cfg import G1BaseEnvCfg


@configclass
class RandomizationCfg:
    mass = EventTermCfg(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["pelvis", ".*_hip_.*_link", ".*_knee_link"]),
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
        },
    )
    added_base_mass = EventTermCfg(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="pelvis"),
            "mass_distribution_params": (-0.5, 1.5),
            "operation": "add",
        },
    )
    friction = EventTermCfg(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "static_friction_range": (0.5, 1.25),
            "dynamic_friction_range": (0.5, 1.25),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    com = EventTermCfg(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="pelvis"),
            "com_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )
    gains = EventTermCfg(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "stiffness_distribution_params": (0.9, 1.1),
            "damping_distribution_params": (0.9, 1.1),
            "operation": "scale",
        },
    )


@configclass
class TrackingEnvCfg(G1BaseEnvCfg):
    observation_space = 198
    state_space = 219
    stage = "A"
    method = "resgac"
    reference_frame = "H0"
    workspace_path = "outputs/workspace.pt"
    observation_noise = True
    domain_randomization = True
    gait_period = 1.0
    gac_integration = "explicit"
    # Keep old checkpoint behavior unless the corrected interface is requested.
    action_bounds = "unit"
    # Legacy checkpoints used the ankle origin. Upstream G1 contact point: 0.037 m.
    foot_height_offset = 0.0
    reward_profile = "baseline"
    command_profile = "baseline"
    curriculum_profile = "baseline"
    stage_iteration = 0
    events = RandomizationCfg()
