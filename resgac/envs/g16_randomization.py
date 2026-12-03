"""Isaac Lab events restricted to the declared G16 robustness envelope."""

from isaaclab.envs import mdp
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from resgac.tasks.g16_robustness import PROFILES


@configclass
class G16Events:
    mass: EventTermCfg | None = None
    friction: EventTermCfg | None = None
    gains: EventTermCfg | None = None


def events_for_profile(name):
    p = PROFILES[name]
    events = G16Events()
    if p.mass != (1.0, 1.0):
        events.mass = EventTermCfg(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "mass_distribution_params": p.mass,
                "operation": "scale",
            },
        )
    if p.friction != (1.0, 1.0):
        events.friction = EventTermCfg(
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "static_friction_range": p.friction,
                "dynamic_friction_range": p.friction,
                "restitution_range": (0.0, 0.0),
                "num_buckets": 64,
                "make_consistent": True,
            },
        )
    if p.gains != (1.0, 1.0):
        events.gains = EventTermCfg(
            func=mdp.randomize_actuator_gains,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "stiffness_distribution_params": p.gains,
                "damping_distribution_params": p.gains,
                "operation": "scale",
            },
        )
    return events
