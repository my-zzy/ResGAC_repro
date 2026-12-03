"""Fixed robustness envelopes and compatible-controller checkpoint checks."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class RobustnessProfile:
    mass: tuple = (1.0, 1.0)
    friction: tuple = (1.0, 1.0)
    gains: tuple = (1.0, 1.0)
    initial_joint_rad: float = 0.0
    initial_xy_m: float = 0.0
    initial_tilt_rad: float = 0.0
    initial_yaw_rad: float = 0.0
    push_velocity_m_s: float = 0.0
    torque_fraction: float = 0.0
    observation_noise: bool = False


PROFILES = {
    "nominal": RobustnessProfile(),
    "initial": RobustnessProfile(
        initial_joint_rad=0.015, initial_xy_m=0.02, initial_tilt_rad=0.015, initial_yaw_rad=0.05
    ),
    "mass": RobustnessProfile(mass=(0.95, 1.05)),
    "friction": RobustnessProfile(friction=(0.7, 1.2)),
    "gains": RobustnessProfile(gains=(0.95, 1.05)),
    "push": RobustnessProfile(push_velocity_m_s=0.15),
    "mild": RobustnessProfile(
        mass=(0.95, 1.05),
        friction=(0.7, 1.2),
        gains=(0.95, 1.05),
        initial_joint_rad=0.015,
        initial_xy_m=0.02,
        initial_tilt_rad=0.015,
        initial_yaw_rad=0.05,
        push_velocity_m_s=0.15,
        torque_fraction=0.005,
        observation_noise=True,
    ),
    "stress": RobustnessProfile(
        mass=(0.9, 1.1),
        friction=(0.5, 1.3),
        gains=(0.9, 1.1),
        initial_joint_rad=0.03,
        initial_xy_m=0.04,
        initial_tilt_rad=0.03,
        initial_yaw_rad=0.1,
        push_velocity_m_s=0.3,
        torque_fraction=0.01,
        observation_noise=True,
    ),
}


def profile_dict(name):
    return asdict(PROFILES[name])


def compatible_control(saved, current):
    """Allow deliberate evaluation-envelope changes, never an action/clock change."""
    keys = ("walker_sha256", "residual_scale_rad", "frame", "gac_integration", "control_dt", "physics_dt")
    return all(saved.get(key) == current.get(key) for key in keys)
