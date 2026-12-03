"""Published six-stage schedule. Unknown command-generator choices are explicit."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Stage:
    name: str
    iterations: int
    velocity: tuple[float, float, float]
    position_sigma: float
    rotation_sigma: float
    height: tuple[float, float]
    initial_scale: tuple[float, float]
    stand_probability: float
    turn_probability: float
    trajectory: bool
    bound_weight: float
    position_l1: float = 0.0
    velocity_sigma: float = 0.25
    rotation_weight: float = 2.5
    residual_weight: float = -0.10
    pose_weight: float = -0.5
    arm_velocity_weight: float = -0.0125
    twist_weight: float = 0.0
    early_minimum: int = 0
    early_patience: int = 0

    def parameters(self, iteration: int = 0, method: str = "resgac") -> dict:
        result = asdict(self)
        if self.name == "D":
            fraction = iteration / self.iterations

            def ramp(a, b, start, end):
                return a + (b - a) * min(1.0, max(0.0, (fraction - start) / (end - start)))

            result.update(
                position_sigma=ramp(0.005, 0.001, 0.2, 0.7),
                rotation_sigma=ramp(0.10, 0.02, 0.2, 0.7),
                velocity_sigma=ramp(0.25, 0.10, 0.2, 0.8),
                residual_weight=ramp(-0.10, -0.05, 0.0, 0.5),
            )
        if method == "e2e":
            result["residual_weight"] = -0.5
            if self.name in "DEF":
                result["velocity"] = (1.0, 1.0, 1.0)
            if self.name in "DEF":
                result.update(position_sigma=0.005, position_l1=0.0, rotation_sigma=0.10)
        return result


STAGES = {
    "A": Stage(
        "A",
        10000,
        (0.0, 0.0, 0.0),
        0.02,
        0.20,
        (0.73, 0.73),
        (0.9, 1.1),
        1.0,
        0.0,
        False,
        0.0,
        early_minimum=5000,
        early_patience=1000,
    ),
    "B": Stage(
        "B",
        10000,
        (0.0, 0.0, 0.0),
        0.01,
        0.10,
        (0.68, 0.78),
        (0.85, 1.15),
        1.0,
        0.0,
        True,
        0.3,
        early_minimum=5000,
        early_patience=2000,
    ),
    "C": Stage(
        "C",
        20000,
        (0.3, 0.3, 0.5),
        0.02,
        0.10,
        (0.68, 0.78),
        (0.85, 1.15),
        0.3,
        0.05,
        False,
        0.0,
        early_minimum=10000,
        early_patience=2000,
    ),
    "D": Stage(
        "D",
        50000,
        (0.7, 0.7, 0.7),
        0.005,
        0.10,
        (0.55, 0.80),
        (0.7, 1.3),
        0.2,
        0.05,
        True,
        0.7,
        pose_weight=-1.0,
        arm_velocity_weight=-0.02,
        twist_weight=-0.02,
    ),
    "E": Stage(
        "E",
        60000,
        (0.7, 0.7, 0.7),
        0.001,
        0.02,
        (0.55, 0.80),
        (0.7, 1.3),
        0.2,
        0.10,
        True,
        0.7,
        position_l1=0.01,
        velocity_sigma=0.10,
        rotation_weight=3.0,
        residual_weight=-0.05,
        pose_weight=-1.0,
        arm_velocity_weight=-0.05,
        twist_weight=-0.05,
    ),
    "F": Stage(
        "F",
        60000,
        (0.7, 0.7, 0.7),
        0.001,
        0.02,
        (0.55, 0.80),
        (0.7, 1.3),
        0.2,
        0.10,
        True,
        0.7,
        position_l1=0.01,
        velocity_sigma=0.10,
        rotation_weight=3.0,
        residual_weight=-0.05,
        pose_weight=-1.0,
        arm_velocity_weight=-0.05,
        twist_weight=-0.05,
    ),
}
