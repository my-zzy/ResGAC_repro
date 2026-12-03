import torch

from resgac.controllers.se3 import so3_exp
from resgac.tasks.foot_geometry import foot_point


def test_new_training_defaults_do_not_change_legacy_resume_contract():
    from resgac.runtime import training_action_contract

    assert training_action_contract() == ("joint_range", 0.037)
    assert training_action_contract(resume_metadata={"stage": "C"}) == ("unit", 0.0)
    metadata = {"action_bounds": "joint_range", "foot_height_offset": 0.037}
    assert training_action_contract(resume_metadata=metadata) == ("joint_range", 0.037)
    assert training_action_contract("unit", 0.0, metadata) == ("unit", 0.0)


def test_foot_point_height_and_rotational_velocity():
    position = torch.tensor([[0.0, 0.0, 0.037]])
    rotation = torch.eye(3)[None]
    linear = torch.zeros(1, 3)
    omega = torch.tensor([[0.0, 2.0, 0.0]])
    point, velocity = foot_point(position, rotation, linear, omega, 0.037)
    torch.testing.assert_close(point, torch.zeros_like(point))
    torch.testing.assert_close(velocity, torch.tensor([[-0.074, 0.0, 0.0]]))
    rotation = so3_exp(torch.tensor([[0.0, 0.5, 0.0]]))
    point, velocity = foot_point(position, rotation, linear, omega, 0.037)
    dt = 1e-4
    next_rotation = so3_exp(omega * dt) @ rotation
    next_point, _ = foot_point(position, next_rotation, linear, omega, 0.037)
    torch.testing.assert_close((next_point - point) / dt, velocity, atol=2e-5, rtol=1e-3)
    assert point[0, 2] > 0  # Rotation changes vertical offset; a constant subtraction is wrong.
