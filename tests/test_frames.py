"""Finite differences and invariances that can fail independently of implementation."""

import pytest
import torch

from resgac.controllers.frames import reference_frame
from resgac.controllers.relative_kinematics import (
    relative_body_jacobian,
    relative_body_twist,
    root_com_to_link_columns,
    tool_kinematics,
)
from resgac.controllers.se3 import inverse, make_transform, skew, so3_exp, vee

DTYPE = torch.float64


def root_fixture():
    rotation = so3_exp(torch.tensor([[0.4, -0.5, 0.8], [-0.3, 0.2, -1.4]], dtype=DTYPE))
    position = torch.tensor([[1.0, 2.0, 0.8], [-1.0, 0.3, 1.1]], dtype=DTYPE)
    pose = make_transform(rotation, position)
    return pose, torch.eye(6, dtype=DTYPE).expand(2, 6, 6)


@pytest.mark.parametrize("frame", ["P", "H", "H0"])
def test_reference_jacobian_matches_all_six_base_finite_differences(frame):
    pose, jac = root_fixture()
    result = reference_frame(pose, jac, frame, ground_height=0.15)
    epsilon = 1e-6
    columns = []
    for column in range(6):
        plus, minus = pose.clone(), pose.clone()
        if column < 3:
            plus[:, column, 3] += epsilon
            minus[:, column, 3] -= epsilon
        else:
            axis = torch.eye(3, dtype=DTYPE)[column - 3]
            plus[:, :3, :3] = so3_exp(epsilon * axis) @ pose[:, :3, :3]
            minus[:, :3, :3] = so3_exp(-epsilon * axis) @ pose[:, :3, :3]
        gp = reference_frame(plus, jac, frame, 0.15).pose_w
        gm = reference_frame(minus, jac, frame, 0.15).pose_w
        dp = (gp[:, :3, 3] - gm[:, :3, 3]) / (2 * epsilon)
        dr = (gp[:, :3, :3] - gm[:, :3, :3]) / (2 * epsilon)
        omega = vee(dr @ result.pose_w[:, :3, :3].transpose(-1, -2))
        columns.append(torch.cat((dp, omega), dim=-1))
    torch.testing.assert_close(torch.stack(columns, dim=-1), result.jacobian_w, atol=1e-9, rtol=1e-8)
    if frame == "H0":
        torch.testing.assert_close(result.pose_w[:, 2, 3], torch.full((2,), 0.15, dtype=DTYPE))


def test_heading_wrap_and_singularity():
    jac = torch.eye(6, dtype=DTYPE)
    for yaw in [-torch.pi + 1e-8, torch.pi - 1e-8]:
        pose = make_transform(so3_exp(torch.tensor([0.0, 0.0, yaw], dtype=DTYPE)), torch.zeros(3, dtype=DTYPE))
        torch.testing.assert_close(reference_frame(pose, jac, "H").pose_w, pose)
    vertical = make_transform(so3_exp(torch.tensor([0.0, torch.pi / 2, 0.0], dtype=DTYPE)), torch.zeros(3, dtype=DTYPE))
    with pytest.raises(ValueError, match="Heading undefined"):
        reference_frame(vertical, jac, "H0")
    with pytest.raises(ValueError, match="Unknown"):
        reference_frame(torch.eye(4), torch.eye(6), "invalid")


def test_rigidly_attached_eef_has_zero_relative_twist():
    parent, jp = root_fixture()
    tool = make_transform(
        so3_exp(torch.tensor([0.3, -0.4, 0.2], dtype=DTYPE)), torch.tensor([0.4, 0.2, 0.1], dtype=DTYPE)
    )
    ee, je = tool_kinematics(parent, jp, tool)
    torch.testing.assert_close(relative_body_jacobian(ee, je, parent, jp), torch.zeros_like(jp))


def test_shared_reference_broadcasts_across_both_arms():
    parent, jp = root_fixture()
    tools = make_transform(
        torch.eye(3, dtype=DTYPE).expand(2, 3, 3), torch.tensor([[0.4, 0.2, 0.1], [0.5, -0.2, 0.2]], dtype=DTYPE)
    )
    ee, je = tool_kinematics(parent[:, None], jp[:, None], tools)
    relative = relative_body_jacobian(ee, je, parent[:, None], jp[:, None])
    assert relative.shape == (2, 2, 6, 6)
    torch.testing.assert_close(relative, torch.zeros_like(relative))
    velocity = torch.arange(12, dtype=DTYPE).reshape(2, 6) / 10
    eev = (je @ velocity[:, None, :, None]).squeeze(-1)
    observed = relative_body_twist(ee, eev, parent[:, None], velocity[:, None])
    torch.testing.assert_close(observed, torch.zeros_like(observed))


def test_root_com_column_conversion_preserves_physical_velocity():
    offset = torch.tensor([0.03, -0.02, -0.076], dtype=DTYPE)
    # Root link-origin Jacobian in native COM generalized coordinates.
    native = torch.eye(6, dtype=DTYPE)
    native[:3, 3:] = skew(offset)
    converted = root_com_to_link_columns(native, offset)
    torch.testing.assert_close(converted, torch.eye(6, dtype=DTYPE))
    velocity = torch.tensor([0.2, -0.4, 0.3, 0.7, -0.1, 0.5], dtype=DTYPE)
    com_velocity = velocity.clone()
    com_velocity[:3] += torch.linalg.cross(velocity[3:], offset)
    torch.testing.assert_close(native @ com_velocity, converted @ velocity)


@pytest.mark.parametrize("frame", ["P", "H", "H0"])
def test_relative_jacobian_matches_relative_pose_derivative(frame):
    parent, jp = root_fixture()
    # Arbitrary body motion tests the reference-point shift and the expression frame.
    ee = make_transform(
        so3_exp(torch.tensor([[0.2, 0.3, -0.2], [1.0, 0.3, 0.4]], dtype=DTYPE)),
        torch.tensor([[1.3, 2.1, 1.0], [-0.5, 0.8, 1.4]], dtype=DTYPE),
    )
    je = torch.randn((2, 6, 6), generator=torch.Generator().manual_seed(12), dtype=DTYPE)
    velocity = torch.tensor([0.3, -0.1, 0.2, 0.1, -0.4, 0.7], dtype=DTYPE).expand(2, 6)
    ref = reference_frame(parent, jp, frame)
    jac = relative_body_jacobian(ee, je, ref.pose_w, ref.jacobian_w)
    eev = (je @ velocity[..., None]).squeeze(-1)
    refv = (ref.jacobian_w @ velocity[..., None]).squeeze(-1)
    torch.testing.assert_close((jac @ velocity[..., None]).squeeze(-1), relative_body_twist(ee, eev, ref.pose_w, refv))
    epsilon = 1e-6
    relative = []
    for dt in (epsilon, -epsilon):
        perturbed_parent = make_transform(
            so3_exp(dt * velocity[:, 3:]) @ parent[:, :3, :3], parent[:, :3, 3] + dt * velocity[:, :3]
        )
        perturbed_ee = make_transform(so3_exp(dt * eev[:, 3:]) @ ee[:, :3, :3], ee[:, :3, 3] + dt * eev[:, :3])
        rp = reference_frame(perturbed_parent, jp, frame).pose_w
        relative.append(inverse(rp) @ perturbed_ee)
    nominal = inverse(ref.pose_w) @ ee
    r_t = nominal[:, :3, :3].transpose(-1, -2)
    derivative = (relative[0] - relative[1]) / (2 * epsilon)
    numeric = torch.cat(((r_t @ derivative[:, :3, 3:4]).squeeze(-1), vee(r_t @ derivative[:, :3, :3])), dim=-1)
    torch.testing.assert_close((jac @ velocity[..., None]).squeeze(-1), numeric, atol=1e-9, rtol=1e-8)
