"""Independent geometry identities and edge cases in float64."""

import pytest
import torch

from resgac.controllers.se3 import (
    adjoint,
    geometric_feedback,
    inverse,
    make_transform,
    matrix_to_quat_xyzw,
    pose7_to_transform,
    pose_error,
    quat_xyzw_to_matrix,
    rotation_from_6d,
    rotation_to_6d,
    skew,
    so3_exp,
    so3_log,
    transform_to_pose7,
    vee,
)

DTYPE = torch.float64


def sample_transforms(seed, shape=(7,)):
    gen = torch.Generator().manual_seed(seed)
    r = so3_exp(torch.randn((*shape, 3), generator=gen, dtype=DTYPE))
    p = torch.randn((*shape, 3), generator=gen, dtype=DTYPE)
    return make_transform(r, p)


def test_skew_and_vee_match_cross_product():
    a = torch.tensor([[1.0, 2.0, 3.0], [-0.1, 2.0, -1.0]], dtype=DTYPE)
    b = a.flip(-1)
    torch.testing.assert_close((skew(a) @ b[..., None]).squeeze(-1), torch.linalg.cross(a, b))
    torch.testing.assert_close(vee(skew(a)), a)


@pytest.mark.parametrize("angle", [0.0, 1e-10, 0.7, torch.pi - 1e-9, torch.pi])
def test_rotation_conversions_at_small_angles_and_pi(angle):
    axes = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 2.0, -3.0]], dtype=DTYPE)
    axes = axes / axes.norm(dim=-1, keepdim=True)
    rotation = so3_exp(angle * axes)
    quaternion = matrix_to_quat_xyzw(rotation)
    torch.testing.assert_close(quat_xyzw_to_matrix(quaternion), rotation)
    torch.testing.assert_close(quat_xyzw_to_matrix(-3 * quaternion), rotation)
    torch.testing.assert_close(so3_exp(so3_log(rotation)), rotation, atol=1e-12, rtol=1e-12)


def test_transform_inverse_and_pose_roundtrip():
    transform = sample_transforms(1, (3, 2))
    torch.testing.assert_close(transform @ inverse(transform), torch.eye(4, dtype=DTYPE).expand(3, 2, 4, 4))
    torch.testing.assert_close(pose7_to_transform(transform_to_pose7(transform)), transform)


def test_adjoint_composition_and_twist_conjugation():
    a, b = sample_transforms(3), sample_transforms(4)
    torch.testing.assert_close(adjoint(a @ b), adjoint(a) @ adjoint(b))
    twist = torch.arange(42, dtype=DTYPE).reshape(7, 6) / 10
    hat = torch.zeros(7, 4, 4, dtype=DTYPE)
    hat[:, :3, :3], hat[:, :3, 3] = skew(twist[:, 3:]), twist[:, :3]
    conjugate = a @ hat @ inverse(a)
    expected = torch.cat((conjugate[:, :3, 3], vee(conjugate[:, :3, :3])), dim=-1)
    torch.testing.assert_close((adjoint(a) @ twist[..., None]).squeeze(-1), expected)


def test_rotation_6d_columns_roundtrip():
    rotation = sample_transforms(5)[..., :3, :3]
    features = rotation_to_6d(rotation)
    torch.testing.assert_close(features[..., :3], rotation[..., :, 0])
    torch.testing.assert_close(rotation_from_6d(features), rotation)
    with pytest.raises(ValueError):
        rotation_from_6d(torch.tensor([1.0, 0, 0, 2, 0, 0]))
    with pytest.raises(ValueError):
        quat_xyzw_to_matrix(torch.zeros(4))


def test_feedback_and_pose_error_are_left_invariant_with_anisotropic_gains():
    current, desired, change = sample_transforms(7), sample_transforms(8), sample_transforms(9)
    kp = torch.diag(torch.tensor([2.0, 3.0, 5.0], dtype=DTYPE))
    kr = torch.diag(torch.tensor([7.0, 11.0, 13.0], dtype=DTYPE))
    torch.testing.assert_close(pose_error(change @ current, change @ desired), pose_error(current, desired))
    torch.testing.assert_close(
        geometric_feedback(change @ current, change @ desired, kp, kr), geometric_feedback(current, desired, kp, kr)
    )
    torch.testing.assert_close(geometric_feedback(desired, desired, kp, kr), torch.zeros(7, 6, dtype=DTYPE))


def test_feedback_sign_and_small_angle_rotational_factor():
    current = make_transform(
        so3_exp(torch.tensor([0.0, 0.0, 1e-5], dtype=DTYPE)), torch.tensor([0.1, 0.0, 0.0], dtype=DTYPE)
    )
    feedback = geometric_feedback(
        current, torch.eye(4, dtype=DTYPE), torch.eye(3, dtype=DTYPE), 5 * torch.eye(3, dtype=DTYPE)
    )
    assert feedback[0] > 0
    torch.testing.assert_close(feedback[5], torch.tensor(1e-4, dtype=DTYPE), atol=1e-12, rtol=1e-8)
