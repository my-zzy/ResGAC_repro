"""Torch geometry for ResGAC. Transforms map local coordinates to parent.

Quaternions are xyzw, twists are [linear, angular], lengths are meters, and
angles are radians. Functions accept arbitrary leading batch dimensions.
"""

import torch
from torch import Tensor


def skew(v: Tensor) -> Tensor:
    """Return the cross-product matrix [v]^, shape (..., 3, 3)."""
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(*v.shape[:-1], 3, 3)


def vee(matrix: Tensor) -> Tensor:
    """Extract the vector of a skew matrix; project small symmetric roundoff away."""
    return 0.5 * torch.stack(
        (
            matrix[..., 2, 1] - matrix[..., 1, 2],
            matrix[..., 0, 2] - matrix[..., 2, 0],
            matrix[..., 1, 0] - matrix[..., 0, 1],
        ),
        dim=-1,
    )


def quat_xyzw_to_matrix(quat: Tensor) -> Tensor:
    """Convert nonzero xyzw quaternions; normalization is included."""
    norm_sq = (quat * quat).sum(dim=-1)
    if bool((norm_sq < torch.finfo(quat.dtype).tiny).any()):
        raise ValueError("Zero quaternion has no rotation")
    x, y, z, w = quat.unbind(-1)
    s = 2.0 / norm_sq
    return torch.stack(
        (
            1 - s * (y * y + z * z),
            s * (x * y - z * w),
            s * (x * z + y * w),
            s * (x * y + z * w),
            1 - s * (x * x + z * z),
            s * (y * z - x * w),
            s * (x * z - y * w),
            s * (y * z + x * w),
            1 - s * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(*quat.shape[:-1], 3, 3)


def matrix_to_quat_xyzw(rotation: Tensor) -> Tensor:
    """Convert SO(3) matrices, choosing the largest quaternion component for stability."""
    r = rotation
    squared = torch.stack(
        (
            1 + r[..., 0, 0] - r[..., 1, 1] - r[..., 2, 2],
            1 - r[..., 0, 0] + r[..., 1, 1] - r[..., 2, 2],
            1 - r[..., 0, 0] - r[..., 1, 1] + r[..., 2, 2],
            1 + r[..., 0, 0] + r[..., 1, 1] + r[..., 2, 2],
        ),
        dim=-1,
    )
    # Row i contains 4*q_i*q. The selected denominator is always well conditioned.
    xy, xz, yz = r[..., 0, 1] + r[..., 1, 0], r[..., 0, 2] + r[..., 2, 0], r[..., 1, 2] + r[..., 2, 1]
    xw, yw, zw = r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0], r[..., 1, 0] - r[..., 0, 1]
    candidates = torch.stack(
        (
            torch.stack((squared[..., 0], xy, xz, xw), dim=-1),
            torch.stack((xy, squared[..., 1], yz, yw), dim=-1),
            torch.stack((xz, yz, squared[..., 2], zw), dim=-1),
            torch.stack((xw, yw, zw, squared[..., 3]), dim=-1),
        ),
        dim=-2,
    )
    index = squared.argmax(dim=-1)
    row = candidates.gather(-2, index[..., None, None].expand(*index.shape, 1, 4)).squeeze(-2)
    denominator = 2 * squared.gather(-1, index[..., None]).clamp_min(1e-12).sqrt()
    quat = row / denominator
    quat = quat / quat.norm(dim=-1, keepdim=True)
    return torch.where(quat[..., 3:] < 0, -quat, quat)


def so3_exp(rotvec: Tensor) -> Tensor:
    """Rodrigues exponential with a nonsingular small-angle evaluation."""
    angle = rotvec.norm(dim=-1)
    a = torch.sinc(angle / torch.pi)[..., None, None]
    b = (0.5 * torch.sinc(angle / (2 * torch.pi)).square())[..., None, None]
    cross = skew(rotvec)
    return torch.eye(3, dtype=rotvec.dtype, device=rotvec.device) + a * cross + b * (cross @ cross)


def so3_log(rotation: Tensor) -> Tensor:
    """Principal rotation vector, stable at identity and near pi (axis sign at pi is arbitrary)."""
    quat = matrix_to_quat_xyzw(rotation)
    vector, w = quat[..., :3], quat[..., 3:]
    norm = vector.norm(dim=-1, keepdim=True)
    angle = 2 * torch.atan2(norm, w)
    scale = torch.where(norm > 1e-8, angle / norm.clamp_min(1e-12), 2 + norm.square() / 3)
    return scale * vector


def make_transform(rotation: Tensor, position: Tensor) -> Tensor:
    shape = torch.broadcast_shapes(rotation.shape[:-2], position.shape[:-1])
    transform = torch.eye(4, dtype=rotation.dtype, device=rotation.device).expand(*shape, 4, 4).clone()
    transform[..., :3, :3] = rotation
    transform[..., :3, 3] = position
    return transform


def pose7_to_transform(pose: Tensor) -> Tensor:
    """Convert (..., 7) [x,y,z,qx,qy,qz,qw] poses."""
    return make_transform(quat_xyzw_to_matrix(pose[..., 3:]), pose[..., :3])


def transform_to_pose7(transform: Tensor) -> Tensor:
    return torch.cat((transform[..., :3, 3], matrix_to_quat_xyzw(transform[..., :3, :3])), dim=-1)


def inverse(transform: Tensor) -> Tensor:
    rotation_t = transform[..., :3, :3].transpose(-1, -2)
    position = -(rotation_t @ transform[..., :3, 3:4]).squeeze(-1)
    return make_transform(rotation_t, position)


def adjoint(transform: Tensor) -> Tensor:
    """SE(3) adjoint for [v, omega] ordering, Eq. 4."""
    rotation = transform[..., :3, :3]
    zero = torch.zeros_like(rotation)
    upper = torch.cat((rotation, skew(transform[..., :3, 3]) @ rotation), dim=-1)
    return torch.cat((upper, torch.cat((zero, rotation), dim=-1)), dim=-2)


def rotation_to_6d(rotation: Tensor) -> Tensor:
    """First column followed by second column (not an interleaved flatten)."""
    return torch.cat((rotation[..., :, 0], rotation[..., :, 1]), dim=-1)


def rotation_from_6d(value: Tensor) -> Tensor:
    a, b = value[..., :3], value[..., 3:]
    if bool((a.norm(dim=-1) < 1e-8).any()):
        raise ValueError("First 6D rotation column is zero")
    x = a / a.norm(dim=-1, keepdim=True)
    y = b - (x * b).sum(dim=-1, keepdim=True) * x
    if bool((y.norm(dim=-1) < 1e-8).any()):
        raise ValueError("6D rotation columns are collinear")
    y = y / y.norm(dim=-1, keepdim=True)
    return torch.stack((x, y, torch.linalg.cross(x, y)), dim=-1)


def pose_error(current: Tensor, desired: Tensor) -> Tensor:
    """g_DE = inverse(g_RD) g_RE; translation is in the desired EEF frame."""
    return inverse(desired) @ current


def pose_features(transform: Tensor) -> Tensor:
    """Three position values followed by the six rotation values."""
    return torch.cat((transform[..., :3, 3], rotation_to_6d(transform[..., :3, :3])), dim=-1)


def geometric_feedback(current: Tensor, desired: Tensor, kp: Tensor, kr: Tensor) -> Tensor:
    """Elastic wrench f_G from Eq. 14, expressed in the current EEF body frame.

    kp and kr are 3x3 stiffness matrices (with optional broadcast batch axes).
    This is the geometric feedback term only, not a GAC integrator.
    """
    r, rd = current[..., :3, :3], desired[..., :3, :3]
    rt, rdt = r.transpose(-1, -2), rd.transpose(-1, -2)
    dp = (current[..., :3, 3] - desired[..., :3, 3]).unsqueeze(-1)
    fp = (rt @ rd @ kp @ rdt @ dp).squeeze(-1)
    fr = vee(kr @ rdt @ r - rt @ rd @ kr)
    return torch.cat((fp, fr), dim=-1)
