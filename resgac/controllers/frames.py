"""Manipulation-frame poses and world-aligned Jacobians (Eqs. 23-25)."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from .se3 import make_transform

ReferenceFrame = Literal["P", "H", "H0"]


@dataclass
class FrameKinematics:
    pose_w: Tensor
    jacobian_w: Tensor


def reference_frame(
    pelvis_pose_w: Tensor,
    pelvis_jacobian_w: Tensor,
    frame: ReferenceFrame,
    ground_height: float | Tensor = 0.0,
) -> FrameKinematics:
    """Build P, H, or H0. Ground height is static, flat, and in world coordinates.

    Reject near-vertical pelvis forward axes, where heading is undefined. Do
    not silently clamp the denominator and return a fictitious yaw Jacobian.
    """
    if frame == "P":
        return FrameKinematics(pelvis_pose_w, pelvis_jacobian_w)
    if frame not in ("H", "H0"):
        raise ValueError(f"Unknown manipulation frame {frame!r}")
    forward = pelvis_pose_w[..., :3, 0]
    fx, fy, fz = forward.unbind(-1)
    horizontal_sq = fx.square() + fy.square()
    if bool((horizontal_sq < 1e-8).any()):
        raise ValueError("Heading undefined: pelvis forward axis is near vertical")
    horizontal = horizontal_sq.sqrt()
    cosine, sine = fx / horizontal, fy / horizontal
    zero, one = torch.zeros_like(cosine), torch.ones_like(cosine)
    rotation = torch.stack((cosine, -sine, zero, sine, cosine, zero, zero, zero, one), dim=-1)
    rotation = rotation.reshape(*forward.shape[:-1], 3, 3)
    position = pelvis_pose_w[..., :3, 3].clone()
    jv = pelvis_jacobian_w[..., :3, :].clone()
    if frame == "H0":
        position[..., 2] = torch.as_tensor(ground_height, dtype=position.dtype, device=position.device)
        jv[..., 2, :] = 0
    heading_row = torch.stack((-fx * fz / horizontal_sq, -fy * fz / horizontal_sq, one), dim=-1)
    jpsi = heading_row.unsqueeze(-2) @ pelvis_jacobian_w[..., 3:, :]
    zeros = torch.zeros_like(jpsi)
    jw = torch.cat((zeros, zeros, jpsi), dim=-2)
    return FrameKinematics(make_transform(rotation, position), torch.cat((jv, jw), dim=-2))
