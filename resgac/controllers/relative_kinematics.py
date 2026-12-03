"""Reference-point shifts and relative EEF kinematics (Eqs. 8-12)."""

import torch
from torch import Tensor

from .se3 import skew


def root_com_to_link_columns(jacobian_w: Tensor, root_com_offset_w: Tensor) -> Tensor:
    """Convert native PhysX base columns to root-link velocity coordinates.

    Native PhysX generalized velocity starts with [v_root_COM_w, omega_w].
    Our interface starts with [v_root_link_w, omega_w]. The link-origin shift
    of the *rows* alone does not change the reference point of these columns.
    root_com_offset_w points from root link origin to root COM; broadcast it
    over any body/EEF batch axis before calling.
    """
    result = jacobian_w.clone()
    result[..., :, 3:6] = jacobian_w[..., :, 3:6] - jacobian_w[..., :, :3] @ skew(root_com_offset_w)
    return result


def shift_jacobian(jacobian_w: Tensor, offset_w: Tensor) -> Tensor:
    """Move a geometric Jacobian's reference point by offset_w in world axes."""
    jv, jw = jacobian_w[..., :3, :], jacobian_w[..., 3:, :]
    shifted_linear = jv - skew(offset_w) @ jw
    return torch.cat((shifted_linear, jw.expand_as(shifted_linear)), dim=-2)


def shift_twist(twist_w: Tensor, offset_w: Tensor) -> Tensor:
    """Velocity of a rigidly attached point, with the same world angular velocity."""
    linear = twist_w[..., :3] + torch.linalg.cross(twist_w[..., 3:], offset_w)
    return torch.cat((linear, twist_w[..., 3:].expand_as(linear)), dim=-1)


def tool_kinematics(link_pose_w: Tensor, link_jacobian_w: Tensor, tool_pose_link: Tensor) -> tuple[Tensor, Tensor]:
    """Transform a wrist/link Jacobian to an arbitrary rigidly attached tool frame."""
    tool_pose_w = link_pose_w @ tool_pose_link
    offset_w = tool_pose_w[..., :3, 3] - link_pose_w[..., :3, 3]
    return tool_pose_w, shift_jacobian(link_jacobian_w, offset_w)


def relative_body_jacobian(
    eef_pose_w: Tensor, eef_jacobian_w: Tensor, reference_pose_w: Tensor, reference_jacobian_w: Tensor
) -> Tensor:
    offset = eef_pose_w[..., :3, 3] - reference_pose_w[..., :3, 3]
    relative_w = eef_jacobian_w - shift_jacobian(reference_jacobian_w, offset)
    rotation_t = eef_pose_w[..., :3, :3].transpose(-1, -2)
    return torch.cat((rotation_t @ relative_w[..., :3, :], rotation_t @ relative_w[..., 3:, :]), dim=-2)


def relative_body_twist(
    eef_pose_w: Tensor, eef_twist_w: Tensor, reference_pose_w: Tensor, reference_twist_w: Tensor
) -> Tensor:
    """Independent velocity construction, useful for validating J_relative @ qdot."""
    offset = eef_pose_w[..., :3, 3] - reference_pose_w[..., :3, 3]
    relative_w = eef_twist_w - shift_twist(reference_twist_w, offset)
    rotation_t = eef_pose_w[..., :3, :3].transpose(-1, -2)
    return torch.cat(
        (
            (rotation_t @ relative_w[..., :3, None]).squeeze(-1),
            (rotation_t @ relative_w[..., 3:, None]).squeeze(-1),
        ),
        dim=-1,
    )
