"""Named actor/critic layout, preprocessing, and exact sagittal reflection."""

import torch
from torch import Tensor

from resgac.assets.joints import ACTION_JOINTS

# Order is part of the checkpoint contract. Noise is in physical units.
TERMS = (
    ("command_pose", 18, 1.0, 0.0),
    ("command_xy", 2, 1.0, 0.0),
    ("command_yaw", 1, 1.0, 0.0),
    ("command_height", 1, 1.0, 0.0),
    ("error_pose", 18, 1.0, 0.0),
    ("error_position_tanh", 6, 1.0, 0.0),
    ("nominal", 14, 1.0, 0.0),
    ("twist", 12, 0.05, 0.02),
    ("joint_offset", 29, 1.0, 0.01),
    ("joint_velocity", 29, 0.05, 0.05),
    ("gravity", 3, 1.0, 0.001),
    ("angular_velocity", 3, 0.25, 0.01),
    ("last_action", 29, 1.0, 0.0),
    ("previous_action", 29, 1.0, 0.0),
    ("sin_phase", 2, 1.0, 0.0),
    ("cos_phase", 2, 1.0, 0.0),
)
PRIVILEGED = (
    ("linear_velocity", 3, 1.0, 0.0),
    ("height_error", 1, 1.0, 0.0),
    ("full_twist", 12, 0.05, 0.0),
    ("gait_average", 5, 1.0, 0.0),
)


def layout(method="resgac", critic=False):
    terms = TERMS + (PRIVILEGED if critic else ())
    return tuple(t for t in terms if method != "e2e" or t[0] not in ("nominal", "twist", "full_twist"))


def observation_size(method="resgac", critic=False):
    return sum(t[1] for t in layout(method, critic))


def action_size(method="resgac"):
    return {"resgac": 29, "e2e": 29, "decoupled": 15, "g16_residual": 14}[method]


def pack_observations(values: dict[str, Tensor], method="resgac", noise=True):
    def pack(critic):
        parts = []
        for key, width, scale, magnitude in layout(method, critic):
            x = values[key]
            if x.shape[-1] != width:
                raise ValueError(f"Observation {key}: expected width {width}, got {x.shape}")
            if noise and not critic and magnitude:
                x = x + (2 * torch.rand_like(x) - 1) * magnitude
            parts.append(x * scale)
        return torch.cat(parts, -1).clamp(-100, 100)

    return {"policy": pack(False), "critic": pack(True)}


def joint_reflection(device="cpu", arm_only=False, other_only=False):
    names = ACTION_JOINTS[15:] if arm_only else ACTION_JOINTS[:15] if other_only else ACTION_JOINTS
    swapped = [
        n.replace("left_", "right_")
        if n.startswith("left_")
        else n.replace("right_", "left_")
        if n.startswith("right_")
        else n
        for n in names
    ]
    indices = torch.tensor([names.index(n) for n in swapped], device=device)
    signs = torch.tensor([-1.0 if "roll" in n or "yaw" in n else 1.0 for n in names], device=device)
    return indices, signs


def mirror_actions(actions: Tensor):
    if actions.shape[-1] not in (14, 15, 29):
        raise ValueError("Expected 14 arm, 15 non-arm, or 29 whole-body actions")
    index, sign = joint_reflection(actions.device, arm_only=actions.shape[-1] == 14, other_only=actions.shape[-1] == 15)
    return actions[..., index] * sign


class ObservationReflection:
    """A signed permutation in unnormalized feature space; M R M for rotations.

    Polar vectors transform with M=diag(1,-1,1); angular velocities use -M.
    Mirroring normalized observations directly would be wrong unless statistics
    were also reflected. Call this BEFORE running normalization.
    """

    def __init__(self, method="resgac", critic=False, device="cpu"):
        indices, signs, offset = [], [], 0
        for key, width, _, _ in layout(method, critic):
            ix = list(range(width))
            sg = [1.0] * width
            if key in ("command_pose", "error_pose"):
                ix = list(range(9, 18)) + list(range(9))
                sg = [1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0] * 2
            elif key == "error_position_tanh":
                ix = [3, 4, 5, 0, 1, 2]
                sg = [1.0, -1.0, 1.0] * 2
            elif key in ("twist", "full_twist"):
                ix = list(range(6, 12)) + list(range(6))
                sg = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0] * 2
            elif key in ("nominal", "joint_offset", "joint_velocity", "last_action", "previous_action"):
                j, s = joint_reflection(arm_only=key == "nominal")
                ix, sg = j.tolist(), s.tolist()
            elif key in ("gravity", "linear_velocity"):
                sg = [1.0, -1.0, 1.0]
            elif key == "angular_velocity":
                sg = [-1.0, 1.0, -1.0]
            elif key == "command_xy":
                sg = [1.0, -1.0]
            elif key == "command_yaw":
                sg = [-1.0]
            elif key in ("sin_phase", "cos_phase"):
                ix = [1, 0]
            elif key == "gait_average":
                sg = [-1.0, -1.0, -1.0, -1.0, 1.0]
            indices.extend(offset + i for i in ix)
            signs.extend(sg)
            offset += width
        self.index = torch.tensor(indices, device=device)
        self.sign = torch.tensor(signs, device=device)

    def __call__(self, obs: Tensor):
        return obs[..., self.index] * self.sign
