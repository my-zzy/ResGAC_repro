"""Rigid foot-point geometry, separate from the ankle link's origin."""

import torch


def foot_point(position, rotation, linear_velocity, angular_velocity, depth):
    """Point `depth` meters below the ankle origin in its local z direction.

    Holosoma's G1 foot_contact_point uses depth=0.037 m. Rotate the offset
    and include omega cross r in velocity; subtracting a constant world z
    would be incorrect when the foot tilts.
    """
    offset = -depth * rotation[..., :, 2]
    return position + offset, linear_velocity + torch.linalg.cross(angular_velocity, offset)
