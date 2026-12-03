"""Geometric checks for a cylinder and the 64-sided physical bore."""

import math

G16_PEG_LENGTH_M = 0.10
G16_FIXTURE_DISTANCE_M = 0.07


def peg_state(wrist, fixture, length=0.08, radius=0.0125, hole_radius=0.0175, half_depth=0.015):
    tip = wrist[..., :3, 3] + length * wrist[..., :3, 0]
    rt = fixture[..., :3, :3].transpose(-1, -2)
    local = (rt @ (tip - fixture[..., :3, 3])[..., None]).squeeze(-1)
    axis = (rt @ wrist[..., :3, 0, None]).squeeze(-1)
    front = local[..., 0] + radius * (1 - axis[..., 0].square()).clamp_min(0).sqrt()
    faces = local.new_tensor([-half_depth, half_depth])
    along = (faces - local[..., :1]) / axis[..., :1].clamp_min(0.01)
    crossings = local[..., None, 1:] + along[..., None] * axis[..., None, 1:]
    radial = crossings.norm(dim=-1).amax(-1)
    fits = radial + radius / axis[..., 0].clamp_min(0.01) < hole_radius * math.cos(math.pi / 64)
    return {
        "tip_depth": local[..., 0],
        "front_depth": front,
        "radial": radial,
        "withdrawn": (axis[..., 0] > 0.9) & (front < -half_depth - 0.001),
        "inserted": (axis[..., 0] > 0.9) & (local[..., 0] >= 0.025) & fits,
    }
