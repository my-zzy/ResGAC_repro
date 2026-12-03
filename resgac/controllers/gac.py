"""Batched geometric admittance / differential IK, paper equations 14–18."""

from dataclasses import dataclass

import torch
from torch import Tensor

from .se3 import geometric_feedback


@dataclass(frozen=True)
class GACConfig:
    dt: float = 0.02
    translation_mass: float = 1.5
    rotation_mass: float = 2.25
    stiffness: float = 5000.0
    damping_ratio: float = 2.0
    regularization: float = 0.0025
    null_gain: float = 50.0
    integration: str = "explicit"


class GeometricAdmittanceController:
    """Stateless measured-state controller; calling twice does not integrate twice.

    The undefined f_Gnm in Eq.15 is interpreted as f_G in Eq.14. The default
    implements the printed explicit equation. ``implicit_damping`` is an
    explicitly labelled numerical ablation, not the paper's discretization.
    Kd=2*zeta*sqrt(M*K); the same stated stiffness is used for both blocks.
    """

    def __init__(self, config: GACConfig | None = None):
        config = GACConfig() if config is None else config
        self.cfg = config
        if config.integration not in ("explicit", "implicit_damping"):
            raise ValueError(config.integration)
        if min(config.dt, config.translation_mass, config.rotation_mass, config.stiffness, config.regularization) <= 0:
            raise ValueError("Positive timestep, masses, stiffness and DLS regularization required")

    def __call__(
        self, current: Tensor, desired: Tensor, twist: Tensor, jacobian: Tensor, q: Tensor, rest: Tensor
    ) -> Tensor:
        cfg = self.cfg
        mass = q.new_tensor([cfg.translation_mass] * 3 + [cfg.rotation_mass] * 3)
        stiffness = torch.eye(3, device=q.device, dtype=q.dtype) * cfg.stiffness
        damping = 2 * cfg.damping_ratio * (mass * cfg.stiffness).sqrt()
        wrench = geometric_feedback(current, desired, stiffness, stiffness)
        if cfg.integration == "explicit":
            velocity = twist - cfg.dt * (wrench + damping * twist) / mass
        else:
            velocity = (mass * twist - cfg.dt * wrench) / (mass + cfg.dt * damping)
        eye = torch.eye(6, device=q.device, dtype=q.dtype)
        # Solve, never invert, and add lambda rather than lambda squared.
        j_pinv = torch.linalg.solve(
            jacobian @ jacobian.transpose(-1, -2) + cfg.regularization * eye,
            jacobian,
        ).transpose(-1, -2)
        null_velocity = -cfg.null_gain * (q - rest)
        q_velocity = (j_pinv @ velocity.unsqueeze(-1)).squeeze(-1)
        q_velocity += null_velocity - (j_pinv @ (jacobian @ null_velocity.unsqueeze(-1))).squeeze(-1)
        return q + cfg.dt * q_velocity


def compose_actions(
    raw: Tensor, nominal: Tensor, default: Tensor, method: str = "resgac", bounds: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Policy order: 15 legs/waist, 14 arms. Return radians and processed history.

    No soft-limit clipping is hidden here: penalties need to see the actual
    controller target. The articulation's physical joint limits remain active.
    """
    raw = raw.clamp(-1, 1) if bounds is None else raw.clamp(-bounds, bounds)
    processed = raw.clone()
    targets = default + 0.25 * raw
    if method == "e2e":
        processed[..., 15:] *= 7
        targets[..., 15:] = default[..., 15:] + 0.25 * processed[..., 15:]
    elif method in ("resgac", "decoupled"):
        processed[..., 15:] = 3 * raw[..., 15:] if method == "resgac" else 0
        targets[..., 15:] = nominal + 0.25 * processed[..., 15:]
    else:
        raise ValueError(method)
    # The supplement specifies physical non-arm targets in last_action.
    processed[..., :15] = targets[..., :15]
    return targets, processed
