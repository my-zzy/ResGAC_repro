"""Versioned curriculum adaptations; baseline preserves the existing A–F schedule."""

from copy import deepcopy

from .curriculum import STAGES
from .reward_profiles import apply_reward_profile

PROFILES = {
    "baseline": {"version": 1, "schedule": "Existing STAGES parameters, without curriculum overrides"},
    "frozen_d25k": {
        "version": 1,
        "stage": "D",
        "parameter_iteration": 24999,
        "schedule": "Hold every original D parameter at the exact D25000 checkpoint value",
    },
    "gradual_d": {
        "version": 1,
        "stage": "D",
        "hold_until_iteration": 5000,
        "expansion_complete_iteration": 25000,
        "expansion": "Linear, prespecified; no automatic performance gating",
        "start": {
            "velocity": [0.3, 0.3, 0.5],
            "height": [0.68, 0.78],
            "initial_scale": [0.85, 1.15],
            "bound_weight": 0.10,
        },
        "end": {
            "velocity": [0.7, 0.7, 0.7],
            "height": [0.55, 0.80],
            "initial_scale": [0.7, 1.3],
            "bound_weight": 0.70,
        },
        "tracking_overrides": {"velocity_sigma": 0.10, "yaw_velocity_sigma": 0.10},
        "other_settings": "Existing D hand-reward ramps, sampling probabilities, durations and smoothing penalties",
    },
}


def curriculum_profile_definition(profile):
    if profile not in PROFILES:
        raise ValueError(f"Unknown curriculum profile: {profile}")
    return deepcopy(PROFILES[profile])


def resolve_curriculum_profile(requested=None, metadata=None):
    metadata = metadata or {}
    inherited = metadata.get("curriculum_profile", "baseline")
    expected = curriculum_profile_definition(inherited)
    if metadata.get("curriculum_profile_definition", expected) != expected:
        raise ValueError("Checkpoint curriculum profile no longer matches its recorded definition")
    profile = inherited if requested is None else requested
    curriculum_profile_definition(profile)
    return profile


def stage_parameters(stage, iteration=0, method="resgac", reward_profile="baseline", curriculum_profile="baseline"):
    definition = curriculum_profile_definition(curriculum_profile)
    p = apply_reward_profile(STAGES[stage].parameters(iteration, method), reward_profile)
    if curriculum_profile == "baseline":
        return p
    if stage != "D" or method != "resgac" or reward_profile != "baseline":
        raise ValueError(f"{curriculum_profile} requires Stage D, ResGAC and baseline reward profile")
    if curriculum_profile == "frozen_d25k":
        return STAGES["D"].parameters(definition["parameter_iteration"], method)
    start, end = definition["hold_until_iteration"], definition["expansion_complete_iteration"]
    fraction = min(1.0, max(0.0, (iteration - start) / (end - start)))
    for key, first in definition["start"].items():
        last = definition["end"][key]
        if isinstance(first, list):
            p[key] = tuple(a + fraction * (b - a) for a, b in zip(first, last, strict=True))
        else:
            p[key] = first + fraction * (last - first)
    p.update(definition["tracking_overrides"])
    return p


def restore_curriculum_cfg(cfg, metadata):
    """Restore the training-time schedule position for a frozen checkpoint."""
    cfg.curriculum_profile = resolve_curriculum_profile(metadata=metadata)
    cfg.stage_iteration = metadata.get("parameter_iteration", max(0, metadata.get("stage_iteration", 0) - 1))
