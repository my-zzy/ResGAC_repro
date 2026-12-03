"""Checkpointed command-sampling experiments; legacy RNG consumption is preserved."""

from copy import deepcopy

import torch

CATEGORIES = ("standing", "longitudinal", "lateral", "turning", "mixed")
PROFILES = {
    "baseline": {"version": 1, "sampling": "stage standing/turn probabilities; remaining commands mixed"},
    "balanced_c": {
        "version": 1,
        "probabilities": dict.fromkeys(CATEGORIES, 0.2),
        "magnitudes": "Uniform in existing symmetric per-axis stage limits; zero inactive axes",
        "durations": "Unchanged 3–6 seconds",
    },
    "targeted_d": {
        "version": 1,
        "probabilities": {"standing": 0.20, "longitudinal": 0.20, "lateral": 0.30, "turning": 0.05, "mixed": 0.25},
        "magnitudes": "Uniform in existing symmetric per-axis stage limits; zero inactive axes",
        "durations": "Unchanged 3–6 seconds",
    },
}


def command_profile_definition(profile):
    if profile not in PROFILES:
        raise ValueError(f"Unknown command profile: {profile}")
    return deepcopy(PROFILES[profile])


def resolve_command_profile(requested=None, metadata=None):
    metadata = metadata or {}
    inherited = metadata.get("command_profile", "baseline")
    expected = command_profile_definition(inherited)
    if metadata.get("command_profile_definition", expected) != expected:
        raise ValueError("Checkpoint command profile no longer matches its recorded definition")
    profile = inherited if requested is None else requested
    command_profile_definition(profile)
    return profile


def sample_velocity_commands(count, parameters, reference, profile="baseline"):
    command_profile_definition(profile)
    if profile == "balanced_c" and parameters["name"] != "C":
        raise ValueError("Balanced command sampling is restricted to Stage C")
    if profile == "targeted_d" and parameters["name"] != "D":
        raise ValueError("Targeted command sampling is restricted to Stage D")
    # Match the legacy sampler's order, shapes and count of random draws.
    velocity = (2 * torch.rand(count, 3, device=reference.device) - 1) * reference.new_tensor(parameters["velocity"])
    sample = torch.rand(count, device=reference.device)
    if profile == "baseline":
        standing = sample < parameters["stand_probability"]
        turning = (sample >= parameters["stand_probability"]) & (
            sample < parameters["stand_probability"] + parameters["turn_probability"]
        )
        velocity[standing] = 0
        velocity[turning, :2] = 0
        return velocity
    lower = 0.0
    for category, probability in PROFILES[profile]["probabilities"].items():
        selected = (sample >= lower) & (sample < lower + probability)
        lower += probability
        if category == "standing":
            velocity[selected] = 0
        elif category == "longitudinal":
            velocity[selected, 1:] = 0
        elif category == "lateral":
            velocity[selected, 0] = 0
            velocity[selected, 2] = 0
        elif category == "turning":
            velocity[selected, :2] = 0
    return velocity


def command_categories(velocity):
    """Classify exactly zeroed axes, independently of the 0.03 moving threshold."""
    x, y, yaw = velocity.unbind(-1)
    result = torch.full_like(x, 4, dtype=torch.long)
    result[(x == 0) & (y == 0) & (yaw == 0)] = 0
    result[(x != 0) & (y == 0) & (yaw == 0)] = 1
    result[(x == 0) & (y != 0) & (yaw == 0)] = 2
    result[(x == 0) & (y == 0) & (yaw != 0)] = 3
    return result
