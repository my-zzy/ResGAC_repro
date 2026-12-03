"""Explicit, checkpointed Stage C reward ablations; baseline behavior is unchanged."""

PROFILES = {
    "baseline": {},
    "tracking": {"velocity_sigma": 0.10, "yaw_velocity_sigma": 0.10},
    "smoothing": {"other_action_rate_weight": -0.25, "other_mean_acceleration_weight": -0.025},
    "combined": {
        "velocity_sigma": 0.10,
        "yaw_velocity_sigma": 0.10,
        "other_action_rate_weight": -0.25,
        "other_mean_acceleration_weight": -0.025,
    },
}


def reward_overrides(profile):
    if profile not in PROFILES:
        raise ValueError(f"Unknown reward profile: {profile}")
    return PROFILES[profile].copy()


def resolve_reward_profile(requested=None, metadata=None):
    metadata = metadata or {}
    inherited = metadata.get("reward_profile", "baseline")
    expected = reward_overrides(inherited)
    if metadata.get("reward_overrides", expected) != expected:
        raise ValueError("Checkpoint reward profile no longer matches its recorded parameters")
    profile = inherited if requested is None else requested
    reward_overrides(profile)
    return profile


def apply_reward_profile(parameters, profile="baseline"):
    overrides = reward_overrides(profile)
    if overrides and parameters["name"] != "C":
        raise ValueError("Reward ablations are restricted to Stage C")
    return {**parameters, **overrides}
