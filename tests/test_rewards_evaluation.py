import math

import pytest
import torch

from resgac.controllers.se3 import so3_exp
from resgac.tasks.curriculum import STAGES
from resgac.tasks.evaluation import (
    ReferenceCompensator,
    base_motion_metrics,
    error_metrics,
    holding_pose_mae,
    trajectory,
)
from resgac.tasks.reward_profiles import apply_reward_profile, resolve_reward_profile, reward_overrides
from resgac.tasks.rewards import compute_rewards


def ideal_state():
    def z(*s):
        return torch.zeros(*s)

    return {
        "error": torch.eye(4).expand(1, 2, 4, 4),
        "command": z(1, 3),
        "velocity": z(1, 3),
        "omega": z(1, 3),
        "gait_penalty_average": z(1, 2),
        "raw": z(1, 29),
        "previous_raw": z(1, 29),
        "processed": z(1, 29),
        "mean": z(1, 29),
        "previous_mean": z(1, 29),
        "previous_previous_mean": z(1, 29),
        "q": z(1, 29),
        "qd": z(1, 29),
        "default_q": z(1, 29),
        "soft_limits": torch.tensor([-1.0, 1.0]).expand(1, 29, 2),
        "foot_separation_lateral": torch.tensor([0.2]),
        "foot_force": z(1, 2),
        "foot_peak_force": z(1, 2),
        "foot_height": z(1, 2),
        "foot_reference": z(1, 2),
        "gravity": z(1, 3),
        "torso_gravity": z(1, 3),
        "foot_gravity": z(1, 2, 3),
        "height_error": z(1),
        "twist": z(1, 2, 6),
        "foot_vertical_velocity": z(1, 2),
        "failed": torch.tensor([False]),
    }


def test_reward_units_and_survival():
    s = ideal_state()
    p = STAGES["F"].parameters()
    assert sum(compute_rewards(s, p).values()).item() == pytest.approx(28.5)
    s["height_error"][:] = 0.01
    assert compute_rewards(s, p)["base_height"].item() == pytest.approx(math.exp(-1 / 3))
    s["foot_peak_force"][:] = 600
    assert compute_rewards(s, p)["foot_impact"].item() == -1.0
    s["failed"][:] = True
    assert compute_rewards(s, p)["termination"].item() == -200.0


def test_processed_residual_penalty_uses_nine_times_raw_square():
    s = ideal_state()
    s["processed"][:, 15:] = 3
    assert compute_rewards(s, STAGES["F"].parameters())["arm_residual"].item() == pytest.approx(-0.05 * 14 * 9)


@pytest.mark.parametrize(
    "profile,changed",
    [
        ("tracking", {"linear_velocity", "angular_velocity"}),
        ("smoothing", {"other_action_rate", "other_mean_acceleration"}),
    ],
)
def test_reward_ablations_change_only_intended_terms(profile, changed):
    s = ideal_state()
    s["command"][:] = torch.tensor([0.3, 0.2, 0.3])
    s["raw"][:] = 0.2
    s["mean"][:] = 0.1
    p = STAGES["C"].parameters()
    baseline = compute_rewards(s, p)
    variant = compute_rewards(s, apply_reward_profile(p, profile))
    assert {key for key in baseline if not torch.equal(baseline[key], variant[key])} == changed
    if profile == "tracking":
        assert variant["linear_velocity"].item() == pytest.approx(2 * math.exp(-0.13 / 0.10))
        assert variant["angular_velocity"].item() == pytest.approx(1.5 * math.exp(-0.09 / 0.10))
    else:
        for key in changed:
            torch.testing.assert_close(variant[key], baseline[key] * 0.25)
    for key, value in compute_rewards(s, apply_reward_profile(p)).items():
        torch.testing.assert_close(value, baseline[key], atol=0, rtol=0)
    assert p == STAGES["C"].parameters()  # No shared curriculum mutation.


def test_reward_profile_contract_survives_resume_and_rejects_drift():
    assert resolve_reward_profile(metadata={"stage": "C"}) == "baseline"
    metadata = {"reward_profile": "tracking", "reward_overrides": reward_overrides("tracking")}
    assert resolve_reward_profile(metadata=metadata) == "tracking"
    assert resolve_reward_profile("smoothing", metadata) == "smoothing"
    with pytest.raises(ValueError, match="recorded parameters"):
        resolve_reward_profile(metadata={**metadata, "reward_overrides": {"velocity_sigma": 0.04}})
    with pytest.raises(ValueError, match="restricted to Stage C"):
        apply_reward_profile(STAGES["D"].parameters(), "tracking")


def test_reward_ablations_preserve_ideal_reward_scale():
    for profile in ("baseline", "tracking", "smoothing", "combined"):
        r = compute_rewards(ideal_state(), apply_reward_profile(STAGES["C"].parameters(), profile))
        assert sum(r.values()).item() == pytest.approx(28.0)


def test_combined_profile_is_exact_union_of_individual_changes():
    s = ideal_state()
    s["command"][:] = torch.tensor([0.3, 0.2, 0.3])
    s["raw"][:] = 0.2
    s["mean"][:] = 0.1
    p = STAGES["C"].parameters()
    assert reward_overrides("combined") == {**reward_overrides("tracking"), **reward_overrides("smoothing")}
    variants = {
        name: compute_rewards(s, apply_reward_profile(p, name))
        for name in ("baseline", "tracking", "smoothing", "combined")
    }
    for key, value in variants["combined"].items():
        source = "tracking" if key in ("linear_velocity", "angular_velocity") else "smoothing"
        torch.testing.assert_close(value, variants[source][key], atol=0, rtol=0)
    metadata = {"reward_profile": "combined", "reward_overrides": reward_overrides("combined")}
    assert resolve_reward_profile(metadata=metadata) == "combined"


def test_metrics_are_mm_and_geodesic_degrees_and_handle_empty_masks():
    error = torch.eye(4).expand(3, 4, 2, 4, 4).clone()
    error[..., 0, 3] = 0.01
    error[..., :3, :3] = so3_exp(torch.tensor([0.0, 0.0, math.pi / 12]))
    mask = torch.ones(3, 4, dtype=torch.bool)
    metrics = error_metrics(error, mask)
    assert metrics["position_mm_mean"] == pytest.approx(10)
    assert metrics["orientation_deg_mean"] == pytest.approx(15)
    assert metrics["samples"] == 24
    assert error_metrics(error, ~mask)["position_mm_mean"] is None


def test_trajectory_setpoint_and_reference_compensation():
    rest = torch.eye(4).expand(2, 2, 4, 4).clone()
    torch.testing.assert_close(trajectory("setpoint", 0.1, rest), trajectory("setpoint", 1.9, rest))
    assert not torch.equal(trajectory("setpoint", 1.9, rest), trajectory("setpoint", 2.1, rest))
    compensate = ReferenceCompensator(natural_frequency=10.0)
    torch.testing.assert_close(compensate(rest), rest)
    torch.testing.assert_close(compensate(rest), rest)


def test_holding_reference_is_command_not_reset_pose():
    command = torch.eye(4).expand(2, 2, 4, 4).clone()
    actual = command[None].expand(5, -1, -1, -1, -1).clone()
    actual[0, ..., 2, 3] = 0.123  # Different reset pose, excluded as warmup.
    actual[0, ..., :3, :3] = so3_exp(torch.tensor([0.2, 0.7, 0.0]))
    actual[1:, ..., 2, 3] = 0.001
    mask = torch.ones(5, 2, dtype=torch.bool)
    mask[0] = False
    assert holding_pose_mae(actual, command, mask) == pytest.approx([0.0, 0.0, 1.0])
    assert holding_pose_mae(actual, command, torch.zeros_like(mask)) is None


def test_locomotion_metrics_exclude_reset_jumps():
    poses = torch.eye(4).expand(6, 1, 4, 4).clone()
    poses[:, :, 0, 3] = torch.arange(6)[:, None] * 0.006  # 0.3 m/s at 50 Hz.
    poses[-1, :, 0, 3] = 100.0  # Auto-reset must not look like fast locomotion.
    mask = torch.ones(6, 1, dtype=torch.bool)
    mask[-1] = False
    metrics = base_motion_metrics(poses, mask, command_xy=(0.3, 0.0))
    assert metrics["base_motion_samples"] == 4
    assert metrics["mean_base_velocity_body_m_s"] == pytest.approx([0.3, 0.0, 0.0])
    assert metrics["mean_planar_velocity_error_m_s"] < 1e-6
