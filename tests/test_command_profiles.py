import math

import pytest
import torch

from resgac.tasks.command_profiles import (
    command_categories,
    command_profile_definition,
    resolve_command_profile,
    sample_velocity_commands,
)
from resgac.tasks.commands import Commands
from resgac.tasks.curriculum import STAGES
from resgac.tasks.directional_evaluation import directional_review, heading_drift
from resgac.tasks.locomotion_metrics import REQUIRED_COMMANDS


@pytest.mark.parametrize("stage", list("ABCDEF"))
def test_legacy_sampling_and_rng_are_unchanged(stage):
    p = STAGES[stage].parameters()
    torch.manual_seed(83)
    expected = (2 * torch.rand(4096, 3) - 1) * torch.tensor(p["velocity"])
    sample = torch.rand(4096)
    stand = sample < p["stand_probability"]
    turn = (sample >= p["stand_probability"]) & (sample < p["stand_probability"] + p["turn_probability"])
    expected[stand] = 0
    expected[turn, :2] = 0
    expected_rng = torch.random.get_rng_state()
    torch.manual_seed(83)
    actual = sample_velocity_commands(4096, p, torch.zeros(1, 3))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(torch.random.get_rng_state(), expected_rng)


def test_balanced_coverage_bounds_and_sign_symmetry():
    torch.manual_seed(104729)
    p = STAGES["C"].parameters()
    commands = sample_velocity_commands(100000, p, torch.zeros(1, 3), "balanced_c")
    categories = command_categories(commands)
    fractions = torch.bincount(categories, minlength=5) / len(commands)
    torch.testing.assert_close(fractions, torch.full((5,), 0.2), atol=0.004, rtol=0)
    assert (commands.abs() <= torch.tensor(p["velocity"])).all()
    for category, axis in ((1, 0), (2, 1), (3, 2)):
        assert (commands[categories == category, axis] > 0).float().mean().item() == pytest.approx(0.5, abs=0.012)
    assert (commands[categories == 2, 2] == 0).all()


def test_balanced_sampling_does_not_change_other_command_draws_or_partial_resets():
    fixed = torch.eye(4).expand(64, 2, 4, 4).clone()
    p = STAGES["C"].parameters()
    results = []
    for profile in ("baseline", "balanced_c"):
        c = Commands(fixed, None, STAGES["C"], command_profile=profile)
        torch.manual_seed(982)
        c.reset(torch.arange(64), p)
        results.append((c.height.clone(), c.duration.clone(), c.phase_clock.clone(), torch.random.get_rng_state()))
        previous = c.velocity.clone()
        c.resample(torch.tensor([1, 7]), p)
        others = torch.ones(64, dtype=torch.bool)
        others[[1, 7]] = False
        torch.testing.assert_close(c.velocity[others], previous[others], rtol=0, atol=0)
    for a, b in zip(*results, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_command_profile_inheritance_and_scope():
    assert resolve_command_profile(metadata={"stage": "C"}) == "baseline"
    metadata = {"command_profile": "balanced_c", "command_profile_definition": command_profile_definition("balanced_c")}
    assert resolve_command_profile(metadata=metadata) == "balanced_c"
    assert resolve_command_profile("baseline", metadata) == "baseline"
    metadata["command_profile_definition"]["probabilities"]["standing"] = 0.4
    with pytest.raises(ValueError, match="recorded definition"):
        resolve_command_profile(metadata=metadata)
    assert command_profile_definition("balanced_c")["probabilities"]["standing"] == 0.2
    with pytest.raises(ValueError, match="restricted to Stage C"):
        sample_velocity_commands(10, STAGES["D"].parameters(), torch.zeros(1, 3), "balanced_c")


def test_heading_excursion_unwraps_angles_and_excludes_reset_jump():
    yaw = torch.tensor([0.0, 175, 185, 195, 175, -40]) * math.pi / 180
    pose = torch.eye(4).repeat(len(yaw), 1, 1)
    pose[:, 0, 0] = pose[:, 1, 1] = yaw.cos()
    pose[:, 1, 0] = yaw.sin()
    pose[:, 0, 1] = -yaw.sin()
    result = heading_drift(pose, torch.tensor([False, True, True, True, True, False]))
    assert result["heading_change_deg"] == pytest.approx(0, abs=1e-4)
    assert result["peak_heading_excursion_deg"] == pytest.approx(20, abs=1e-4)
    assert result["valid_motion_seconds"] == pytest.approx(0.06)


def test_targeted_d_coverage_heading_gate_and_unchanged_other_command_draws():
    p = STAGES["D"].parameters(24999)
    torch.manual_seed(104729)
    commands = sample_velocity_commands(100000, p, torch.zeros(1, 3), "targeted_d")
    categories = command_categories(commands)
    torch.testing.assert_close(
        torch.bincount(categories, minlength=5) / len(commands),
        torch.tensor([0.2, 0.2, 0.3, 0.05, 0.25]),
        atol=0.004,
        rtol=0,
    )
    assert (commands.abs() <= torch.tensor(p["velocity"])).all()
    for category, axis in ((1, 0), (2, 1), (3, 2)):
        assert (commands[categories == category, axis] > 0).float().mean().item() == pytest.approx(0.5, abs=0.015)
    eligible = (commands[:, :2].norm(dim=-1) > 0.05) & (commands[:, 2].abs() < 0.03)
    assert eligible.float().mean().item() == pytest.approx(0.475, abs=0.007)
    fixed = torch.eye(4).expand(64, 2, 4, 4).clone()
    workspace = torch.eye(4).expand(10, 2, 4, 4).clone()
    workspace[..., :3, 3] = torch.tensor([0.1, 0.1, 0.2])
    results = []
    for profile in ("baseline", "targeted_d"):
        c = Commands(fixed, workspace, STAGES["D"], command_profile=profile)
        torch.manual_seed(982)
        c.reset(torch.arange(64), p)
        results.append(
            (c.height.clone(), c.duration.clone(), c.phase_clock.clone(), c.end.clone(), torch.random.get_rng_state())
        )
    for a, b in zip(*results, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    metadata = {"command_profile": "targeted_d", "command_profile_definition": command_profile_definition("targeted_d")}
    assert resolve_command_profile(metadata=metadata) == "targeted_d"
    with pytest.raises(ValueError, match="restricted to Stage D"):
        sample_velocity_commands(10, STAGES["C"].parameters(), torch.zeros(1, 3), "targeted_d")


def test_directional_targets_reject_slow_incomplete_and_short_trials():
    rows = []
    for command in REQUIRED_COMMANDS:
        rows.append(
            {
                "command": command,
                "survived": True,
                "velocity_along_command_m_s": 0.25,
                "mean_yaw_rate_rad_s": math.copysign(0.25, command[2]),
                "checks": {"alternating_steps": True, "standing_drift": True},
            }
        )
    report = {
        "trials": [{"command": c} for c in REQUIRED_COMMANDS],
        "locomotion_trials": rows,
        "locomotion_acceptance": {"passed": True},
    }
    trace = {
        "pelvis_world": torch.eye(4).expand(3000, 7, 4, 4).clone(),
        "mask": torch.ones(3000, 7, dtype=torch.bool),
    }
    trace["mask"][:50] = False
    assert directional_review(report, trace)["engineering_acceptance"]["passed"]
    rows[1]["velocity_along_command_m_s"] = 0.23
    reviewed = directional_review(report, trace)
    assert not reviewed["engineering_acceptance"]["passed"]
    assert reviewed["debug_acceptance"]["passed"]  # The old permissive gate remains separate.
    rows[1]["velocity_along_command_m_s"] = 0.25
    short = {key: value[:1000] for key, value in trace.items()}
    assert not directional_review(report, short)["engineering_acceptance"]["passed"]
    rows.pop()
    assert directional_review(report, trace)["engineering_acceptance"]["missing_commands"]
