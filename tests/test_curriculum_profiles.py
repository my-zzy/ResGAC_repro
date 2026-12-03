import json
from types import SimpleNamespace

import pytest
import torch

from resgac.tasks.commands import Commands
from resgac.tasks.curriculum import STAGES
from resgac.tasks.curriculum_profiles import (
    curriculum_profile_definition,
    resolve_curriculum_profile,
    restore_curriculum_cfg,
    stage_parameters,
)
from resgac.tasks.reward_profiles import apply_reward_profile


@pytest.mark.parametrize("name", list("ABCDEF"))
def test_baseline_curriculum_preserves_every_original_parameter(name):
    for iteration in (0, 5000, 10000, 25000, 40000, 50000):
        assert stage_parameters(name, iteration) == STAGES[name].parameters(iteration)
    if name == "C":
        for reward in ("tracking", "smoothing", "combined"):
            assert stage_parameters(name, reward_profile=reward) == apply_reward_profile(
                STAGES[name].parameters(), reward
            )


def test_gradual_d_endpoints_scope_and_unmodified_hand_reward_schedule():
    for iteration, velocity, height, scale, bound in (
        (0, (0.3, 0.3, 0.5), (0.68, 0.78), (0.85, 1.15), 0.1),
        (5000, (0.3, 0.3, 0.5), (0.68, 0.78), (0.85, 1.15), 0.1),
        (15000, (0.5, 0.5, 0.6), (0.615, 0.79), (0.775, 1.225), 0.4),
        (25000, (0.7, 0.7, 0.7), (0.55, 0.80), (0.7, 1.3), 0.7),
        (50000, (0.7, 0.7, 0.7), (0.55, 0.80), (0.7, 1.3), 0.7),
    ):
        p = stage_parameters("D", iteration, curriculum_profile="gradual_d")
        assert p["velocity"] == pytest.approx(velocity)
        assert p["height"] == pytest.approx(height)
        assert p["initial_scale"] == pytest.approx(scale)
        assert p["bound_weight"] == pytest.approx(bound)
        assert p["velocity_sigma"] == p["yaw_velocity_sigma"] == 0.1
        original = STAGES["D"].parameters(iteration)
        overrides = {"velocity", "height", "initial_scale", "bound_weight", "velocity_sigma", "yaw_velocity_sigma"}
        assert {k: v for k, v in p.items() if k not in overrides} == {
            k: v for k, v in original.items() if k not in overrides
        }
    with pytest.raises(ValueError, match="requires Stage D"):
        stage_parameters("C", curriculum_profile="gradual_d")
    with pytest.raises(ValueError, match="requires Stage D"):
        stage_parameters("D", method="e2e", curriculum_profile="gradual_d")


def test_profile_and_position_are_restored_without_silent_definition_drift():
    assert resolve_curriculum_profile(metadata={}) == "baseline"
    metadata = json.loads(
        json.dumps(
            {
                "curriculum_profile": "gradual_d",
                "curriculum_profile_definition": curriculum_profile_definition("gradual_d"),
                "stage_iteration": 15000,
                "parameter_iteration": 14999,
            }
        )
    )
    cfg = SimpleNamespace()
    restore_curriculum_cfg(cfg, metadata)
    assert cfg.curriculum_profile == "gradual_d" and cfg.stage_iteration == 14999
    assert resolve_curriculum_profile("baseline", metadata) == "baseline"
    metadata["curriculum_profile_definition"]["start"]["bound_weight"] = 0.5
    with pytest.raises(ValueError, match="recorded definition"):
        restore_curriculum_cfg(cfg, metadata)
    assert curriculum_profile_definition("gradual_d")["start"]["bound_weight"] == 0.1
    restore_curriculum_cfg(cfg, {"stage_iteration": 35000})
    assert cfg.curriculum_profile == "baseline" and cfg.stage_iteration == 34999


def test_gradual_d_changes_target_extent_but_preserves_sampling_and_rng():
    fixed = torch.eye(4).expand(256, 2, 4, 4).clone()
    bank = torch.eye(4).expand(10, 2, 4, 4).clone()
    bank[..., :3, 3] = torch.tensor([0.2, -0.1, 0.3])
    outputs = []
    for profile in ("baseline", "gradual_d"):
        p = stage_parameters("D", curriculum_profile=profile)
        c = Commands(fixed, bank, STAGES["D"])
        torch.manual_seed(891)
        c.reset(torch.arange(256), p)
        outputs.append((c, torch.random.get_rng_state()))
        assert (c.velocity.abs() <= torch.tensor(p["velocity"])).all()
        assert ((c.height >= p["height"][0]) & (c.height <= p["height"][1])).all()
    original, adapted = outputs[0][0], outputs[1][0]
    torch.testing.assert_close(original.duration, adapted.duration, atol=0, rtol=0)
    torch.testing.assert_close(original.phase_clock, adapted.phase_clock, atol=0, rtol=0)
    assert torch.equal(outputs[0][1], outputs[1][1])
    torch.testing.assert_close(adapted.end[..., :3, 3], original.end[..., :3, 3] / 7)


def test_frozen_d25k_keeps_exact_checkpoint_parameters_through_training_and_restore():
    expected = STAGES["D"].parameters(24999)
    for iteration in (0, 25000, 27500, 30000, 35000, 50000):
        assert stage_parameters("D", iteration, curriculum_profile="frozen_d25k") == expected
    assert expected["position_sigma"] == pytest.approx(0.00260016)
    assert expected["velocity_sigma"] == pytest.approx(0.175005)
    metadata = json.loads(
        json.dumps(
            {
                "curriculum_profile": "frozen_d25k",
                "curriculum_profile_definition": curriculum_profile_definition("frozen_d25k"),
                "stage_iteration": 35000,
                "parameter_iteration": 34999,
            }
        )
    )
    cfg = SimpleNamespace()
    restore_curriculum_cfg(cfg, metadata)
    assert stage_parameters("D", cfg.stage_iteration, curriculum_profile=cfg.curriculum_profile) == expected
    with pytest.raises(ValueError, match="requires Stage D"):
        stage_parameters("E", curriculum_profile="frozen_d25k")
    metadata["curriculum_profile_definition"]["parameter_iteration"] = 25000
    with pytest.raises(ValueError, match="recorded definition"):
        restore_curriculum_cfg(cfg, metadata)
