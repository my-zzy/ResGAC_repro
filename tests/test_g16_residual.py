import torch

from resgac.learning.fast_sac import FastSAC, SACConfig
from resgac.tasks.curriculum import STAGES
from resgac.tasks.g16_residual import LOWER_INDICES, G16Commands, compare_results, compose_g16_targets, parameters
from resgac.tasks.observations import mirror_actions


def test_arm_actions_cannot_override_walker_or_waist_yaw():
    default = torch.randn(3, 29)
    lower = torch.randn(3, 14) * 2  # Include values outside the old +/-0.25 mapping.
    nominal = torch.randn(3, 14)
    zero, history = compose_g16_targets(default, lower, nominal, torch.zeros(3, 14))
    torch.testing.assert_close(zero[:, list(LOWER_INDICES)], lower)
    torch.testing.assert_close(zero[:, 15:], nominal)
    assert not history[:, 15:].any()
    for action in (-10 * torch.ones(3, 14), 10 * torch.ones(3, 14), torch.randn(3, 14)):
        target, history = compose_g16_targets(default, lower, nominal, action)
        torch.testing.assert_close(target[:, :15], zero[:, :15])
        torch.testing.assert_close(target[:, 15:] - nominal, 0.25 * action.clamp(-1, 1))
        torch.testing.assert_close(history[:, :15], zero[:, :15])
    # Waist yaw is the one non-arm joint outside G16's fourteen outputs.
    remaining = sorted(set(range(15)) - set(LOWER_INDICES))
    assert remaining == [12]
    torch.testing.assert_close(zero[:, remaining], default[:, remaining])


def test_g16_arm_learning_update_reload_export_and_no_synthetic_mirrors(tmp_path):
    cfg = SACConfig(
        method="g16_residual",
        compile=False,
        mixed_precision=False,
        symmetry_augmentation=False,
        batch_size=8,
        policy_delay=1,
    )
    agent = FastSAC(cfg, "cpu")
    assert agent.action_dim == 14
    obs = torch.randn(8, agent.actor_dim)
    assert not agent.act(obs, deterministic=True)[0].any()  # Starts at nominal GAC.
    batch = {
        "obs": obs,
        "next_obs": obs + 0.1,
        "critic": torch.randn(8, agent.critic_dim),
        "next_critic": torch.randn(8, agent.critic_dim),
        "action": torch.randn(8, 14).tanh(),
        "reward": torch.rand(8, 1),
        "bootstrap": torch.ones(8, 1),
    }
    assert agent.prepare(batch)["obs"].shape[0] == 8
    metrics = agent.update(batch)
    assert all(torch.isfinite(x) for x in metrics.values())
    assert metrics["critic_symmetry"] == metrics["actor_symmetry"] == 0
    assert agent.act(obs, deterministic=True)[0].abs().max() > 0
    agent.save(tmp_path / "arms.pt", {"variant": "g16_residual_v1"})
    restored = FastSAC(cfg, "cpu")
    restored.load(tmp_path / "arms.pt")
    expected = agent.act(obs, deterministic=True)[0]
    torch.testing.assert_close(restored.act(obs, deterministic=True)[0], expected)
    torch.testing.assert_close(agent.export(tmp_path / "arms.ts")(obs), expected)
    torch.testing.assert_close(mirror_actions(mirror_actions(expected)), expected)


def test_procedural_commands_respect_bounds_and_partial_resets():
    fixed = torch.eye(4).expand(32, 2, 4, 4).clone()
    c = G16Commands(fixed, None, STAGES["C"], randomize_phase=False)
    c.reset(torch.arange(32), parameters())
    assert (c.velocity.abs() <= 0.3).all()
    for _ in range(350):
        c.advance(parameters())
        assert (c.desired[..., :3, 3].abs() <= torch.tensor([0.06, 0.04, 0.04]) + 1e-6).all()
    before = c.desired[1:].clone()
    c.reset(torch.tensor([0]), parameters())
    torch.testing.assert_close(c.desired[1:], before)
    rotation = c.desired[..., :3, :3]
    torch.testing.assert_close(
        rotation.transpose(-1, -2) @ rotation, torch.eye(3).expand_as(rotation), atol=1e-6, rtol=1e-6
    )


def test_better_hands_cannot_pass_with_lost_walking():
    import copy

    nominal = {
        "survival_fraction": 1.0,
        "position_mm_mean": 20.0,
        "orientation_deg_mean": 1.5,
        "trials": [
            {
                "command": [0.3, 0, 0],
                "mean_base_velocity_body_m_s": [0.22, 0, 0],
                "foot_contact_fraction": [0.66, 0.66],
                "foot_height_peak_to_peak_m": [0.06, 0.06],
            }
        ],
    }
    residual = copy.deepcopy(nominal)
    residual["position_mm_mean"] = 15.0
    assert compare_results(nominal, residual)["passed"]
    residual["trials"][0]["mean_base_velocity_body_m_s"][0] = 0.01
    assert not compare_results(nominal, residual)["passed"]
    residual["trials"][0]["mean_base_velocity_body_m_s"][0] = 0.22
    residual["trials"][0]["foot_contact_fraction"] = [1, 1]
    assert not compare_results(nominal, residual)["passed"]


def test_envelope_changes_preserve_checkpoint_control_contract():
    from resgac.tasks.g16_robustness import compatible_control, profile_dict

    saved = {
        "walker_sha256": "abc",
        "residual_scale_rad": 0.25,
        "frame": "H0",
        "gac_integration": "explicit",
        "control_dt": 0.02,
        "physics_dt": 0.005,
    }
    varied = {**saved, "robustness": profile_dict("mild"), "domain_randomization": True}
    assert compatible_control(saved, varied)
    for key, value in (
        ("walker_sha256", "different"),
        ("residual_scale_rad", 0.75),
        ("control_dt", 0.01),
        ("frame", "P"),
    ):
        assert not compatible_control(saved, {**varied, key: value})
