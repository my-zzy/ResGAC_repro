import pytest
import torch

from resgac.learning.fast_sac import FastSAC, SACConfig
from resgac.learning.networks import Actor, Critic, RunningNormalization, categorical_projection
from resgac.learning.replay import ReplayBuffer

torch.set_num_threads(2)


def test_published_network_sizes():
    assert sum(p.numel() for p in Actor().parameters()) == 275386
    assert sum(p.numel() for p in Critic().parameters()) == 1165258


def test_distributional_projection_conserves_mass_and_bootstraps():
    support = torch.linspace(-20, 20, 101)
    probability = torch.zeros(2, 3, 101)
    probability[..., 60] = 1  # value 4
    reward = torch.tensor([1.0, -4.0, 50.0])
    bootstrap = torch.tensor([1.0, 0.0, 0.0])
    projected = categorical_projection(probability, reward, bootstrap, 0.97, support)
    torch.testing.assert_close(projected.sum(-1), torch.ones(2, 3))
    torch.testing.assert_close((projected * support).sum(-1), torch.tensor([[4.88, -4.0, 20.0]]).expand(2, -1))
    assert (projected >= 0).all()


def test_running_statistics_match_population():
    x = torch.randn(101, 5) + 2
    norm = RunningNormalization(5)
    norm.update(x[:40])
    norm.update(x[40:])
    torch.testing.assert_close(norm.mean, x.mean(0))
    torch.testing.assert_close(norm.variance, x.var(0, unbiased=False))


def test_timeout_replay_uses_terminal_state_without_reset_leak():
    replay = ReplayBuffer(2, 2, 3, 4, 1, "cpu")
    obs = {"policy": torch.zeros(2, 3), "critic": torch.zeros(2, 4)}
    following = {k: torch.full_like(v, 9) for k, v in obs.items()}
    terminal = {k: torch.full_like(v, 5) for k, v in obs.items()}
    replay.add(
        obs,
        torch.zeros(2, 1),
        torch.ones(2),
        following,
        torch.tensor([True, False]),
        torch.tensor([False, True]),
        terminal,
    )
    sample = replay.sample(4)
    assert (sample["next_obs"] == 5).all()
    torch.testing.assert_close(sample["bootstrap"][0, :, 0], torch.tensor([0.0, 1.0, 0.0, 1.0]))


def test_sac_updates_checkpoint_and_export(tmp_path):
    torch.manual_seed(2)
    cfg = SACConfig(compile=False, mixed_precision=False, batch_size=8, policy_delay=1, optimizer_beta2=0.95)
    agent = FastSAC(cfg, "cpu")
    before = agent.actor.mean_head.weight.detach().clone()
    batch = {
        "obs": torch.randn(8, 198),
        "next_obs": torch.randn(8, 198),
        "critic": torch.randn(8, 219),
        "next_critic": torch.randn(8, 219),
        "action": torch.randn(8, 29).tanh(),
        "reward": torch.rand(8, 1),
        "bootstrap": torch.ones(8, 1),
    }
    metrics = agent.update(batch)
    assert all(torch.isfinite(v).all() for v in metrics.values())
    assert not torch.equal(before, agent.actor.mean_head.weight)
    agent.save(tmp_path / "checkpoint.pt", {"stage": "A"})
    restored = FastSAC(cfg, "cpu")
    assert restored.load(tmp_path / "checkpoint.pt") == {"stage": "A"}
    assert restored.actor_optimizer.param_groups[0]["betas"] == (0.9, 0.95)
    wrong_optimizer = FastSAC(SACConfig(compile=False, mixed_precision=False), "cpu")
    with pytest.raises(ValueError, match="optimizer beta2"):
        wrong_optimizer.load(tmp_path / "checkpoint.pt")
    input = torch.randn(3, 198)
    torch.testing.assert_close(agent.act(input, True)[0], restored.act(input, True)[0])
    exported = agent.export(tmp_path / "policy.ts")
    torch.testing.assert_close(exported(input), agent.act(input, True)[0])


def test_scaled_action_density_and_checkpoint_contract(tmp_path):
    from resgac.controllers.gac import compose_actions

    scales = [8.0] * 15 + [1.0] * 14
    unscaled = Actor()
    scaled = Actor(action_scales=scales)
    scaled.load_state_dict(unscaled.state_dict())
    obs = torch.randn(7, 198)
    torch.manual_seed(123)
    action, logp, mean = unscaled.sample(obs)
    torch.manual_seed(123)
    wide, wide_logp, wide_mean = scaled.sample(obs)
    torch.testing.assert_close(wide, action * torch.tensor(scales))
    torch.testing.assert_close(wide_mean, mean * torch.tensor(scales))
    torch.testing.assert_close(wide_logp, logp - torch.tensor(scales).log().sum())
    raw = torch.full((1, 29), 4.0)
    nominal, default = torch.zeros(1, 14), torch.zeros(1, 29)
    targets, _ = compose_actions(raw, nominal, default, bounds=torch.tensor(scales))
    torch.testing.assert_close(targets[:, :15], torch.ones(1, 15))
    torch.testing.assert_close(targets[:, 15:], torch.full((1, 14), 0.75))
    agent = FastSAC(SACConfig(compile=False, mixed_precision=False, action_scales=scales), "cpu")
    agent.save(tmp_path / "wide.pt")
    restored = FastSAC(agent.cfg, "cpu")
    restored.load(tmp_path / "wide.pt")
    torch.testing.assert_close(restored.act(obs, True)[0], agent.export(tmp_path / "wide.ts")(obs))
    import pytest

    with pytest.raises(ValueError, match="action scales differ"):
        FastSAC(SACConfig(compile=False, mixed_precision=False), "cpu").load(tmp_path / "wide.pt")
