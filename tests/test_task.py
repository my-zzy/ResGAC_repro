import pytest
import torch

from resgac.controllers.gac import GeometricAdmittanceController, compose_actions
from resgac.controllers.se3 import make_transform, pose_features, so3_exp
from resgac.tasks.commands import Commands
from resgac.tasks.curriculum import STAGES
from resgac.tasks.observations import (
    PRIVILEGED,
    TERMS,
    ObservationReflection,
    mirror_actions,
    observation_size,
    pack_observations,
)


def test_gac_dls_and_nullspace_analytic():
    current = torch.eye(4).expand(2, 4, 4).clone()
    desired = current.clone()
    desired[:, 0, 3] = 0.01
    jacobian = torch.cat((torch.eye(6), torch.zeros(6, 1)), -1).expand(2, 6, 7)
    q = torch.zeros(2, 7)
    q[:, -1] = 0.3
    controller = GeometricAdmittanceController()
    target = controller(current, desired, torch.zeros(2, 6), jacobian, q, torch.zeros_like(q))
    expected = torch.zeros_like(q)
    expected[:, 0] = 0.02 * 0.02 * 5000 * 0.01 / 1.5 / (1 + 0.0025)
    torch.testing.assert_close(target, expected)


def test_zero_residual_and_saturation_action_contract():
    raw = torch.zeros(4, 29)
    default = torch.randn_like(raw)
    nominal = torch.randn(4, 14)
    target, history = compose_actions(raw, nominal, default)
    torch.testing.assert_close(target[:, 15:], nominal)
    torch.testing.assert_close(target[:, :15], default[:, :15])
    assert not history[:, 15:].any()
    raw[:] = 5
    target, history = compose_actions(raw, nominal, default)
    torch.testing.assert_close(target[:, 15:] - nominal, torch.full_like(nominal, 0.75))
    assert (history[:, 15:] == 3).all()
    target, _ = compose_actions(raw, nominal, default, "decoupled")
    torch.testing.assert_close(target[:, 15:], nominal)


@pytest.mark.parametrize("method", ["resgac", "e2e", "decoupled"])
def test_mirroring_is_involution(method):
    for critic in (False, True):
        reflect = ObservationReflection(method, critic)
        x = torch.randn(6, len(reflect.index))
        torch.testing.assert_close(reflect(reflect(x)), x)
    action = torch.randn(5, 15 if method == "decoupled" else 29)
    torch.testing.assert_close(mirror_actions(mirror_actions(action)), action)
    if method == "e2e":
        assert observation_size(method) == 172
        assert observation_size(method, critic=True) == 181


def test_pose_reflection_matches_matrix_geometry():
    transform = make_transform(so3_exp(torch.randn(3, 2, 3)), torch.randn(3, 2, 3))
    obs = torch.zeros(3, 198)
    obs[:, :18] = pose_features(transform).flatten(1)
    M = torch.diag(torch.tensor([1.0, -1.0, 1.0]))
    mirrored = make_transform(M @ transform[:, [1, 0], :3, :3] @ M, (M @ transform[:, [1, 0], :3, 3, None]).squeeze(-1))
    torch.testing.assert_close(ObservationReflection()(obs)[:, :18], pose_features(mirrored).flatten(1))


def test_noise_before_scaling_and_critic_noise_free():
    values = {key: torch.zeros(128, width) for key, width, _, _ in TERMS + PRIVILEGED}
    observations = pack_observations(values)
    assert observations["policy"].shape == (128, 198)
    assert observations["critic"].shape == (128, 219)
    assert not observations["critic"].any()
    start = 0
    for _, width, scale, noise in TERMS:
        assert observations["policy"][:, start : start + width].abs().max() <= noise * scale + 1e-9
        start += width


def test_curriculum_ramp_endpoints():
    d = STAGES["D"]
    assert d.parameters(0)["position_sigma"] == 0.005
    assert d.parameters(40000)["position_sigma"] == pytest.approx(0.001)
    assert d.parameters(25000)["residual_weight"] == -0.05
    assert STAGES["F"].parameters(method="e2e")["position_l1"] == 0
    assert sum(s.iterations for s in STAGES.values()) == 210000


def test_command_rotation_and_partial_reset():
    fixed = torch.eye(4).expand(4, 2, 4, 4).clone()
    bank = fixed.clone()
    bank[:, :, :3, 3] = torch.randn(4, 2, 3) * 0.1
    bank[:, :, :3, :3] = so3_exp(torch.randn(4, 2, 3) * 0.2)
    c = Commands(fixed, bank, STAGES["B"])
    p = STAGES["B"].parameters()
    c.reset(torch.arange(4), p)
    for _ in range(80):
        c.advance(p)
    r = c.desired[..., :3, :3]
    torch.testing.assert_close(r.transpose(-1, -2) @ r, torch.eye(3).expand_as(r), atol=1e-6, rtol=1e-6)
    other = c.desired[1:].clone()
    c.reset(torch.tensor([0]), p)
    torch.testing.assert_close(c.desired[1:], other)


def test_gait_standing_symmetry_and_continuous_clock():
    fixed = torch.eye(4).expand(4, 2, 4, 4).clone()
    c = Commands(fixed, None, STAGES["A"], randomize_phase=False)
    p = STAGES["A"].parameters()
    c.reset(torch.arange(4), p)
    assert (c.phase == torch.pi).all()
    before = c.phase_clock.clone()
    c.advance(p)
    assert (c.phase == torch.pi).all()
    assert not torch.equal(c.phase_clock, before)
    c.velocity[:, 0] = 0.3
    c.advance(p)
    torch.testing.assert_close(c.phase, c.phase_clock)
    torch.testing.assert_close(c.phase.sin().sum(-1), torch.zeros(4), atol=1e-6, rtol=0)
