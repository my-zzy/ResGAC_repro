import torch

from resgac.controllers.se3 import make_transform, so3_exp
from resgac.tasks.peg import G16_FIXTURE_DISTANCE_M, G16_PEG_LENGTH_M, peg_state


def test_peg_free_start_and_insertion_are_disjoint_and_need_clearance():
    fixture = torch.eye(4)
    wrist = torch.eye(4).repeat(4, 1, 1)
    wrist[:, 0, 3] = torch.tensor([-0.10, -0.05, -0.05, -0.05])
    wrist[2, 1, 3] = 0.006  # Six mm misses the five mm radial clearance.
    wrist[3, :3, :3] = so3_exp(torch.tensor([0.0, 0.5, 0.0]))
    state = peg_state(wrist, fixture)
    assert state["withdrawn"].tolist() == [True, False, False, False]
    assert state["inserted"].tolist() == [False, True, False, False]
    assert not (state["withdrawn"] & state["inserted"]).any()


def test_peg_geometry_is_invariant_to_world_pose():
    fixture = torch.eye(4)
    wrist = torch.eye(4).repeat(2, 1, 1)
    wrist[:, 0, 3] = torch.tensor([-0.10, -0.05])
    world = make_transform(so3_exp(torch.tensor([0.3, -0.2, 0.7])), torch.tensor([3.0, -4.0, 1.0]))
    before = peg_state(wrist, fixture)
    after = peg_state(world @ wrist, world @ fixture)
    for key in before:
        torch.testing.assert_close(before[key], after[key], atol=2e-6, rtol=2e-6)


def test_g16_tool_clears_measured_wrist_collider_at_insertion_target():
    # Actual right wrist collision vertices extend to x=41.5002 mm. The old
    # 80 mm peg put the ring's front face at x=35 mm, intersecting the wrist.
    wrist = torch.eye(4)
    fixture = torch.eye(4)
    fixture[0, 3] = G16_FIXTURE_DISTANCE_M
    assert G16_FIXTURE_DISTANCE_M - 0.015 - 0.0415002 > 0.01
    state = peg_state(wrist, fixture, length=G16_PEG_LENGTH_M)
    assert state["inserted"]
    torch.testing.assert_close(state["tip_depth"], torch.tensor(0.03))
