import torch

from resgac.tasks.locomotion_metrics import locomotion_acceptance, locomotion_trial


def synthetic_trace(moving=True, feet=True):
    ticks = torch.arange(1000)
    pose = torch.eye(4).repeat(1000, 1, 1, 1)
    if moving:
        pose[:, 0, 0, 3] = ticks * 0.02 * 0.3
    phase = ticks % 50
    left = phase < 25
    height = torch.full((1000, 1, 2), 0.036)
    force = torch.full_like(height, 200.0)
    if feet:
        height[left, 0, 1] = 0.09
        height[~left, 0, 0] = 0.09
        force[left, 0, 1] = 0
        force[~left, 0, 0] = 0
    return {
        "pelvis_world": pose,
        "mask": torch.ones(1000, 1, dtype=torch.bool),
        "foot_height": height,
        "foot_force": force,
    }


def test_standing_sliding_and_stepping_are_distinguished():
    command = [0.3, 0, 0]
    assert not locomotion_trial(synthetic_trace(False, False), 0, command, True)["passed"]
    assert not locomotion_trial(synthetic_trace(True, False), 0, command, True)["passed"]
    assert not locomotion_trial(synthetic_trace(False, True), 0, command, True)["passed"]
    assert locomotion_trial(synthetic_trace(), 0, command, True)["passed"]
    assert not locomotion_trial(synthetic_trace(), 0, command, False)["passed"]
    assert not locomotion_trial(synthetic_trace(), 0, [-0.3, 0, 0], True)["passed"]


def test_reset_displacement_is_excluded_and_missing_commands_fail():
    trace = synthetic_trace(False, False)
    trace["pelvis_world"][500:, 0, 0, 3] = 100
    trace["mask"][500:] = False
    row = locomotion_trial(trace, 0, [0.3, 0, 0], False)
    assert row["mean_base_velocity_body_m_s"][0] == 0
    assert not row["passed"]
    acceptance = locomotion_acceptance([row])
    assert not acceptance["passed"] and acceptance["missing_commands"]
