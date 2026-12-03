"""Catch wrong model variants and simulator-order assumptions without a GPU."""

import random

import pytest

from resgac.assets.joints import ACTION_JOINTS, ARM_JOINTS, OTHER_JOINTS, resolve_joint_order


def test_joint_order_survives_asset_reordering():
    names = list(ACTION_JOINTS)
    random.Random(17).shuffle(names)
    indices = resolve_joint_order(names)
    assert tuple(names[i] for i in indices) == ACTION_JOINTS
    assert len(ARM_JOINTS) == 14 and len(OTHER_JOINTS) == 15


@pytest.mark.parametrize(
    "names",
    [
        ACTION_JOINTS[:-1],
        (*ACTION_JOINTS, "left_hand_zero_joint"),
        (*ACTION_JOINTS[:-1], ACTION_JOINTS[0]),
    ],
)
def test_rejects_incompatible_models(names):
    with pytest.raises(ValueError):
        resolve_joint_order(names)
