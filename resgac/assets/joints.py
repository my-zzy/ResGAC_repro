"""Named action contract, independent of USD/PhysX articulation ordering.

Actions use legs, waist, left arm, right arm. All simulator indexing is resolved
from names; never assume this is the asset's native order.
"""

from collections.abc import Sequence

LEG_JOINTS = tuple(
    f"{side}_{joint}_joint"
    for side in ("left", "right")
    for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
)
WAIST_JOINTS = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
LEFT_ARM_JOINTS = tuple(
    f"left_{joint}_joint"
    for joint in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
)
RIGHT_ARM_JOINTS = tuple(name.replace("left_", "right_", 1) for name in LEFT_ARM_JOINTS)
ARM_JOINTS = LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS
OTHER_JOINTS = LEG_JOINTS + WAIST_JOINTS
ACTION_JOINTS = OTHER_JOINTS + ARM_JOINTS
FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
WRIST_BODIES = ("left_wrist_yaw_link", "right_wrist_yaw_link")


def resolve_joint_order(joint_names: Sequence[str]) -> list[int]:
    """Validate the exact hands-free 29-DoF model and return action-to-sim indices."""
    if len(set(joint_names)) != len(joint_names):
        raise ValueError("The articulation contains duplicate joint names")
    missing = set(ACTION_JOINTS) - set(joint_names)
    extra = set(joint_names) - set(ACTION_JOINTS)
    if missing or extra:
        raise ValueError(f"Expected the 29-DoF G1 without hands; missing={sorted(missing)}, extra={sorted(extra)}")
    lookup = {name: index for index, name in enumerate(joint_names)}
    return [lookup[name] for name in ACTION_JOINTS]
