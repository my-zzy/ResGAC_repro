"""Read Isaac Lab 3.0 PhysX data into the paper's kinematic conventions.

No Isaac Sim imports are needed to import this module. Instantiate the adapter
only after the articulation is initialized. Generalized velocities/columns are
[root-link world linear, root world angular, native-order joint velocities].
"""

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from resgac.assets.joints import LEFT_ARM_JOINTS, RIGHT_ARM_JOINTS, WRIST_BODIES, resolve_joint_order

from .frames import FrameKinematics, ReferenceFrame, reference_frame
from .relative_kinematics import relative_body_jacobian, root_com_to_link_columns, shift_twist, tool_kinematics
from .se3 import inverse, pose7_to_transform


@dataclass
class RelativeKinematics:
    reference: FrameKinematics
    eef_pose_r: Tensor  # (N, 2, 4, 4)
    body_jacobian: Tensor  # (N, 2, 6, 35), includes waist/base
    arm_jacobian: Tensor  # (N, 2, 6, 7), each arm's own columns
    body_twist: Tensor  # full simulation velocity
    actor_body_twist: Tensor  # base linear velocity omitted


@dataclass
class WorldKinematics:
    pelvis_pose_w: Tensor
    pelvis_jacobian_w: Tensor
    eef_pose_w: Tensor
    eef_jacobian_w: Tensor
    eef_twist_w: Tensor
    generalized_velocity: Tensor
    arm_columns: tuple[Tensor, Tensor]
    ground_height: float | Tensor

    def in_frame(self, frame: ReferenceFrame) -> RelativeKinematics:
        ref = reference_frame(self.pelvis_pose_w, self.pelvis_jacobian_w, frame, self.ground_height)
        jacobian = relative_body_jacobian(
            self.eef_pose_w, self.eef_jacobian_w, ref.pose_w[:, None], ref.jacobian_w[:, None]
        )
        arm_jacobian = torch.stack(
            (
                jacobian[:, 0].index_select(-1, self.arm_columns[0]),
                jacobian[:, 1].index_select(-1, self.arm_columns[1]),
            ),
            dim=1,
        )
        actor_velocity = self.generalized_velocity.clone()
        actor_velocity[:, :3] = 0
        return RelativeKinematics(
            reference=ref,
            eef_pose_r=inverse(ref.pose_w[:, None]) @ self.eef_pose_w,
            body_jacobian=jacobian,
            arm_jacobian=arm_jacobian,
            body_twist=(jacobian @ self.generalized_velocity[:, None, :, None]).squeeze(-1),
            actor_body_twist=(jacobian @ actor_velocity[:, None, :, None]).squeeze(-1),
        )


class IsaacLabKinematics:
    """G1 adapter with optional left/right wrist-to-tool transforms.

    The default EEF is each wrist_yaw_link origin. Identity tool transforms are
    explicit placeholders for physical tool calibration, not a claimed match
    to the paper's hardware tool frames.
    """

    def __init__(self, robot: Any, tool_transforms: Tensor | None = None, ground_height: float | Tensor = 0.0):
        resolve_joint_order(robot.joint_names)
        if robot.is_fixed_base or robot.num_base_dofs != 6 or robot.body_names[0] != "pelvis":
            raise ValueError("Expected a floating-base G1 with pelvis as its root body")
        self.robot = robot
        self.wrist_ids, names = robot.find_bodies(list(WRIST_BODIES), preserve_order=True)
        if tuple(names) != WRIST_BODIES:
            raise ValueError(f"Missing wrist bodies: {names}")
        self.arm_columns = tuple(
            torch.tensor([robot.joint_names.index(name) + 6 for name in arm], device=robot.device)
            for arm in (LEFT_ARM_JOINTS, RIGHT_ARM_JOINTS)
        )
        self.tool_transforms = tool_transforms
        self.ground_height = ground_height

    def capture(self) -> WorldKinematics:
        data = self.robot.data
        # Pose access refreshes PhysX forward kinematics following manual writes.
        poses = pose7_to_transform(data.body_link_pose_w.torch)
        native_jacobians = data.body_link_jacobian_w.torch
        root_pose = poses[:, 0]
        root_com_offset_w = (root_pose[:, :3, :3] @ data.body_com_pos_b.torch[:, 0, :, None]).squeeze(-1)
        jacobians = root_com_to_link_columns(native_jacobians, root_com_offset_w[:, None])
        wrists = poses[:, self.wrist_ids]
        wrist_jacobians = jacobians[:, self.wrist_ids]
        tools = self.tool_transforms
        if tools is None:
            tools = torch.eye(4, dtype=poses.dtype, device=poses.device).expand(2, 4, 4)
        else:
            tools = tools.to(device=poses.device, dtype=poses.dtype)
            if tools.shape != (2, 4, 4):
                raise ValueError("tool_transforms must have shape (2, 4, 4), left then right")
        eef_pose, eef_jacobian = tool_kinematics(wrists, wrist_jacobians, tools)
        offset_w = eef_pose[..., :3, 3] - wrists[..., :3, 3]
        eef_twist = shift_twist(data.body_link_vel_w.torch[:, self.wrist_ids], offset_w)
        velocity = torch.cat((data.root_link_vel_w.torch, data.joint_vel.torch), dim=-1)
        return WorldKinematics(
            pelvis_pose_w=root_pose,
            pelvis_jacobian_w=jacobians[:, 0],
            eef_pose_w=eef_pose,
            eef_jacobian_w=eef_jacobian,
            eef_twist_w=eef_twist,
            generalized_velocity=velocity,
            arm_columns=self.arm_columns,
            ground_height=self.ground_height,
        )
