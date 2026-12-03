"""Read-only physical traces shared by the Stage C and frozen G16 evaluators."""

from resgac.controllers.se3 import quat_xyzw_to_matrix
from resgac.tasks.foot_geometry import foot_point


def tensor(value):
    return value.torch if hasattr(value, "torch") else value


class WalkingAudit:
    def __init__(self, env):
        self.env = env
        self.feet, _ = env.robot.find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)
        self.rows = {}

    def append(self):
        env = self.env
        d, ids = env.robot.data, env.action_joint_ids
        pose = tensor(d.body_link_pose_w)[:, self.feet]
        rotation = quat_xyzw_to_matrix(pose[..., 3:])
        point, velocity = foot_point(
            pose[..., :3],
            rotation,
            tensor(d.body_link_lin_vel_w)[:, self.feet],
            tensor(d.body_link_ang_vel_w)[:, self.feet],
            0.037,
        )
        root_rotation = quat_xyzw_to_matrix(tensor(d.root_link_quat_w))
        rt = root_rotation.transpose(-1, -2)
        values = {
            "foot_point_world": point,
            "foot_point_velocity_world": velocity,
            "foot_rotation_world": rotation,
            "foot_force_world": tensor(env.contacts.data.net_forces_w)[:, env.foot_sensor_ids],
            "joint_position": tensor(d.joint_pos)[:, ids],
            "joint_velocity": tensor(d.joint_vel)[:, ids],
            "joint_target": env.joint_targets[:, ids],
            "reported_applied_torque": tensor(d.applied_torque)[:, ids],
            "joint_effort_limit": tensor(d.joint_effort_limits)[:, ids],
            "velocity_body": (rt @ tensor(d.root_link_lin_vel_w)[..., None]).squeeze(-1),
            "omega_body": (rt @ tensor(d.root_link_ang_vel_w)[..., None]).squeeze(-1),
        }
        for key, value in values.items():
            self.rows.setdefault(key, []).append(value.detach().cpu().clone())

    def save(self, path):
        import torch

        torch.save({key: torch.stack(value) for key, value in self.rows.items()}, path)
