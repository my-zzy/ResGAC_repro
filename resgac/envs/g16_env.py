"""Physical-target evaluation environment for the supplied frozen G16 walker."""

import torch
from isaaclab.utils import configclass

from resgac.assets.g16 import G16_CFG

from .base_env import G1BaseEnv
from .base_env_cfg import G1BaseEnvCfg, G1SceneCfg


@configclass
class G16EnvCfg(G1BaseEnvCfg):
    scene = G1SceneCfg(robot=G16_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot"), num_envs=1, env_spacing=20.0)
    episode_length_s = 60.0


class G16Env(G1BaseEnv):
    """Actions are absolute joint radians in the repository's named policy order."""

    def _pre_physics_step(self, actions):
        if actions.shape != (self.num_envs, 29) or not torch.isfinite(actions).all():
            raise ValueError("Expected finite absolute targets [N,29]")
        self.actions.copy_(actions)
        self.joint_targets[:, self.action_joint_ids] = actions

    def _get_dones(self):
        world = self.kinematics.capture()
        height = world.pelvis_pose_w[:, 2, 3] - self.scene.env_origins[:, 2]
        gravity = -world.pelvis_pose_w[:, 2, :3]
        failed = (height < 0.35) | (gravity[:, :2].abs() > 0.85).any(-1)
        return failed, self.episode_length_buf >= self.max_episode_length
