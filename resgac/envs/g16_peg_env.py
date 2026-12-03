"""G16 arm-residual controller with the shared physical peg/bore benchmark."""

import torch

from resgac.tasks.peg import G16_FIXTURE_DISTANCE_M, G16_PEG_LENGTH_M

from .g16_residual_env import G16ResidualEnv
from .peg_env import PegGeometryMixin


class G16PegEnv(PegGeometryMixin, G16ResidualEnv):
    # At +30 mm tip depth, the wrist reaches its known feasible relaxed pose.
    # The evaluator first withdraws the peg 70 mm and verifies a free start.
    # The wrist collider extends 41.5 mm along +X. A 100 mm peg leaves
    # 13.5 mm wrist-to-fixture clearance at the requested 30 mm tip depth.
    peg_length = G16_PEG_LENGTH_M
    fixture_distance = G16_FIXTURE_DISTANCE_M

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
        if self.cfg.peg_initial_arm_q is None:
            raise ValueError("Generate a verified initial arm pose with prepare_g16_peg.py")
        q = self.robot.data.joint_pos.torch[ids].clone()
        q[:, self.action_joint_ids[15:]] = q.new_tensor(self.cfg.peg_initial_arm_q)
        self.robot.write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q), env_ids=ids)
        self.joint_targets[ids] = q
        self.robot.set_joint_position_target_index(target=q, env_ids=ids)

    def _compose_targets(self, default):
        if self.calibrating:
            default = default.clone()
            default[:, 15:] = default.new_tensor(self.cfg.peg_initial_arm_q)
        return super()._compose_targets(default)
