# SPDX-License-Identifier: Apache-2.0
"""G16 source actuator/default-pose configuration; zero delay for evaluation.

Extracted from user-provided Humanoid-Scanner. See third_party/g16_sources.json.
Separate from the existing ResGAC training asset and checkpoint contract.
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg

from resgac.actuators.actuators_cfg import DelayedDCMotorCfg
from resgac.assets.g1 import G1_USD_PATH
from resgac.assets.joints import ARM_JOINTS, WAIST_JOINTS

ANKLE_JOINT_NAMES = [".*_ankle_pitch_joint", ".*_ankle_roll_joint"]
WAIST_JOINT_NAMES = list(WAIST_JOINTS)
ARM_JOINT_NAMES = list(ARM_JOINTS)

G16_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=G1_USD_PATH,
        # Disable hands to accelerate training.
        variants={"Physics": "PhysX", "left_hand": "None", "right_hand": "None"},
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),
    soft_joint_pos_limit_factor=0.9,
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.9),
        joint_pos={
            ".*_hip_pitch_joint": -0.10,
            ".*_knee_joint": 0.30,
            ".*_ankle_pitch_joint": -0.20,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        "legs": DelayedDCMotorCfg(
            joint_names_expr=[
                ".*_hip_yaw_joint",
                ".*_hip_roll_joint",
                ".*_hip_pitch_joint",
                ".*_knee_joint",
            ],
            effort_limit_sim={
                ".*_hip_yaw_joint": 88.0,
                ".*_hip_roll_joint": 88.0,
                ".*_hip_pitch_joint": 88.0,
                ".*_knee_joint": 139.0,
            },
            velocity_limit_sim={
                ".*_hip_yaw_joint": 32.0,
                ".*_hip_roll_joint": 32.0,
                ".*_hip_pitch_joint": 32.0,
                ".*_knee_joint": 20.0,
            },
            stiffness={
                ".*_hip_yaw_joint": 100.0,
                ".*_hip_roll_joint": 100.0,
                ".*_hip_pitch_joint": 100.0,
                ".*_knee_joint": 200.0,
            },
            damping={
                ".*_hip_yaw_joint": 2.5,
                ".*_hip_roll_joint": 2.5,
                ".*_hip_pitch_joint": 2.5,
                ".*_knee_joint": 5.0,
            },
            armature={
                ".*_hip_.*": 0.02,
                ".*_knee_joint": 0.02,
            },
            saturation_effort=180.0,
            min_delay=0,
            max_delay=0,
        ),
        "feet": DelayedDCMotorCfg(
            joint_names_expr=ANKLE_JOINT_NAMES,
            stiffness={
                ".*_ankle_pitch_joint": 20.0,
                ".*_ankle_roll_joint": 20.0,
            },
            damping={
                ".*_ankle_pitch_joint": 0.2,
                ".*_ankle_roll_joint": 0.1,
            },
            effort_limit_sim={
                ".*_ankle_pitch_joint": 50.0,
                ".*_ankle_roll_joint": 50.0,
            },
            velocity_limit_sim={
                ".*_ankle_pitch_joint": 37.0,
                ".*_ankle_roll_joint": 37.0,
            },
            armature=0.02,
            saturation_effort=80.0,
            min_delay=0,
            max_delay=0,
        ),
        "waist": DelayedDCMotorCfg(
            joint_names_expr=WAIST_JOINT_NAMES,
            effort_limit_sim={
                "waist_yaw_joint": 88.0,
                "waist_roll_joint": 50.0,
                "waist_pitch_joint": 50.0,
            },
            velocity_limit_sim={
                "waist_yaw_joint": 32.0,
                "waist_roll_joint": 37.0,
                "waist_pitch_joint": 37.0,
            },
            stiffness={
                "waist_yaw_joint": 300.0,
                "waist_roll_joint": 300.0,
                "waist_pitch_joint": 300.0,
            },
            damping={
                "waist_yaw_joint": 5.0,
                "waist_roll_joint": 5.0,
                "waist_pitch_joint": 5.0,
            },
            armature=0.02,
            saturation_effort=120.0,
            min_delay=0,
            max_delay=0,
        ),
        "arms": DelayedDCMotorCfg(
            joint_names_expr=ARM_JOINT_NAMES,
            effort_limit_sim={
                ".*_shoulder_pitch_joint": 25.0,
                ".*_shoulder_roll_joint": 25.0,
                ".*_shoulder_yaw_joint": 25.0,
                ".*_elbow_joint": 25.0,
                ".*_wrist_roll_joint": 25.0,
                ".*_wrist_pitch_joint": 5.0,
                ".*_wrist_yaw_joint": 5.0,
            },
            velocity_limit_sim={
                ".*_shoulder_pitch_joint": 37.0,
                ".*_shoulder_roll_joint": 37.0,
                ".*_shoulder_yaw_joint": 37.0,
                ".*_elbow_joint": 37.0,
                ".*_wrist_roll_joint": 37.0,
                ".*_wrist_pitch_joint": 22.0,
                ".*_wrist_yaw_joint": 22.0,
            },
            stiffness={
                ".*_shoulder_pitch_joint": 90.0,
                ".*_shoulder_roll_joint": 60.0,
                ".*_shoulder_yaw_joint": 20.0,
                ".*_elbow_joint": 60.0,
                ".*_wrist_.*_joint": 4.0,
            },
            damping={
                ".*_shoulder_pitch_joint": 2.0,
                ".*_shoulder_roll_joint": 1.0,
                ".*_shoulder_yaw_joint": 0.4,
                ".*_elbow_joint": 1.0,
                ".*_wrist_.*_joint": 0.2,
            },
            armature={
                ".*_shoulder_.*": 0.02,
                ".*_elbow_.*": 0.02,
                ".*_wrist_.*_joint": 0.02,
            },
            saturation_effort=40.0,
            min_delay=0,
            max_delay=0,
        ),
    },
)
