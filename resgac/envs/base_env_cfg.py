"""Step-1 simulation foundation; not the final ResGAC learning task."""

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils.configclass import configclass
from isaaclab_physx.physics import PhysxCfg

from resgac.assets.g1 import G1_CFG


@configclass
class G1SceneCfg(InteractiveSceneCfg):
    robot = G1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", update_period=0.005, history_length=4, track_air_time=True
    )
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=1500.0))


@configclass
class G1BaseEnvCfg(DirectRLEnvCfg):
    seed = 42
    decimation = 4
    episode_length_s = 20.0
    # Diagnostic q-relative / q-velocity observations, replaced in the RL step.
    observation_space = 58
    action_space = 29
    state_space = 0
    ui_window_class_type = None
    sim = sim_utils.SimulationCfg(
        dt=0.005,
        render_interval=4,
        physics=PhysxCfg(),
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0, restitution=0.0),
    )
    scene = G1SceneCfg(num_envs=1, env_spacing=20.0, replicate_physics=True)
    # Temporary direct joint-position offsets; GAC/residual composition is step 3/4.
    action_scale = 0.25
