"""Microduck Balance Board L0 — Fixed-Roller Pitch Seesaw.

The duck stands on a 22x16 cm board hinged along the Y axis (tilts front/back)
at z = 0.040 m (top surface z = 0.050 m).

Architecture:
  - Actor (exported ONNX): unified 65D sensor layout (BLIND to board angle;
    uses real robot IMU + joint encoders only, hot-swappable on real hardware).
  - Critic (training only): Asymmetric Actor-Critic — sees privileged seesaw
    pitch angle and angular velocity so the value function learns fast.
  - Rewards & Terminations: edit the YOUR TUNING ZONE block below to experiment!
"""

import math
import os
from copy import deepcopy
from pathlib import Path

import mujoco
import torch

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from mjlab_microduck import layout
from mjlab_microduck.robot.microduck_constants import (
    HOME_FRAME,
    MICRODUCK_WALK_ROBOT_CFG,
)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg

# =============================================================================
# === YOUR TUNING ZONE — Edit these values to experiment with RL physics! ===
# =============================================================================
UPRIGHT_WEIGHT = 2.5          # Keep Microduck trunk vertical (walking default was 2.0)
BOARD_FLAT_WEIGHT = 4.0       # Keep seesaw board horizontal (exp(-angle^2 / std^2))
BOARD_FLAT_STD_DEG = 8.0      # Tightness of board_flat Gaussian (smaller = stricter)
BOARD_ANG_VEL_WEIGHT = -0.15  # Penalize fast seesaw rocking/oscillation
FEET_ON_BOARD_WEIGHT = 0.2    # Reward keeping both feet planted on the seesaw
POSE_LEGS_WEIGHT = 0.1        # Gentle leg pose regularization (keep low so knees/ankles can absorb tilt!)
ACTION_RATE_WEIGHT = -0.15    # Penalize jerky target angle changes (smooths servo motion)

BOARD_MAX_TILT_DEG = 18.0     # Terminate episode if board tilts past +-20 deg
BOARD_INIT_TILT_DEG = 5.0     # Initial random board tilt at reset (+-deg; try 5.0 or 10.0 later!)
EPISODE_LENGTH_S = 15.0       # Max episode duration (seconds)

# Domain randomization toggles (keep gentle for L0, ramp up in L1/L2)
ENABLE_COM_RANDOMIZATION = True
ENABLE_MASS_INERTIA_RANDOMIZATION = True
ENABLE_JOINT_FRICTION_RANDOMIZATION = True
ENABLE_ARMATURE_RANDOMIZATION = True
ENABLE_IMU_ORIENTATION_RANDOMIZATION = True
ENABLE_ENCODER_BIAS = True
ENABLE_VELOCITY_PUSHES = False  # Turn True once L0 balances cleanly!

COM_RANDOMIZATION_RANGE = 0.003
MASS_INERTIA_RANDOMIZATION_RANGE = (0.95, 1.05)
JOINT_FRICTION_RANDOMIZATION_RANGE = (0.9, 1.1)
ARMATURE_RANDOMIZATION_RANGE = (0.9, 1.1)
IMU_ORIENTATION_RANDOMIZATION_ANGLE = 4.0
ENCODER_BIAS_RANGE = (-0.015, 0.015)
VELOCITY_PUSH_INTERVAL_S = (3.0, 6.0)
VELOCITY_PUSH_RANGE = (-0.15, 0.15)
# =============================================================================

_SEESAW_XML = Path(os.path.dirname(__file__)).parent / "robot" / "microduck" / "seesaw.xml"
assert _SEESAW_XML.exists(), f"Seesaw XML not found: {_SEESAW_XML}"

BOARD_TOP_Z = 0.050            # Top surface of seesaw board (0.040 hinge + 0.010 thickness)
ROBOT_SPAWN_Z = 0.120 + BOARD_TOP_Z  # 0.170 m (HOME trunk height above board top)

_LEG_JOINTS = tuple(layout.LEGS)
_NECK_JOINTS = tuple(layout.NECK)


def _get_seesaw_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(_SEESAW_XML))


MICRODUCK_SEESAW_CFG = EntityCfg(
    spec_fn=_get_seesaw_spec,
    init_state=EntityCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        rot=(1.0, 0.0, 0.0, 0.0),
        joint_pos={"seesaw_pitch": 0.0},
        joint_vel={"seesaw_pitch": 0.0},
    ),
)


# ── Custom MDP functions for the seesaw task ─────────────────────────────────

def seesaw_state_obs(env: ManagerBasedRlEnv, asset_name: str = "seesaw") -> torch.Tensor:
    """Privileged critic observation: [board_pitch_rad, board_pitch_vel_rad_s]."""
    seesaw = env.scene[asset_name]
    angle = seesaw.data.joint_pos[:, 0:1]
    vel = seesaw.data.joint_vel[:, 0:1]
    return torch.cat([angle, vel], dim=-1)


def board_flat_reward(
    env: ManagerBasedRlEnv,
    std_rad: float,
    asset_name: str = "seesaw",
) -> torch.Tensor:
    """Gaussian reward = 1.0 when board pitch == 0, decaying with std_rad."""
    angle = env.scene[asset_name].data.joint_pos[:, 0]
    return torch.exp(-(angle ** 2) / (std_rad ** 2))


def board_ang_vel_l2(
    env: ManagerBasedRlEnv,
    asset_name: str = "seesaw",
) -> torch.Tensor:
    """Squared angular velocity of the seesaw (penalizes rocking)."""
    vel = env.scene[asset_name].data.joint_vel[:, 0]
    return vel ** 2


def both_feet_on_board_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_board_contact",
) -> torch.Tensor:
    """Fraction of feet (0.0, 0.5, or 1.0) currently contacting the seesaw board."""
    sensor = env.scene[sensor_name]
    found = (sensor.data.found > 0).float()
    return found.mean(dim=-1)


def board_tilted_too_far(
    env: ManagerBasedRlEnv,
    max_tilt_rad: float,
    asset_name: str = "seesaw",
) -> torch.Tensor:
    """Terminate if |board_pitch| exceeds max_tilt_rad."""
    angle = env.scene[asset_name].data.joint_pos[:, 0]
    return torch.abs(angle) > max_tilt_rad


def robot_fell_off_board(
    env: ManagerBasedRlEnv,
    min_z: float = 0.145,
) -> torch.Tensor:
    """Terminate if trunk drops too low (slipped off the seesaw)."""
    robot = env.scene["robot"]
    trunk_z = robot.data.root_link_pos_w[:, 2]
    return trunk_z < min_z


def reset_robot_and_seesaw(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    init_tilt_deg: float = 0.0,
) -> None:
    """Place Microduck squarely on top of the seesaw and reset seesaw angle."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n = len(env_ids)
    if n == 0:
        return

    # 1. Reset seesaw pitch to U(-init_tilt, +init_tilt)
    seesaw = env.scene["seesaw"]
    max_rad = math.radians(abs(init_tilt_deg))
    if max_rad > 0.0:
        init_angle = (torch.rand((n, 1), device=env.device) * 2.0 - 1.0) * max_rad
    else:
        init_angle = torch.zeros((n, 1), device=env.device)
    init_vel = torch.zeros((n, 1), device=env.device)
    seesaw.write_joint_state_to_sim(init_angle, init_vel, env_ids=env_ids)

    # 2. Place robot centered directly above the seesaw at (0, 0, ROBOT_SPAWN_Z)
    #    (each MuJoCo Warp world is isolated and has its fixed seesaw at (0, 0, 0)).
    robot = env.scene["robot"]
    root_pose = torch.zeros((n, 7), device=env.device)
    root_pose[:, 0] = 0.0
    root_pose[:, 1] = 0.0
    root_pose[:, 2] = ROBOT_SPAWN_Z
    root_pose[:, 3] = 1.0  # identity quaternion (w=1, x=y=z=0 -> facing +X)
    root_vel = torch.zeros((n, 6), device=env.device)
    robot.write_root_link_pose_to_sim(root_pose, env_ids=env_ids)
    robot.write_root_link_velocity_to_sim(root_vel, env_ids=env_ids)


# ── Environment config builder ───────────────────────────────────────────────

def make_microduck_balance_board_l0_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    feet_board_cfg = ContactSensorCfg(
        name="feet_board_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=r"^(left|right)_foot_collision$",
            entity="robot",
        ),
        secondary=ContactMatch(
            mode="geom",
            pattern=r"^board_geom$",
            entity="seesaw",
        ),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
    )

    self_collision_cfg = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )

    foot_frictions_geom_names = ("left_foot_collision", "right_foot_collision")

    cfg = make_velocity_env_cfg()

    # Robot MUST stay first entity; seesaw is second entity.
    robot_cfg = deepcopy(MICRODUCK_WALK_ROBOT_CFG)
    robot_cfg.init_state = deepcopy(HOME_FRAME)
    robot_cfg.init_state.pos = (0.0, 0.0, ROBOT_SPAWN_Z)

    cfg.scene.entities = {
        "robot": robot_cfg,
        "seesaw": MICRODUCK_SEESAW_CFG,
    }
    cfg.scene.sensors = (feet_board_cfg, self_collision_cfg)
    cfg.viewer.body_name = "trunk_base"
    cfg.episode_length_s = EPISODE_LENGTH_S
    cfg.sim.nconmax = 40

    # Actions
    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = 1.0

    # ── Rewards: remove walking-only terms ────────────────────────────────────
    for name in [
        "track_linear_velocity",
        "track_angular_velocity",
        "air_time",
        "foot_clearance",
        "foot_swing_height",
        "foot_slip",
        "pose",
        "soft_landing",
    ]:
        cfg.rewards.pop(name, None)

    # Core balance rewards (driven by YOUR TUNING ZONE)
    cfg.rewards["upright"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["upright"].weight = UPRIGHT_WEIGHT
    cfg.rewards["upright"].params["std"] = math.sqrt(0.05)

    cfg.rewards["board_flat"] = RewardTermCfg(
        func=board_flat_reward,
        weight=BOARD_FLAT_WEIGHT,
        params={"std_rad": math.radians(BOARD_FLAT_STD_DEG), "asset_name": "seesaw"},
    )
    cfg.rewards["board_ang_vel"] = RewardTermCfg(
        func=board_ang_vel_l2,
        weight=BOARD_ANG_VEL_WEIGHT,
        params={"asset_name": "seesaw"},
    )
    cfg.rewards["feet_on_board"] = RewardTermCfg(
        func=both_feet_on_board_reward,
        weight=FEET_ON_BOARD_WEIGHT,
        params={"sensor_name": feet_board_cfg.name},
    )

    # Gentle pose guidance (low weight + wide std so legs can flex to balance!)
    cfg.rewards["pose_legs"] = RewardTermCfg(
        func=microduck_mdp.pose_target_match,
        weight=POSE_LEGS_WEIGHT,
        params={"std": 0.5, "joint_indices": _LEG_JOINTS, "target_overrides": None},
    )
    cfg.rewards["pose_neck"] = RewardTermCfg(
        func=microduck_mdp.pose_target_match,
        weight=0.5,
        params={"std": 0.3, "joint_indices": _NECK_JOINTS, "target_overrides": None},
    )

    # Regularizers
    cfg.rewards["dof_pos_limits"].params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=(r"^(?!passive_|head_yaw$).*",)
    )
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["body_ang_vel"].weight = -0.10
    cfg.rewards["angular_momentum"].weight = -0.02
    cfg.rewards["action_rate_l2"].weight = ACTION_RATE_WEIGHT
    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost,
        weight=-1.0,
        params={"sensor_name": self_collision_cfg.name},
    )

    # ── Observations (unified 65D actor layout, board-blind) ─────────────────
    del cfg.observations["actor"].terms["base_lin_vel"]
    cfg.observations["critic"].terms["base_lin_vel"] = ObservationTermCfg(
        func=mdp.base_lin_vel, scale=1.0,
    )
    for term_name in ("foot_height", "height_scan", "foot_air_time"):
        cfg.observations["critic"].terms.pop(term_name, None)
        cfg.observations["actor"].terms.pop(term_name, None)
    for term_name in ("foot_contact", "foot_contact_forces"):
        if term_name in cfg.observations["critic"].terms:
            cfg.observations["critic"].terms[term_name].params["sensor_name"] = feet_board_cfg.name

    gravity_term = "projected_gravity"
    cfg.observations["actor"].terms[gravity_term] = deepcopy(
        cfg.observations["actor"].terms[gravity_term]
    )
    cfg.observations["actor"].terms["base_ang_vel"] = deepcopy(
        cfg.observations["actor"].terms["base_ang_vel"]
    )
    cfg.observations["actor"].terms["base_ang_vel"].delay_min_lag = 0
    cfg.observations["actor"].terms["base_ang_vel"].delay_max_lag = 1
    cfg.observations["actor"].terms["base_ang_vel"].delay_update_period = 64
    cfg.observations["actor"].terms[gravity_term].delay_min_lag = 0
    cfg.observations["actor"].terms[gravity_term].delay_max_lag = 1
    cfg.observations["actor"].terms[gravity_term].delay_update_period = 64

    cfg.observations["actor"].terms["base_ang_vel"].noise = Unoise(n_min=-0.03, n_max=0.03)
    cfg.observations["actor"].terms[gravity_term].noise = Unoise(n_min=-0.01, n_max=0.01)
    cfg.observations["actor"].terms["joint_pos"].noise = Unoise(n_min=-0.001, n_max=0.001)
    cfg.observations["actor"].terms["joint_vel"].noise = Unoise(n_min=-0.25, n_max=0.25)

    if ENABLE_IMU_ORIENTATION_RANDOMIZATION:
        av = cfg.observations["actor"].terms["base_ang_vel"]
        av.func = microduck_mdp.base_ang_vel_imu_misaligned
        av.params = {"max_angle_deg": IMU_ORIENTATION_RANDOMIZATION_ANGLE}
        g = cfg.observations["actor"].terms[gravity_term]
        g.func = microduck_mdp.projected_gravity_imu_misaligned
        g.params = {"max_angle_deg": IMU_ORIENTATION_RANDOMIZATION_ANGLE}

    cfg.observations["actor"].terms["joint_vel"] = deepcopy(
        cfg.observations["actor"].terms["joint_vel"]
    )
    cfg.observations["actor"].terms["joint_vel"].delay_min_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_max_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_update_period = 0

    passive_excluded = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))
    for grp in ("actor", "critic"):
        for term in ("joint_pos", "joint_vel"):
            cfg.observations[grp].terms[term] = deepcopy(cfg.observations[grp].terms[term])
            cfg.observations[grp].terms[term].params["asset_cfg"] = deepcopy(passive_excluded)

    if ENABLE_ENCODER_BIAS:
        cfg.events["encoder_bias"].params["bias_range"] = ENCODER_BIAS_RANGE
        cfg.observations["actor"].terms["joint_pos"].params["biased"] = True
        cfg.observations["critic"].terms["joint_pos"].params["biased"] = False
    else:
        cfg.events.pop("encoder_bias", None)

    # Unified 65D command block: [twist(3), head(4), body(6), mouth(1)]
    for grp in ("actor", "critic"):
        cfg.observations[grp].terms["head_command"] = ObservationTermCfg(
            func=microduck_mdp.zero_command_padding, params={"dim": 4},
        )
        cfg.observations[grp].terms["body_command"] = ObservationTermCfg(
            func=microduck_mdp.zero_command_padding, params={"dim": 6},
        )
    microduck_mdp.add_mouth_command(cfg)

    # CRITIC-ONLY privileged seesaw state (Asymmetric Actor-Critic!)
    cfg.observations["critic"].terms["seesaw_state"] = ObservationTermCfg(
        func=seesaw_state_obs, params={"asset_name": "seesaw"},
    )

    # Tiny near-zero twist command (keeps 65D obs contract alive)
    command = cfg.commands["twist"]
    command.rel_standing_envs = 1.0
    command.rel_heading_envs = 0.0
    command.heading_command = False
    command.ranges.heading = None
    command.resampling_time_range = (EPISODE_LENGTH_S, EPISODE_LENGTH_S * 2)
    command.debug_vis = False
    command.ranges.lin_vel_x = (-0.001, 0.001)
    command.ranges.lin_vel_y = (-0.001, 0.001)
    command.ranges.ang_vel_z = (-0.001, 0.001)
    cfg.commands["twist"] = microduck_mdp.VelocityCommandCommandOnlyCfg(**vars(command))

    # ── Terminations ──────────────────────────────────────────────────────────
    cfg.terminations["board_tilted"] = TerminationTermCfg(
        func=board_tilted_too_far,
        time_out=False,
        params={"max_tilt_rad": math.radians(BOARD_MAX_TILT_DEG), "asset_name": "seesaw"},
    )
    cfg.terminations["fell_off_board"] = TerminationTermCfg(
        func=robot_fell_off_board,
        time_out=False,
        params={"min_z": 0.10},
    )
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=microduck_mdp.robot_state_is_nan,
        time_out=False,
    )

    # ── Events & Domain Randomization ─────────────────────────────────────────
    cfg.events["expand_bam_friction_fields"] = EventTermCfg(
        func=microduck_mdp.expand_bam_friction_fields,
        mode="startup",
    )
    cfg.events["reset_action_history"] = EventTermCfg(
        func=microduck_mdp.reset_action_history,
        mode="reset",
    )
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = foot_frictions_geom_names
    cfg.events["foot_friction"].params["ranges"] = (0.8, 1.3)

    cfg.events["reset_robot_joints"].params["position_range"] = (-0.03, 0.03)
    cfg.events.pop("reset_base", None)
    cfg.events["reset_robot_and_seesaw"] = EventTermCfg(
        func=reset_robot_and_seesaw,
        mode="reset",
        params={"init_tilt_deg": BOARD_INIT_TILT_DEG},
    )

    if ENABLE_COM_RANDOMIZATION:
        cfg.events["randomize_com"] = EventTermCfg(
            func=dr.body_ipos,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
                "operation": "add",
                "ranges": (-COM_RANDOMIZATION_RANGE, COM_RANDOMIZATION_RANGE),
            },
        )
    if ENABLE_MASS_INERTIA_RANDOMIZATION:
        _mi_lo, _mi_hi = MASS_INERTIA_RANDOMIZATION_RANGE
        cfg.events["randomize_mass_inertia"] = EventTermCfg(
            func=dr.pseudo_inertia,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
                "alpha_range": (math.log(_mi_lo) / 2.0, math.log(_mi_hi) / 2.0),
            },
        )
    if ENABLE_JOINT_FRICTION_RANDOMIZATION:
        cfg.events["randomize_joint_friction"] = EventTermCfg(
            func=microduck_mdp.randomize_bam_friction,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "scale_range": JOINT_FRICTION_RANDOMIZATION_RANGE,
            },
        )
    if ENABLE_ARMATURE_RANDOMIZATION:
        cfg.events["randomize_armature"] = EventTermCfg(
            func=dr.joint_armature,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",)),
                "operation": "scale",
                "ranges": ARMATURE_RANDOMIZATION_RANGE,
            },
        )

    # Flat plane floor under the seesaw
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    if ENABLE_VELOCITY_PUSHES:
        cfg.events["push_robot"] = EventTermCfg(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(1.5, 3.0) if play else VELOCITY_PUSH_INTERVAL_S,
            params={
                "velocity_range": {
                    "x": VELOCITY_PUSH_RANGE,
                    "y": (-0.05, 0.05),
                },
            },
        )
    else:
        cfg.events.pop("push_robot", None)

    # Clear velocity-only curricula that reference removed commands/rewards
    cfg.curriculum.clear()

    if play:
        cfg.episode_length_s = 60.0
        cfg.observations["actor"].enable_corruption = False

    return cfg


MicroduckBalanceBoardL0RlCfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
        },
    ),
    critic=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
    ),
    algorithm=PpoWithSymmetryCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=None,
    ),
    wandb_project="mjlab_microduck",
    experiment_name="balance_board_l0",
    run_name="balance_board_l0",
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=1000,
)
