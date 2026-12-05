"""Env config for Rugiar-G1Edu-Hands: GIAR's real G1-EDU-U8 with every
actuated joint in the policy — 29 body joints + 2 x 6 Revo 2 finger motors
= 41 actions. The hands are limbs here, not an add-on: one network drives
legs, waist, arms and fingers together.

Why a new task (AGENTS.md rule 4): new robot asset (mjlab_tasks/assets/
g1_revo2), new action space (41), new observation space and command
([vx, vy, wz, height, grip_left, grip_right]).

The observation keeps agile's velocity-height contract term by term, only
wider, so the agile actor can be grown into this one without changing what
it computes at step 0 (mjlab_tasks/velocity/expand_policy.py):

  actor obs = 5-frame history, term-major, oldest frame first, of
    command(6) ang_vel(3) projected_gravity(3) joint_pos-default(41)
    joint_vel*0.1(41) last_action(41)                       -> 5 x 135 = 675

  agile's actor saw the same terms with command(4), 29 joints and 12 leg
  actions (5 x 80 = 400).

Action: target = default + scale * a for all 41 actuated joints. The leg
scales are agile's exactly (0.25 * effort / stiffness, as its export
bakes in); the new joints use the same rule. The 10 distal finger joints are
not actuated: equality constraints make them follow their proximal joint.

Gains: legs keep agile's (the policy was trained with them). The arms do
NOT: agile held shoulders at kp 90 / kd 2, about 6x mjlab's armature-derived
value, and an arm vibrated on the real robot while crouching on
2026-12-02. Arms here use 40 / 2, the stiffness DWAQ ran on the real robot
without vibration, with double its damping.
"""
from __future__ import annotations

import copy

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.asset_zoo.robots import get_g1_robot_cfg
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import (
    ACTUATOR_4010,
    ACTUATOR_5020,
    ACTUATOR_7520_14,
    ACTUATOR_7520_22,
)
from mjlab.entity import EntityArticulationInfoCfg
from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp as mjlab_mdp
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.utils.spec_config import CollisionCfg

from ..assets.g1_revo2 import ACTUATED_HAND_JOINTS, get_spec as get_g1_revo2_spec
from . import mdp
from .g1_edu_height_env_cfg import LEAPP_HOME_POSE
from .choreography import ChoreographyCommandCfg

HISTORY = 5
JOINT_VEL_SCALE = 0.1

BODY_JOINTS = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
UPPER_BODY_JOINTS = tuple(j for j in BODY_JOINTS if not any(k in j for k in ("hip", "knee", "ankle")))
POLICY_JOINTS = BODY_JOINTS + ACTUATED_HAND_JOINTS  # 41, obs and action order

HOME_POSE = {**LEAPP_HOME_POSE, r".*_(thumb|index|middle|ring|pinky)_.*_joint": 0.0}

# Revo 2: ~1.47 rad of travel in <= 0.65 s (BrainCo spec). Effort is the
# URDF's per-joint value; BrainCo publishes forces, not joint torques.
HAND_ARMATURE = 1e-3


def _actuators() -> tuple[BuiltinPositionActuatorCfg, ...]:
    def group(names, stiffness, damping, effort, armature):
        return BuiltinPositionActuatorCfg(
            target_names_expr=names,
            stiffness=stiffness,
            damping=damping,
            effort_limit=effort,
            armature=armature,
        )

    a14, a22, a50, a40 = ACTUATOR_7520_14, ACTUATOR_7520_22, ACTUATOR_5020, ACTUATOR_4010
    return (
        # Legs and waist: agile's gains.
        group((".*_hip_pitch_joint", ".*_hip_yaw_joint"), 100.0, 2.5, a14.effort_limit, a14.reflected_inertia),
        group((".*_hip_roll_joint",), 100.0, 2.5, a22.effort_limit, a22.reflected_inertia),
        group((".*_knee_joint",), 200.0, 5.0, a22.effort_limit, a22.reflected_inertia),
        group(("waist_yaw_joint",), 300.0, 5.0, a14.effort_limit, a14.reflected_inertia),
        group(("waist_roll_joint", "waist_pitch_joint"), 300.0, 5.0, 2 * a50.effort_limit, 2 * a50.reflected_inertia),
        group((".*_ankle_pitch_joint",), 20.0, 0.2, 2 * a50.effort_limit, 2 * a50.reflected_inertia),
        group((".*_ankle_roll_joint",), 20.0, 0.1, 2 * a50.effort_limit, 2 * a50.reflected_inertia),
        # Arms: softer than agile (see module docstring).
        group((".*_shoulder_pitch_joint", ".*_shoulder_roll_joint", ".*_elbow_joint"), 40.0, 2.0,
              a50.effort_limit, a50.reflected_inertia),
        group((".*_shoulder_yaw_joint",), 20.0, 1.0, a50.effort_limit, a50.reflected_inertia),
        group((".*_wrist_roll_joint",), 10.0, 0.5, a50.effort_limit, a50.reflected_inertia),
        group((".*_wrist_pitch_joint", ".*_wrist_yaw_joint"), 10.0, 0.5, a40.effort_limit, a40.reflected_inertia),
        # Revo 2 fingers.
        group((".*_thumb_metacarpal_joint",), 1.0, 0.05, 0.5, HAND_ARMATURE),
        group((".*_thumb_proximal_joint",), 1.5, 0.05, 1.1, HAND_ARMATURE),
        group((".*_(index|middle|ring|pinky)_proximal_joint",), 2.0, 0.05, 2.0, HAND_ARMATURE),
    )


# 0.25 * effort / stiffness for every joint, which is exactly what agile's
# export bakes in for the legs (hip pitch 0.22, hip roll 0.3475, knee 0.17375)
# except the ankles, where agile used 1.0. Fingers: 1.0 (action 1 ~ 1 rad).
ACTION_SCALE = {
    ".*_hip_pitch_joint": 0.25 * 88.0 / 100.0,
    ".*_hip_roll_joint": 0.25 * 139.0 / 100.0,
    ".*_hip_yaw_joint": 0.25 * 88.0 / 100.0,
    ".*_knee_joint": 0.25 * 139.0 / 200.0,
    ".*_ankle_.*_joint": 1.0,
    "waist_yaw_joint": 0.25 * 88.0 / 300.0,
    "waist_(roll|pitch)_joint": 0.25 * 50.0 / 300.0,
    ".*_shoulder_(pitch|roll)_joint": 0.25 * 25.0 / 40.0,
    ".*_shoulder_yaw_joint": 0.25 * 25.0 / 20.0,
    ".*_elbow_joint": 0.25 * 25.0 / 40.0,
    ".*_wrist_.*_joint": 0.25,
    r".*_(thumb|index|middle|ring|pinky)_.*_joint": 1.0,
}

# Self-collision inside a hand (phalanx vs palm while closing) is noise for
# this task; fingers still collide with the world and with other bodies'
# geoms that have conaffinity 1.
HAND_COLLISION = CollisionCfg(
    geom_names_expr=(r"^(left|right)_(base|thumb|index|middle|ring|pinky).*_collision$",),
    contype=2,
    conaffinity=1,
    condim=3,
    priority=0,
    friction=(1.0,),
    disable_other_geoms=False,  # keep FULL_COLLISION's body/feet settings
)


def _hist(term: ObservationTermCfg) -> ObservationTermCfg:
    term.history_length = HISTORY
    term.flatten_history_dim = True
    return term


def rugiar_g1_edu_hands_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = unitree_g1_flat_env_cfg(play=play)

    robot = get_g1_robot_cfg()
    robot.spec_fn = get_g1_revo2_spec
    robot.collisions = tuple(robot.collisions) + (HAND_COLLISION,)
    robot.articulation = EntityArticulationInfoCfg(actuators=_actuators(), soft_joint_pos_limit_factor=0.9)
    robot.init_state = copy.deepcopy(robot.init_state)
    robot.init_state.joint_pos = dict(HOME_POSE)
    cfg.scene.entities["robot"] = robot

    act = cfg.actions["joint_pos"]
    act.actuator_names = POLICY_JOINTS
    act.preserve_order = True
    act.scale = ACTION_SCALE
    act.use_default_offset = True

    cfg.commands["twist"] = ChoreographyCommandCfg(
        entity_name="robot",
        resampling_time_range=(7.5, 10.0),
        rel_standing_envs=0.10,
        rel_heading_envs=0.0,
        rel_world_envs=0.0,
        rel_forward_envs=0.0,
        heading_command=False,
        debug_vis=True,
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.6, 1.2), lin_vel_y=(-0.4, 0.4), ang_vel_z=(-1.0, 1.0), heading=None
        ),
        height_range=(0.4, 0.72),
        default_height=0.72,
        # v3: half of all commands are crouched (0.40-0.55 m), each with its
        # own forward / backward / lateral / turn velocity. v2 crouched fine
        # standing still but did not advance crouched (vx ~ 0 at 0.45 m).
        rel_crouch_envs=0.5,
        crouch_height_range=(0.40, 0.55),
        # v4: the height alone is re-drawn every 2-5 s while the velocity
        # command holds, so the policy practises crouching and standing up
        # mid-stride (the web's crouch/stand keys do exactly that).
        height_resampling_time_range=(2.0, 5.0),
        # v4: v3 lost its sidestep (0.00 m/s to the right standing, ~0.07
        # crouched) and turned weaker to the right. Dedicated, sign-balanced
        # sidestep and turn-in-place commands, at every height.
        rel_lateral_envs=0.2,
        lateral_speed_range=(0.15, 0.4),
        # v5: v4's standing right turn dropped to 0.65 of 1.0 rad/s.
        rel_turn_envs=0.15,
        turn_rate_range=(0.4, 1.0),
        # Choreographies (choreography.py, choreographies.json): off by
        # default; a round turns them on with --choreo / --choreo_weights.
        rel_choreo_envs=0.0,
    )
    # mjlab's stock G1 velocity curriculum sets lin_vel_x (-1, 1) and
    # ang_vel_z (-0.5, 0.5) at step 0 (then up to 3 m/s), silently overriding
    # the ranges above: v1/v2 never practised turns faster than 0.5 rad/s.
    # The envelope here is fixed and deliberate for a 35 kg robot with hands.
    cfg.curriculum = {}

    joints = SceneEntityCfg("robot", joint_names=POLICY_JOINTS, preserve_order=True)
    # Insertion order == agile's term order (expand_policy.py relies on it).
    cfg.observations["actor"] = ObservationGroupCfg(
        terms={
            "command": _hist(ObservationTermCfg(func=mjlab_mdp.generated_commands, params={"command_name": "twist"})),
            "base_ang_vel": _hist(ObservationTermCfg(
                func=mjlab_mdp.builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"},
                noise=Unoise(n_min=-0.2, n_max=0.2))),
            "projected_gravity": _hist(ObservationTermCfg(
                func=mjlab_mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))),
            "joint_pos": _hist(ObservationTermCfg(
                func=mjlab_mdp.joint_pos_rel, params={"asset_cfg": joints},
                noise=Unoise(n_min=-0.01, n_max=0.01))),
            "joint_vel": _hist(ObservationTermCfg(
                func=mjlab_mdp.joint_vel_rel, params={"asset_cfg": joints},
                scale=JOINT_VEL_SCALE, noise=Unoise(n_min=-1.5, n_max=1.5))),
            "actions": _hist(ObservationTermCfg(func=mjlab_mdp.last_action)),
        },
        concatenate_terms=True,
        enable_corruption=not play,
    )

    # Posture regularizer on the waist and arms only. The legs are left to
    # the height command: with mjlab's standing std (0.05 rad) on the legs,
    # v1 (Kaggle, 1300 it) unlearned agile's crouch -- holding the home pose
    # paid more than reaching 0.45 m. Fingers follow the grip command.
    pose = cfg.rewards["pose"].params
    pose["asset_cfg"] = SceneEntityCfg("robot", joint_names=UPPER_BODY_JOINTS)
    for key in ("std_standing", "std_walking", "std_running"):
        pose[key] = {k: v for k, v in pose[key].items()
                     if not any(leg in k for leg in ("hip", "knee", "ankle"))}
    # v5: the arms leave the home pose for the guard posture (hand_guard_pose
    # below), so the posture term only holds the waist; arm stds of 1 rad
    # make it indifferent to where the arms are. (mjlab's standing std was a
    # catch-all {".*": 0.05} that pinned the arms to home.)
    for key in ("std_standing", "std_walking", "std_running"):
        waist = {k: v for k, v in pose[key].items() if "waist" in k}
        if not waist:  # the standing dict is the single catch-all
            waist = {r"waist_.*": next(iter(pose[key].values()))}
        pose[key] = {**waist, r".*_(shoulder|elbow|wrist)_.*": 1.0}
    cfg.rewards["track_base_height"] = RewardTermCfg(
        func=mdp.track_base_height, weight=2.0, params={"command_name": "twist", "std": 0.1}
    )
    cfg.rewards["track_grip"] = RewardTermCfg(
        func=mdp.track_grip,
        weight=1.0,
        params={
            "command_name": "twist",
            "std": 0.25,
            "asset_cfg": SceneEntityCfg("robot", joint_names=ACTUATED_HAND_JOINTS, preserve_order=True),
        },
    )
    # Hardware care (José, 2026-12-03: "no quiero que dañemos al robot").
    # torque_saturation: per-motor, normalized, only near the rated torque.
    # joint_torques_l2 / joint_acc_l2: legged_gym's classic weights, keep the
    # whole body away from high effort and jerky accelerations.
    cfg.rewards["torque_saturation"] = RewardTermCfg(
        func=mdp.torque_saturation, weight=-0.5, params={"threshold": 0.8}
    )
    # v7 (José, 2026-12-05: "agregale lo del torque hacia adelante"): v6
    # peaks at 77% walking forward at 1.0 m/s and 69% crouched forward,
    # under the 0.8 threshold above, so nothing pushed them down. A second,
    # softer band from 60%: the other skills sit at 40-65%, so it mostly
    # bites forward walking and speed changes (93% peak in validation).
    cfg.rewards["torque_load_soft"] = RewardTermCfg(
        func=mdp.torque_saturation, weight=-1.0, params={"threshold": 0.6}
    )
    cfg.rewards["joint_torques_l2"] = RewardTermCfg(func=mjlab_mdp.joint_torques_l2, weight=-1e-5)
    cfg.rewards["joint_acc_l2"] = RewardTermCfg(func=mjlab_mdp.joint_acc_l2, weight=-2.5e-7)

    # v3 (José, 2026-12-04): crouched walking without raising the head.
    cfg.rewards["base_height_above_command"] = RewardTermCfg(
        func=mdp.base_height_above_command, weight=-1.0,
        params={"command_name": "twist", "tolerance": 0.02, "scale": 0.05},
    )
    # v3: the hands must never hit the legs. Two terms:
    #  * hand_leg_clearance acts BEFORE contact. margin is on the leg bone
    #    axis; mj_geomDistance with v2 running showed axis - surface distance
    #    = 10.6-13.8 cm, so 0.18 m keeps the geoms ~5-7 cm apart. v2's worst
    #    case (turning crouched) was 17 cm axis / 6.8 cm surface.
    #  * hand_leg_contact counts any actual touch (1 N), which the stock
    #    self_collisions term (10 N threshold) lets slide.
    cfg.rewards["hand_leg_clearance"] = RewardTermCfg(
        func=mdp.hand_leg_clearance, weight=-2.0, params={"margin": 0.18}
    )
    # MuJoCo contact sensors take one secondary subtree: one sensor per leg,
    # each with both hands as primaries.
    cfg.scene.sensors = tuple(cfg.scene.sensors) + tuple(
        ContactSensorCfg(
            name=f"hand_{leg}_leg_contact",
            primary=ContactMatch(mode="subtree", pattern=r"^(left|right)_wrist_yaw_link$", entity="robot"),
            secondary=ContactMatch(mode="subtree", pattern=f"{leg}_hip_pitch_link", entity="robot"),
            fields=("found", "force"),
            reduce="none",
            num_slots=1,
            history_length=4,
        )
        for leg in ("left", "right")
    )
    cfg.rewards["hand_leg_contact"] = RewardTermCfg(
        func=mdp.contact_count, weight=-2.0,
        params={"sensor_names": ("hand_left_leg_contact", "hand_right_leg_contact"), "force_threshold": 1.0},
    )

    # v4: sharp tracking on top of mjlab's loose (std 0.5 / 0.71) terms, which
    # still pay ~70% for ignoring a 0.3 m/s sidestep. Kept alongside the
    # stock terms, so nothing they rewarded is dropped.
    # v5: v4's winning run used these at 2.0 / 1.0 (--reward_scale); now the default.
    cfg.rewards["track_lin_vel_xy_fine"] = RewardTermCfg(
        func=mdp.track_lin_vel_xy_fine, weight=2.0, params={"command_name": "twist", "std": 0.15}
    )
    cfg.rewards["track_yaw_rate_fine"] = RewardTermCfg(
        func=mdp.track_yaw_rate_fine, weight=1.0, params={"command_name": "twist", "std": 0.25}
    )

    # v5 (José, 2026-12-04): guard posture -- hands tucked near the body's
    # centre axis, never touching the torso or each other, no arm joint at
    # its limit. See mdp.hand_guard_pose and scratchpad guard_study.py.
    cfg.rewards["hand_guard_pose"] = RewardTermCfg(func=mdp.hand_guard_pose, weight=1.0)
    cfg.rewards["hand_torso_clearance"] = RewardTermCfg(
        func=mdp.hand_torso_clearance, weight=-2.0, params={"margin": 0.13})
    cfg.rewards["hand_hand_clearance"] = RewardTermCfg(
        func=mdp.hand_hand_clearance, weight=-2.0, params={"margin": 0.12})
    cfg.rewards["arm_joint_comfort"] = RewardTermCfg(
        func=mdp.joint_range_comfort, weight=-0.5,
        params={"threshold": 0.8,
                "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*_(shoulder|elbow|wrist)_.*_joint",))})
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (
        ContactSensorCfg(
            name="hand_hand_contact",
            primary=ContactMatch(mode="subtree", pattern="left_wrist_yaw_link", entity="robot"),
            secondary=ContactMatch(mode="subtree", pattern="right_wrist_yaw_link", entity="robot"),
            fields=("found", "force"), reduce="none", num_slots=1, history_length=4,
        ),
    ) + tuple(
        ContactSensorCfg(
            name=f"hand_{body}_contact",
            primary=ContactMatch(mode="subtree", pattern=r"^(left|right)_wrist_yaw_link$", entity="robot"),
            secondary=ContactMatch(mode="body", pattern=f"{body}", entity="robot"),
            fields=("found", "force"), reduce="none", num_slots=1, history_length=4,
        )
        for body in ("torso_link", "pelvis")
    )
    cfg.rewards["hand_body_contact"] = RewardTermCfg(
        func=mdp.contact_count, weight=-2.0,
        params={"sensor_names": ("hand_hand_contact", "hand_torso_link_contact", "hand_pelvis_contact"),
                "force_threshold": 1.0},
    )
    # v6 (José, 2026-12-04): flat feet and no leg joint resting on its stop.
    # v4 stood on the outer edge of both soles with ankle roll past its
    # limit (mjlab's dof_pos_limits at -1.0 per rad of excess was too weak).
    cfg.rewards["feet_flat"] = RewardTermCfg(
        func=mdp.feet_flat, weight=-5.0, params={"sensor_name": "feet_ground_contact"})
    # v7 (José, 2026-12-05: "veo que los pies resbalan mucho... que no pise
    # fuerte"). mjlab's foot_slip (-0.1) and soft_landing (-1e-5) were
    # token weights: in v6 they cost -0.02 and -0.0005 per step while the
    # stance foot slid at 0.16 m/s on average and landed at ~225 N. x5 and
    # x50: the slip term then weighs about like feet_flat (~-0.1), the
    # landing term a quarter of that (~-0.025) -- enough to soften the
    # footfalls without teaching it to shuffle.
    cfg.rewards["foot_slip"].weight = -0.5
    cfg.rewards["soft_landing"].weight = -5e-4
    # Tight turning circle (José: "mientras más chico el radio mejor").
    cfg.rewards["turn_in_place"] = RewardTermCfg(
        func=mdp.turn_in_place, weight=-2.0, params={"command_name": "twist"})
    # -0.25: with v4's ankles past the stop this already costs ~1.2/step,
    # about half of what tracking pays -- strong, without swamping it.
    cfg.rewards["leg_joint_comfort"] = RewardTermCfg(
        func=mdp.joint_range_comfort, weight=-0.25,
        params={"threshold": 0.8,
                "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*_(hip|knee|ankle)_.*_joint", r".*_knee_joint"))})
    # Physics blow-ups (see mdp.physics_blowup): end that episode at once.
    cfg.terminations["physics_blowup"] = TerminationTermCfg(func=mdp.physics_blowup)
    return cfg
