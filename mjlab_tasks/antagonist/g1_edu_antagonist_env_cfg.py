"""Rugiar-G1Edu-Antagonist: the antagonist family's first task.

GIAR's real G1-EDU-U8 (29 body joints + 2 x 6 Revo 2 finger motors = 41
actuated joints), with three changes of strategy against the velocity
families (José, 2026-12-05):

1. OUTPUTS -- two antagonistic "muscles" per joint, 82 outputs for 41
   joints. The joint target is the difference of the two activations;
   equal activations hold the joint at mid-range (antagonist_action.py).
   Legs, waist, arms and fingers alike. No grip command: the fingers are
   ordinary joints the policy drives.

2. INPUTS -- only the robot's own body sensors, plus the targets:
     targets              8   2 hands x (x, y, z, magnitude), heading frame
     pelvis IMU           9   gyro, accelerometer / g, gravity direction
     torso IMU            9   same, from the torso IMU
     joint angles        41   one per joint, normalised -1..1 over its range
     fingertip touch     10   Revo 2 Touch pressure, tanh(F / 5 N)
     muscle activations  82   the muscles' own last command, sigmoid(raw)
                        ---
                        159 per frame, x 5 frames of history = 795
   No camera, no lidar, no remote buttons, no velocity command. The muscle
   activations are the "efference copy" (the last action every walking
   policy here already reads; an animal's motor system also knows what it
   just ordered), as activations rather than raw outputs; joint
   velocities are left to the history (5 frames of angles).

3. CONTROL -- a target per hand instead of a joystick: "click where the
   hand should go" (target_command.py). The task: bring each palm to its
   target in proportion to its magnitude, walking there if it is out of
   reach; rest the hands in the guard posture when they have none.

Everything else (robot asset, actuator gains, hand safety and hardware-
care terms, flat feet, physics-blowup termination) is inherited from the
hands family as-is, so the two families stay comparable.

Network: the walking families' architecture -- MLP actor and critic
(512, 256, 128, ELU), 5-frame actor history, asymmetric critic that also
sees privileged state (base velocity, joint velocities, palm positions).
"""
from __future__ import annotations

import copy

from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp as mjlab_mdp
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from ..velocity.g1_edu_hands_env_cfg import POLICY_JOINTS, rugiar_g1_edu_hands_env_cfg
from . import mdp
from .antagonist_action import AntagonistJointPositionActionCfg
from .sensors import TOUCH_SENSORS, get_spec
from .target_command import HandTargetCommandCfg

HISTORY = 5
GRAVITY = 9.81

# Hands-family rewards that read the velocity/height/grip command or reward
# a fixed hand pose; none of them has a meaning here.
_DROP_REWARDS = (
    "track_linear_velocity", "track_angular_velocity", "pose", "air_time",
    "track_base_height", "track_grip", "base_height_above_command",
    "track_lin_vel_xy_fine", "track_yaw_rate_fine", "turn_in_place",
    "hand_guard_pose", "foot_slip", "foot_swing_height", "foot_clearance",
)


def _hist(term: ObservationTermCfg) -> ObservationTermCfg:
    term.history_length = HISTORY
    term.flatten_history_dim = True
    return term


def _body_terms(noise: bool) -> dict[str, ObservationTermCfg]:
    """The actor's per-frame terms, in order. ``noise`` adds sensor noise."""
    n = (lambda lo: Unoise(n_min=-lo, n_max=lo)) if noise else (lambda lo: None)
    return {
        "targets": ObservationTermCfg(func=mjlab_mdp.generated_commands, params={"command_name": mdp.COMMAND}),
        "pelvis_gyro": ObservationTermCfg(func=mdp.builtin_sensors, params={"sensor_names": ("imu_ang_vel",)},
                                          noise=n(0.2)),
        "pelvis_acc": ObservationTermCfg(func=mdp.builtin_sensors,
                                         params={"sensor_names": ("imu_lin_acc",), "scale": 1.0 / GRAVITY},
                                         noise=n(0.05)),
        "pelvis_gravity": ObservationTermCfg(func=mdp.gravity_from_upvector, params={"sensor_name": "imu_upvector"},
                                             noise=n(0.05)),
        "torso_gyro": ObservationTermCfg(func=mdp.builtin_sensors, params={"sensor_names": ("imu_torso_ang_vel",)},
                                         noise=n(0.2)),
        "torso_acc": ObservationTermCfg(func=mdp.builtin_sensors,
                                        params={"sensor_names": ("imu_torso_lin_acc",), "scale": 1.0 / GRAVITY},
                                        noise=n(0.05)),
        "torso_gravity": ObservationTermCfg(func=mdp.gravity_from_upvector,
                                            params={"sensor_name": "imu_torso_upvector"}, noise=n(0.05)),
        "joint_angles": ObservationTermCfg(func=mdp.joint_pos_normalized, noise=n(0.005)),
        "touch": ObservationTermCfg(func=mdp.touch, params={"sensor_names": TOUCH_SENSORS}, noise=n(0.02)),
        "actions": ObservationTermCfg(func=mdp.muscle_activations),
    }


def _body_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """The structure (body, muscles, sensors, 8-wide target input) plus the
    reach rewards the first graft used. Not a task by itself: every
    stage below builds on it."""
    cfg = rugiar_g1_edu_hands_env_cfg(play=play)

    robot = cfg.scene.entities["robot"]
    robot.spec_fn = get_spec

    cfg.actions = {mdp.ACTION_TERM: AntagonistJointPositionActionCfg(
        entity_name="robot", actuator_names=POLICY_JOINTS)}

    cfg.commands = {mdp.COMMAND: HandTargetCommandCfg(resampling_time_range=(4.0, 8.0), debug_vis=True)}
    cfg.curriculum = {}

    cfg.observations["actor"] = ObservationGroupCfg(
        terms={k: _hist(t) for k, t in _body_terms(noise=True).items()},
        concatenate_terms=True,
        enable_corruption=not play,
    )
    critic = _body_terms(noise=False)
    critic.update({
        "base_lin_vel": ObservationTermCfg(func=mdp.base_lin_vel_heading),
        "joint_vel": ObservationTermCfg(func=mdp.joint_vel_scaled),
        "palms": ObservationTermCfg(func=mdp.palm_pos_heading),
    })
    old_critic = cfg.observations["critic"].terms
    for k in ("foot_height", "foot_air_time", "foot_contact", "foot_contact_forces"):
        if k in old_critic:
            critic[k] = copy.deepcopy(old_critic[k])
    cfg.observations["critic"] = ObservationGroupCfg(terms=critic, concatenate_terms=True, enable_corruption=False)

    for name in _DROP_REWARDS:
        cfg.rewards.pop(name, None)
    cfg.rewards["soft_landing"].params["command_name"] = None

    # The task.
    cfg.rewards["palm_reach"] = RewardTermCfg(func=mdp.palm_reach, weight=2.0, params={"std": 0.30})
    cfg.rewards["palm_reach_fine"] = RewardTermCfg(func=mdp.palm_reach, weight=3.0, params={"std": 0.06})
    cfg.rewards["approach_target"] = RewardTermCfg(func=mdp.approach_target, weight=1.5)
    cfg.rewards["stand_still"] = RewardTermCfg(func=mdp.stand_still, weight=-1.0)
    cfg.rewards["idle_hand_rest"] = RewardTermCfg(func=mdp.idle_hand_rest, weight=0.5)
    # Feet: the hands family's v7 slip weight, without its velocity gate.
    site_names = ("left_foot", "right_foot")
    cfg.rewards["foot_slip"] = RewardTermCfg(
        func=mdp.feet_slip, weight=-0.5,
        params={"sensor_name": "feet_ground_contact", "asset_cfg": SceneEntityCfg("robot", site_names=site_names)})
    return cfg


def _walk_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """The cursor command without turning: what walk_v0/v1 were trained on,
    and the base of the stand stage. The family's FIRST policy, walking only
    (José, 2026-12-05: "la primer policy será para caminar, para que el
    cuerpo se coordine, la usaremos para construir sobre esta").

    Same body, muscles, sensors and 8-wide target input as the reach task;
    the command puts the same point in both target blocks, anywhere in a
    ~1 m square around the robot, with the magnitude as the speed
    (HandTargetCommandCfg.walk_axis). The rewards pay moving at that
    velocity towards the point facing forward (no turning), stopping on it,
    and carrying the hands in guard.
    """
    cfg = _body_cfg(play=play)
    cfg.commands = {mdp.COMMAND: HandTargetCommandCfg(resampling_time_range=(4.0, 8.0), debug_vis=True,
                                                      walk_axis=True)}
    for name in ("palm_reach", "palm_reach_fine", "approach_target", "stand_still", "idle_hand_rest"):
        cfg.rewards.pop(name, None)
    cfg.rewards["walk_track"] = RewardTermCfg(func=mdp.walk_track, weight=3.0, params={"std": 0.25})
    cfg.rewards["walk_arrive"] = RewardTermCfg(func=mdp.walk_arrive, weight=1.0, params={"std": 0.3})
    cfg.rewards["walk_stand_still"] = RewardTermCfg(func=mdp.walk_stand_still, weight=-1.0)
    cfg.rewards["walk_no_turn"] = RewardTermCfg(func=mdp.walk_no_turn, weight=-1.5)
    cfg.rewards["walk_heading_hold"] = RewardTermCfg(func=mdp.walk_heading_hold, weight=1.5, params={"std": 0.25})
    cfg.rewards["hands_rest"] = RewardTermCfg(func=mdp.hands_rest, weight=0.25)
    return cfg


def _walk_face_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Stage "walk" (José, 2026-12-06, on top of stand_v3): targets ahead,
    behind, to the sides and diagonal, symmetric; the robot turns so the
    centre of its body and its eyes point at the coordinate, and walks
    there forwards. The square the point lives in moves with the robot's
    heading: a cursor held diagonally ahead (the stick) makes it walk in
    circles. 40 % of training commands are such cursors (rel_follow).
    """
    cfg = _walk_cfg(play=play)
    c = cfg.commands[mdp.COMMAND]
    c.walk_face = True
    c.rel_follow = 0.4
    c.rel_stand = 0.1
    r = cfg.rewards
    for name in ("walk_no_turn", "walk_heading_hold"):  # the old "never turn" semantics
        r.pop(name, None)
    r["walk_face"] = RewardTermCfg(func=mdp.walk_face, weight=1.5, params={"std": 0.5})
    r["walk_turn"] = RewardTermCfg(func=mdp.walk_turn, weight=1.5, params={"std": 0.5})
    return cfg


def _stand_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Stage "stand": the curriculum's first stage (José,
    2026-12-06). Before walking: stand still on the spot and take the
    training pushes without falling, without excess torque, without big
    recovery motions, soles flat and not slipping, fingers at mid-range.

    Only the training differs from "walk" (command, reward weights,
    pushes); the network is the same one.
    """
    cfg = _walk_cfg(play=play)
    cfg.commands[mdp.COMMAND].rel_stand = 1.0
    r = cfg.rewards
    r["walk_track"].weight = 1.0          # asked velocity is 0: don't drift
    r["walk_arrive"].weight = 2.0         # stay on the spot (come back after a push)
    r["torque_saturation"].weight *= 2.0  # no excess torque
    r["torque_load_soft"].weight *= 2.0
    r["foot_slip"].weight = -2.0          # push corrections without sliding feet
    r["home_pose"] = RewardTermCfg(func=mdp.home_pose, weight=1.0, params={"std": 0.15})
    r["leg_joint_vel"] = RewardTermCfg(func=mdp.leg_joint_vel, weight=-0.002)
    r["fingers_mid"] = RewardTermCfg(func=mdp.fingers_mid, weight=0.5, params={"std": 0.25})
    # Posture (José, 2026-12-06: "una postura más estable"): stay upright
    # and come back to the home pose after each push.
    r["upright"].weight = 2.0
    r["home_pose"].weight = 1.5
    # Pushes. stand_v1 learned on minimal ones (+-0.15 m/s horizontal); the
    # push round (José, same day: "empujones más fuertes laterales y de
    # todas las direcciones") kicks from any direction on the circle, up to
    # 0.5 m/s front/back and 0.6 m/s sideways, plus vertical and spin kicks,
    # every 1.5-3.5 s. Strength ramps from 30 % to full over the first
    # 24k policy steps (~1000 iterations) so the v1 head isn't thrown at
    # full kicks at once; stand_eval.py turns the ramp off (full kicks).
    push = cfg.events.get("push_robot")  # absent in the play cfg
    if push is not None:
        push.func = mdp.push_all_directions
        push.params = {"max_xy": (0.5, 0.6), "min_frac": 0.3, "z": 0.2, "ang": (0.4, 0.4, 0.5),
                       "start_scale": 0.3, "ramp_steps": 24000}
        push.interval_range_s = (1.5, 3.5)
    return cfg


# ONE family, ONE task (José, 2026-12-06): Rugiar-G1Edu-Antagonist is a
# single structure -- body, 82 muscle outputs, body-only sensors, the 8-wide
# target input -- and every policy of the family runs on it. Movements
# (stand, walk, later grasp/kick...) are training STAGES of that same
# network: they change the command, reward weights and pushes used while
# training, never the observation/action space. Never register a stage as
# a task of its own: the viewer lists a session's policies by task, so a
# per-stage task hides the family's policies from each other.
STAGES = {"walk": _walk_face_cfg, "stand": _stand_cfg}
DEFAULT_STAGE = "walk"


def rugiar_g1_edu_antagonist_env_cfg(play: bool = False, stage: str = DEFAULT_STAGE) -> ManagerBasedRlEnvCfg:
    if stage not in STAGES:
        raise ValueError(f"unknown antagonist stage {stage!r}; known: {sorted(STAGES)}")
    return STAGES[stage](play=play)
