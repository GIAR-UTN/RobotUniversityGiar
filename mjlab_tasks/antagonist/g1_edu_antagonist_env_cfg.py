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


def _stand_tiles_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Stage "stand_tiles" (José, 2026-12-06): the stand stage on a floor
    of tiles whose heights change twice per training iteration
    (mjlab_tasks/moving_tiles.py). Same function and defaults as the
    viewer's --scenario moving_tiles, so the web shows the training floor.
    Raise the bar ("alzar la vara") by raising MAX_HEIGHT between runs.
    """
    from ..moving_tiles import add_moving_tiles

    cfg = add_moving_tiles(_stand_cfg(play=play))
    # home_pose at std 0.15 rad is saturated for every policy we have
    # (legs ~0.3 rad off home -> exp(-4.4) ~ 0.01): no gradient, so four
    # stand_tiles blocks in a row grew the recovery motions from 0.28 to
    # 0.55 rad unopposed. 0.4 rad keeps it alive over that whole range.
    cfg.rewards["home_pose"].params["std"] = 0.4
    # Even so, a block's first ~40 actor iterations grew slip, drift and
    # recovery motions (the gate's terms) every time: the rewards must pay
    # for what the gate measures. Double posture and slip, 2.5x leg speed.
    r = cfg.rewards
    r["home_pose"].weight = 3.0
    r["foot_slip"].weight = -4.0
    r["leg_joint_vel"].weight = -0.005
    return cfg


def _walk_translate_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Stage "walk": TRANSLATION (José, 2026-12-07). Flat floor, no tiles.
    The point -- the same in the left and right target blocks, same
    magnitude -- is anywhere on a ring 2-3 m around the robot, fixed in the
    world. The robot walks there WITHOUT TURNING: forwards, backwards,
    sideways, diagonally (walk_no_turn + walk_heading_hold), watching
    torque and foot slip, fingers at mid-range. Turning is the next stage
    (walk_gyre: left vs right magnitude), not this one.
    """
    cfg = _walk_cfg(play=play)
    c = cfg.commands[mdp.COMMAND]
    c.walk_ring = (2.0, 3.0)
    c.rel_stand = 0.05        # still learn "no order = stay put", rarely
    c.walk_magnitude = (0.6, 1.0)
    c.walk_z = (0.0, 0.2)     # the point's height: near the floor, with a little noise
    # Sideways is the slow direction (0.4 m/s): 3 m takes ~8 s.
    c.resampling_time_range = (10.0, 14.0)
    r = cfg.rewards
    # The sweet spot (José, 2026-12-07: "la suavidad, el anti resbale, debe
    # ser premiado"). Weights set from the logged episode rewards of b3:
    # walk_track +1.4 against foot_slip -0.08, joint_acc -0.06, soft_landing
    # -0.015, i.e. the quality terms were not felt.
    r["foot_slip"].weight = -5.0          # step, don't skate
    r["joint_acc_l2"].weight *= 4.0       # smooth joints
    r["soft_landing"].weight *= 4.0       # no stomping
    r["torque_saturation"].weight *= 2.0  # no excess torque
    r["torque_load_soft"].weight *= 2.0
    # std 0.25 paid 0.0001: the fingers sit ~0.75 half-ranges off the middle.
    r["fingers_mid"] = RewardTermCfg(func=mdp.fingers_mid, weight=0.5, params={"std": 0.6})
    # No turning. -3 / 3 took the drift from 29 to 15-19 deg (b1-b3) but
    # stopped ~0.45 m short; -1 / 4 with std 0.5 turned 55 deg (b4). So keep
    # the first pair and pay more for finishing on the point.
    r["walk_no_turn"].weight = -3.0
    r["walk_heading_hold"].weight = 3.0
    r["walk_arrive"].weight = 3.0
    r["walk_arrive"].params["std"] = 0.5
    return cfg


def _walk_two_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Stage "walk_two" (José, 2026-12-07): one point PER HAND, as the two
    sticks place them in the figure he chose (reach_zones), 0.6-1.0 m away.
    Targets that coincide (or one hand only) = displacement without turning;
    targets that differ in angle = turn that angle, then walk. Hands at the same
    height. Weights: the ones b1-b3 used (turn 15-19 deg), not
    _walk_translate_cfg's later "sweet spot", which made the robot advance less.
    """
    cfg = _walk_cfg(play=play)
    c = cfg.commands[mdp.COMMAND]
    c.walk_two = True
    c.rel_stand = 0.1
    c.walk_magnitude = (0.6, 1.0)
    c.walk_z = (0.0, 0.2)
    r = cfg.rewards
    r["walk_progress"] = RewardTermCfg(func=mdp.walk_progress, weight=3.0)
    r["foot_slip"].weight = -1.0
    r["torque_saturation"].weight *= 2.0
    r["torque_load_soft"].weight *= 2.0
    r["fingers_mid"] = RewardTermCfg(func=mdp.fingers_mid, weight=0.5, params={"std": 0.6})
    r["hands_level"] = RewardTermCfg(func=mdp.hands_level, weight=1.5, params={"std": 0.15})
    r.pop("walk_no_turn")
    r["walk_turn"] = RewardTermCfg(func=mdp.walk_turn, weight=-3.0)
    r["walk_heading_hold"].weight = 3.0
    return cfg


def _walk_far_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Stage "walk_far" (José, 2026-12-07): the far (blue) band, first zone of the
    input domain. Both hands carry the SAME random point of the band; the robot
    turns until it faces it and goes there: as fast as it can with the point on
    the outer edge, slower towards the inner border, stopped once it is within
    reach. Hands looked after: in guard, level, fingers at mid-range. The
    within-reach (green) zone is the next stage, not trained here.
    """
    cfg = _walk_two_cfg(play=play)
    c = cfg.commands[mdp.COMMAND]
    c.walk_two, c.walk_far = False, True
    c.rel_carried = 0.7
    c.walk_magnitude = (1.0, 1.0)  # the speed is in the distance; magnitude is kept for the hands
    c.resampling_time_range = (5.0, 9.0)
    r = cfg.rewards
    # Stopping: walk_far_v1 faced every point but kept walking at ~0.25 m/s on arrival
    # (walk_track's std was 0.35 there, which still pays 60 % for that).
    c.rel_stand = 0.2
    r["walk_stand_still"].weight = -6.0
    r["rest_symmetry"] = RewardTermCfg(func=mdp.rest_symmetry, weight=4.0, params={"std": 0.3})
    # 4 left blocks 3-5 at 0.36-0.40 m/s with 1.5 asked.
    r["walk_progress"].weight = 8.0
    # Stuck at 1.0 m/s with 1.5 asked (walk_far_v17, 2026-12-08): std 0.25 pays 2 % there, no pull
    # upwards (0.6 pays 50 %), and few of the points asked for the top speed.
    r["walk_track"].params["rel_std"] = 0.4
    c.rel_edge = 0.35
    # walk_far_v3's asymmetry is mostly a fixed wrist offset (yaw 0.84, roll 0.73 rad, from stand_v5), walking too.
    r["wrist_symmetry"] = RewardTermCfg(func=mdp.wrist_symmetry, weight=1.5, params={"std": 0.5})
    r["walk_face"] = RewardTermCfg(func=mdp.walk_face, weight=2.0)
    return cfg


def _walk_point_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Stage "walk_point", walk and point (José, 2026-12-08): walk_far goes on into the
    green zone. The far point is the legs'; as it comes near, each hand goes to its
    own point, left target left hand, legs and waist helping (crouch, one small
    step). Points: a slice of the green cylinder, 0-20 cm above the floor for now; z is
    a real input from the start, desk height comes as another round. Orders follow
    each other in any sequence (HandTargetCommand._resample_point), far ones
    included, so that walking is not forgotten. No order = still, both feet down.
    Grasping and the magnitudes come after (stage "pick").
    """
    cfg = _walk_far_cfg(play=play)
    c = cfg.commands[mdp.COMMAND]
    c.walk_point = True
    c.stop_level = 0.75
    c.rel_stand, c.rel_near, c.rel_approach = 0.12, 0.15, 0.45  # the rest: far points, held or fixed
    c.rel_carried, c.rel_one_point = 0.7, 0.25
    c.resampling_time_range = (5.0, 9.0)
    c.walk_z = (0.0, 0.2)
    r = cfg.rewards
    # Crouched, the hands pass by the legs: at full weight these three cost as much (-2.4)
    # as pointing paid (+2.2), and RL stopped pointing (chain of 2026-12-08, b1 and b2).
    for name in ("hand_leg_clearance", "hand_leg_contact", "self_collisions"):
        r[name].weight *= 0.25
    r["point_reach"] = RewardTermCfg(func=mdp.point_reach, weight=10.0, params={"length": 0.4})
    r["point_reach_fine"] = RewardTermCfg(func=mdp.point_reach, weight=5.0, params={"length": 0.1})
    r["point_dir"] = RewardTermCfg(func=mdp.point_dir, weight=1.5)
    r["height_for_point"] = RewardTermCfg(func=mdp.height_for_point, weight=3.0)
    r["point_touch"] = RewardTermCfg(func=mdp.point_touch, weight=6.0)
    for name, func in (("upright", mdp.torso_upright), ("hands_level", mdp.hands_level), ("wrist_symmetry", mdp.wrist_symmetry)):
        r[name] = RewardTermCfg(func=mdp.unless_pointing, weight=r[name].weight, params={**r[name].params, "func": func})
    r["hands_rest"].func = mdp.hands_rest_unless_pointing
    r["rest_symmetry"].func = mdp.still_symmetry
    r["still_feet"] = RewardTermCfg(func=mdp.still_feet, weight=-1.5, params={"sensor_name": "feet_ground_contact"})
    r["still_joints"] = RewardTermCfg(func=mdp.still_joints, weight=-0.02)
    return cfg


def _point_volume_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Stage "point_volume" (José, 2026-12-09): walk_point with the points anywhere in the
    VOLUME of the figure, a transparent cylinder over the banded ellipse, 0 to POINT_VOLUME_Z m
    high. Rewards as in walk_point, by zone: a point in the blue is the legs' (walk there,
    upright, whatever its height); in the green the hands go to it and the pelvis comes down
    only as much as the point is low (HandTargetCommand.asked_height: tall from 0.75 m up).
    A share of the orders stays on the floor, the skill it starts from. Episodes of 10 s,
    about one scene each: walking in from the edge, turning and reaching up or down fit in it.
    More near points than far ones, and a super prize for each zone's goal.
    """
    cfg = _walk_point_cfg(play=play)
    c = cfg.commands[mdp.COMMAND]
    c.walk_z = (0.0, POINT_VOLUME_Z)
    c.rel_low_z, c.low_z = 0.3, (0.0, 0.2)
    # 10 s episodes (José, same day: "con solamente hacer que dure 10 segundos el episodio ya nos
    # vamos a dar cuenta en dónde estamos parados"): about one scene each, all of it inside.
    cfg.episode_length_s = 10.0
    c.resampling_time_range = (6.0, 10.0)
    c.approach_hold, c.approach_stay = (0.5, 2.0), (5.0, 7.0)
    # Fewer far points than near ones (José, same day): 15 % far only (held or fixed), 40 %
    # coming in from the blue, 35 % straight in the green, 10 % no order.
    c.rel_stand, c.rel_near, c.rel_approach = 0.10, 0.35, 0.40
    # The hand reaches with its fingertips (José, same day): the circle they make is where it
    # is, the normal of its plane must look at the point -- fingers closing round a ball.
    c.reach_frame = "fingertips"
    # Each point is a ball of its own size: the magnitude, 0.4-1 x 6 cm of radius (José, same day:
    # "un aro que toma exactamente la esfera"), one per hand; the fingertips' ring must match it.
    c.object_radius, c.rel_size = OBJECT_RADIUS, (0.4, 1.0)
    # The super prizes (José, same day): touching the point in the green, running in the blue.
    r = cfg.rewards
    r["touch_bonus"] = RewardTermCfg(func=mdp.touch_bonus, weight=20.0, params={"radius": 0.05, "ring_std": 0.015})
    r["ring_fit"] = RewardTermCfg(func=mdp.ring_fit, weight=6.0)
    r["run_bonus"] = RewardTermCfg(func=mdp.run_bonus, weight=6.0)
    return cfg


OBJECT_RADIUS = 0.06
"""Largest ball of stage point_volume (m of radius, magnitude 1); the smallest is 0.4 of it."""
POINT_VOLUME_Z = 1.0
"""Height of the cylinder of points of stage point_volume (m), the same the web draws."""


# ONE family, ONE task (José, 2026-12-06): Rugiar-G1Edu-Antagonist is a
# single structure -- body, 82 muscle outputs, body-only sensors, the 8-wide
# target input -- and every policy of the family runs on it. Movements
# (stand, walk, later grasp/kick...) are training STAGES of that same
# network: they change the command, reward weights and pushes used while
# training, never the observation/action space. Never register a stage as
# a task of its own: the viewer lists a session's policies by task, so a
# per-stage task hides the family's policies from each other.
# Curriculum (José, 2026-12-07): stand -> walk (translation) -> walk_gyre
# (rotation from the left/right magnitude difference, next). stand_tiles is
# stand on the moving-tile floor, parked for now.
STAGES = {"stand": _stand_cfg, "stand_tiles": _stand_tiles_cfg, "walk": _walk_translate_cfg,
          "walk_two": _walk_two_cfg, "walk_far": _walk_far_cfg, "walk_point": _walk_point_cfg,
          "point_volume": _point_volume_cfg}
DEFAULT_STAGE = "walk"


def rugiar_g1_edu_antagonist_env_cfg(play: bool = False, stage: str = DEFAULT_STAGE) -> ManagerBasedRlEnvCfg:
    if stage not in STAGES:
        raise ValueError(f"unknown antagonist stage {stage!r}; known: {sorted(STAGES)}")
    return STAGES[stage](play=play)
