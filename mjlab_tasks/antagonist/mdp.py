"""Observation and reward terms for the antagonist family."""
from __future__ import annotations

import torch

from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

ACTION_TERM = "muscles"
COMMAND = "targets"
REACH_RADIUS = 0.55  # m, pelvis-to-target horizontal distance a palm can cover standing


# ---------------------------------------------------------------- observations


def builtin_sensors(env, sensor_names, scale: float = 1.0) -> torch.Tensor:
    """Several builtin sensors, concatenated in the given order."""
    return torch.cat([env.scene[f"robot/{n}"].data for n in sensor_names], dim=-1) * scale


def gravity_from_upvector(env, sensor_name: str) -> torch.Tensor:
    """Projected gravity from a framezaxis up-vector sensor (world z in the
    IMU frame), as the robot computes it from the IMU quaternion."""
    return -env.scene[f"robot/{sensor_name}"].data


def touch(env, sensor_names, force_scale: float = 5.0) -> torch.Tensor:
    """Fingertip pressure, squashed to 0..1: tanh(F / force_scale). A light
    touch (~1 N) reads ~0.2, a firm grasp (>10 N) saturates near 1."""
    f = torch.cat([env.scene[f"robot/{n}"].data for n in sensor_names], dim=-1)
    return torch.tanh(f / force_scale)


def joint_pos_normalized(env, action_name: str = ACTION_TERM) -> torch.Tensor:
    """Joint angles in the same units the muscles command: -1 at the lower
    soft limit, 0 at mid-range, +1 at the upper one. One input per joint,
    two outputs per joint."""
    term = env.action_manager.get_term(action_name)
    q = env.scene["robot"].data.joint_pos[:, term.joint_ids]
    return (q - term.mid) / term.half_range


def muscle_activations(env, action_name: str = ACTION_TERM) -> torch.Tensor:
    """The muscles' last activations, sigmoid(raw) in (0, 1), interleaved
    (agonist, antagonist) per joint [N, 2n]: the efference copy. Unlike the
    raw outputs, the joint target is LINEAR in these (mid + half * (a_ag -
    a_ant)), which is what lets graft_policy.py map v6.8's last-action input
    exactly."""
    return env.action_manager.get_term(action_name).activations.reshape(env.num_envs, -1)


def joint_vel_scaled(env, action_name: str = ACTION_TERM, scale: float = 0.1) -> torch.Tensor:
    term = env.action_manager.get_term(action_name)
    return env.scene["robot"].data.joint_vel[:, term.joint_ids] * scale


def palm_pos_heading(env, command_name: str = COMMAND) -> torch.Tensor:
    """Both palms relative to the pelvis, heading frame [N, 6] (critic only)."""
    cmd = env.command_manager.get_term(command_name)
    pos, heading = cmd.pelvis_frame()
    rel = cmd.palm_pos_w() - pos.unsqueeze(1)
    q = heading.unsqueeze(1).expand(-1, 2, 4).reshape(-1, 4)
    return quat_apply_inverse(q, rel.reshape(-1, 3)).view(env.num_envs, 6)


def base_lin_vel_heading(env) -> torch.Tensor:
    """Pelvis linear velocity in the heading frame [N, 3] (critic only)."""
    robot = env.scene["robot"]
    return quat_apply_inverse(yaw_quat(robot.data.root_link_quat_w), robot.data.root_link_lin_vel_w)


# --------------------------------------------------------------------- rewards


def palm_reach(env, std: float, command_name: str = COMMAND) -> torch.Tensor:
    """Sum over hands of m * exp(-d^2 / std^2): each hand is paid in
    proportion to the magnitude of its own target."""
    cmd = env.command_manager.get_term(command_name)
    d = cmd.palm_error()
    return (cmd.magnitude * torch.exp(-d.square() / std**2)).sum(-1)


def approach_target(env, max_speed: float = 0.6, command_name: str = COMMAND) -> torch.Tensor:
    """Walking towards a target that is out of reach: pelvis velocity along
    the horizontal direction to the (magnitude-weighted) target, capped at
    ``max_speed`` and normalised to 0..1. Zero once the target is within
    REACH_RADIUS, so it never competes with the reach itself."""
    cmd = env.command_manager.get_term(command_name)
    robot = env.scene["robot"]
    m = cmd.magnitude
    w = m / m.sum(-1, keepdim=True).clamp(min=1e-6)
    goal = (cmd.target_w * w.unsqueeze(-1)).sum(1)
    delta = (goal - robot.data.root_link_pos_w)[:, :2]
    dist = delta.norm(dim=-1)
    direction = delta / dist.unsqueeze(-1).clamp(min=1e-6)
    v = (robot.data.root_link_lin_vel_w[:, :2] * direction).sum(-1)
    far = (dist > REACH_RADIUS) & (m.sum(-1) > 0)
    return far.float() * v.clamp(0.0, max_speed) / max_speed


def stand_still(env, command_name: str = COMMAND) -> torch.Tensor:
    """Pelvis horizontal speed squared, only while no target is out of
    reach: don't wander when there is nowhere to go."""
    cmd = env.command_manager.get_term(command_name)
    robot = env.scene["robot"]
    m = cmd.magnitude
    w = m / m.sum(-1, keepdim=True).clamp(min=1e-6)
    goal = (cmd.target_w * w.unsqueeze(-1)).sum(1)
    dist = (goal - robot.data.root_link_pos_w)[:, :2].norm(dim=-1)
    near = (dist <= REACH_RADIUS) | (m.sum(-1) == 0)
    return near.float() * robot.data.root_link_lin_vel_w[:, :2].square().sum(-1)


def idle_hand_rest(env, command_name: str = COMMAND) -> torch.Tensor:
    """Guard posture (velocity family's hand_guard_pose box) for hands
    without a target, 0..1 per hand, summed."""
    from mjlab_tasks.velocity.mdp import _guard_points

    cmd = env.command_manager.get_term(command_name)
    _, palms = _guard_points(env)
    x, z = palms[..., 0], palms[..., 2]
    y_own = palms[..., 1] * palms.new_tensor([1.0, -1.0])

    def out(v, lo, hi):
        return (lo - v).clamp(min=0.0) + (v - hi).clamp(min=0.0)

    d2 = out(x, 0.10, 0.20).square() + out(y_own, 0.04, 0.12).square() + out(z, 0.0, 0.20).square()
    return ((cmd.magnitude == 0).float() * torch.exp(-d2 / 0.08**2)).sum(-1)


# Walking mode (HandTargetCommandCfg.walk_axis): both targets are one goal
# in a ~1 m square around the robot; magnitude = speed. Walk there without
# turning (sideways and backwards included) and stop on it.


def _vel_heading(env) -> torch.Tensor:
    robot = env.scene["robot"]
    return quat_apply_inverse(yaw_quat(robot.data.root_link_quat_w), robot.data.root_link_lin_vel_w)[:, :2]


def walk_track(env, std: float = 0.25, rel_std: float = 0.0, command_name: str = COMMAND) -> torch.Tensor:
    """exp(-|v - v_cmd|^2 / std^2): the pelvis moves as the point and magnitude ask.
    The std is at least rel_std x the asked speed, so a fast order pulls from farther away."""
    v_cmd = env.command_manager.get_term(command_name).walk_velocity()
    s = (rel_std * v_cmd.norm(dim=-1)).clamp(min=std)
    return torch.exp(-(_vel_heading(env) - v_cmd).square().sum(-1) / s**2)


def walk_progress(env, command_name: str = COMMAND) -> torch.Tensor:
    """Speed along the asked direction / asked speed, -1..1; 0 with no order. Going
    faster than asked takes away as much as it fell short (walk_far_v5 did 0.59 m/s
    near the inner border, with 0.33 asked: the ratio used to saturate at 1).
    walk_track alone is flat far from the asked speed: walk_v1 goes ahead at
    0.2 m/s when asked 1.0, which pays exp(-10)."""
    v_cmd = env.command_manager.get_term(command_name).walk_velocity()
    s2 = v_cmd.square().sum(-1)
    r = (_vel_heading(env) * v_cmd).sum(-1) / s2.clamp(min=0.01)
    return torch.minimum(r, 2.0 - r).clamp(-1.0, 1.0) * (s2 > 0.01).float()


def palm_height_diff(env, command_name: str = COMMAND) -> torch.Tensor:
    """|left palm height - right palm height| (m)."""
    z = env.command_manager.get_term(command_name).palm_pos_w()[..., 2]
    return (z[:, 0] - z[:, 1]).abs()


def hands_level(env, std: float = 0.08, command_name: str = COMMAND) -> torch.Tensor:
    """exp(-dz^2 / std^2): both hands at the same height (José, 2026-12-07)."""
    return torch.exp(-palm_height_diff(env, command_name).square() / std**2)


def walk_arrive(env, std: float = 0.3, command_name: str = COMMAND) -> torch.Tensor:
    """exp(-d^2 / std^2), d = metres left to walk: being there."""
    d = env.command_manager.get_term(command_name).walk_left()
    return torch.exp(-d.square() / std**2)


def walk_stand_still(env, command_name: str = COMMAND) -> torch.Tensor:
    """Pelvis horizontal speed squared when there is nowhere to walk: no order
    (however far it has wandered off), on the point, or it is within reach (walk_far)."""
    return resting(env, command_name).float() * _vel_heading(env).square().sum(-1)


def resting(env, command_name: str = COMMAND) -> torch.Tensor:
    """Nowhere to walk: no order, on the point, or it is within reach (walk_far) [N] bool."""
    cmd = env.command_manager.get_term(command_name)
    return torch.where(cmd.face, cmd.walk_left() <= 0.0, ~cmd.walk_moving())


def asymmetry(env, key: str = "", action_name: str = ACTION_TERM) -> torch.Tensor:
    """RMS difference between the left and the mirrored right arm and leg joints,
    plus waist yaw and roll (rad) [N]. 0 = a left-right symmetric posture.
    ``key``: only the joints with it in their name."""
    term = env.action_manager.get_term(action_name)
    caches = getattr(term, "_mirror_cache", None)
    if caches is None:
        caches = term._mirror_cache = {}
    if key not in caches:
        names = list(term.joint_names)
        a, b, s = [], [], []
        for i, n in enumerate(names):
            if key not in n or any(k in n for k in FINGER_KEYS):
                continue
            side = "roll" in n or "yaw" in n  # these flip sign in the mirror, pitch and knee/elbow do not
            if n.startswith("left_"):
                a.append(i), b.append(names.index("right_" + n[5:])), s.append(-1.0 if side else 1.0)
            elif not n.startswith("right_") and side:
                a.append(i), b.append(i), s.append(-1.0)
        caches[key] = (torch.tensor(a, device=env.device), torch.tensor(b, device=env.device),
                       torch.tensor(s, device=env.device))
    a, b, s = caches[key]
    q = env.scene["robot"].data.joint_pos[:, term.joint_ids]
    return (q[:, a] - s * q[:, b]).square().mean(-1).sqrt()


def rest_symmetry(env, std: float = 0.3, command_name: str = COMMAND) -> torch.Tensor:
    """exp(-asymmetry^2 / std^2) while resting (José, 2026-12-07: "que quede en postura de reposo simétrica")."""
    return resting(env, command_name).float() * torch.exp(-asymmetry(env).square() / std**2)


def wrist_symmetry(env, std: float = 0.5) -> torch.Tensor:
    """exp(-asymmetry^2 / std^2) of the wrists, always: they do not swing with the gait."""
    return torch.exp(-asymmetry(env, "wrist").square() / std**2)


# Walk and point (José, 2026-12-08): far, the legs take the robot to the point; near,
# each hand goes to its own. Terms that keep the hands or the torso in their walking
# posture fade out with hand_share (and then pay in full, so being near costs nothing).


def _share(env, command_name: str = COMMAND) -> torch.Tensor:
    return env.command_manager.get_term(command_name).hand_share()


def point_reach(env, length: float = 0.4, command_name: str = COMMAND) -> torch.Tensor:
    """exp(-d / length), d = palm to its point, mean of the hands with a point, times
    hand_share. Never flat: it pulls from the guard posture down to the floor."""
    cmd = env.command_manager.get_term(command_name)
    on = (cmd.magnitude > 0).float()
    return (cmd.hand_share() * torch.exp(-cmd.aim_error() / length)).sum(-1) / on.sum(-1).clamp(min=1.0)


def point_dir(env, command_name: str = COMMAND) -> torch.Tensor:
    """(1 + cos) / 2 of the angle between the hand (wrist to fingers) and the direction to
    its point, times hand_share, mean of the hands with one. 1 once the palm is on it."""
    cmd = env.command_manager.get_term(command_name)
    c = point_cos(env, command_name)
    near = (1.0 - cmd.aim_error() / 0.1).clamp(0.0, 1.0)
    on = (cmd.magnitude > 0).float()
    v = 0.5 * (1.0 + c)
    return (cmd.hand_share() * (near + (1.0 - near) * v)).sum(-1) / on.sum(-1).clamp(min=1.0)


def point_cos(env, command_name: str = COMMAND) -> torch.Tensor:
    """cos of the angle between where each hand points and the direction to its point [N, 2]:
    the palm's +z, or the normal of the fingertips' circle (HandTargetCommandCfg.reach_frame)."""
    cmd = env.command_manager.get_term(command_name)
    to = cmd.aim_w() - cmd.reach_pos_w()
    to = to / to.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return (cmd.reach_axis_w() * to).sum(-1)


def unless_pointing(env, func, command_name: str = COMMAND, **params) -> torch.Tensor:
    """A 0..1 posture reward that is paid in full while a hand is busy with its point."""
    s = _share(env, command_name).amax(-1)
    return s + (1.0 - s) * func(env, **params)


def torso_upright(env, std: float, asset_cfg) -> torch.Tensor:
    """mjlab's upright as a plain function: exp(-sin^2(tilt) / std^2) of one body."""
    q = env.scene[asset_cfg.name].data.body_link_quat_w[:, asset_cfg.body_ids].reshape(env.num_envs, 4)
    w, x, y, z = q.unbind(-1)
    up = torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x)], -1)
    return torch.exp(-up.square().sum(-1) / std**2)


def hands_rest_unless_pointing(env, command_name: str = COMMAND) -> torch.Tensor:
    """hands_rest for the hand that has nothing near, 1 for the one that does; 0..2."""
    s = _share(env, command_name)
    return (s + (1.0 - s) * _guard_each(env)).sum(-1)


def no_order(env, command_name: str = COMMAND) -> torch.Tensor:
    return (env.command_manager.get_term(command_name).magnitude <= 0).all(-1)


def _nothing_to_walk(env, command_name: str = COMMAND) -> torch.Tensor:
    """Feet with nothing to do: no order, or close enough and already facing the point."""
    cmd = env.command_manager.get_term(command_name)
    return no_order(env, command_name) | (cmd.face & (cmd.walk_left() <= 0.0) & (cmd.heading_error().abs() < 0.35))


def height_for_point(env, width: float = 0.2, command_name: str = COMMAND) -> torch.Tensor:
    """1 - |pelvis height - the one that suits the order| / width, 0 with no order (José,
    2026-12-08): tall on the way to a blue point; in the green, as low as the point is, also
    for the last steps. HandTargetCommand.asked_height."""
    cmd = env.command_manager.get_term(command_name)
    off = (env.scene["robot"].data.root_link_pos_w[:, 2] - cmd.asked_height())
    far = cmd.asked_height() >= cmd.cfg.pelvis_height[1] - 1e-4
    off = torch.where(far, off.clamp(max=0.0), off).abs()  # taller than tall is fine
    return (~no_order(env, command_name)) * (1.0 - off / width).clamp(0.0, 1.0)


def point_touch(env, length: float = 0.15, speed: float = 0.15, command_name: str = COMMAND) -> torch.Tensor:
    """The end of the story: standing still where the hands reach, as near the points as it gets.
    point_reach (``length`` 0.05 logged 0.0000: not felt from the 20-30 cm it starts at), only with nothing left to walk, times exp(-pelvis speed / speed)."""
    v = env.scene["robot"].data.root_link_lin_vel_w[:, :2].norm(dim=-1)
    return _nothing_to_walk(env, command_name) * torch.exp(-v / speed) * point_reach(env, length, command_name)


def touch_bonus(env, radius: float = 0.08, edge: float = 0.015, ring_std: float = 0.0,
                command_name: str = COMMAND) -> torch.Tensor:
    """The super prize of the green (José, 2026-12-09: "un super premio especial por lograr el
    cometido de tocar el punto"): per hand with a point within reach, a soft step that is
    1 with the hand on it and 0.5 at ``radius`` m; with ``ring_std`` > 0 also times how well
    the fingertips' ring fits the ball (ring_fit): the ring takes the ball exactly. Times
    hand_share, mean of the hands with one."""
    cmd = env.command_manager.get_term(command_name)
    on = (cmd.magnitude > 0).float()
    hit = torch.sigmoid((radius - cmd.aim_error()) / edge)
    if ring_std > 0:
        hit = hit * torch.exp(-(cmd.circle_radius() - cmd.object_size()).abs() / ring_std)
    return (cmd.hand_share() * hit).sum(-1) / on.sum(-1).clamp(min=1.0)


def ring_fit(env, std: float = 0.015, near: float = 0.25, command_name: str = COMMAND) -> torch.Tensor:
    """The fingers make a ring the size of the ball (José, 2026-12-09: "un aro que toma
    exactamente la esfera hipotética"): exp(-|ring radius - ball radius| / std), paid in full
    with the hand on the point and less the farther it is (exp(-d / near)): close by the hand
    takes the ball's shape, a bit farther it aims with it, far the fingers hardly count.
    Times hand_share (nothing in the blue), mean of the hands with a point."""
    cmd = env.command_manager.get_term(command_name)
    on = (cmd.magnitude > 0).float()
    fit = torch.exp(-(cmd.circle_radius() - cmd.object_size()).abs() / std)
    return (cmd.hand_share() * torch.exp(-cmd.aim_error() / near) * fit).sum(-1) / on.sum(-1).clamp(min=1.0)


def run_bonus(env, frac: float = 0.9, min_speed: float = 0.5, tall: float = 0.65,
              command_name: str = COMMAND) -> torch.Tensor:
    """The super prize of the blue (José, 2026-12-09: "y de correr ligero, para los puntos que
    están lejos"): ~1 while a far order asks at least ``min_speed`` m/s and the pelvis goes
    towards it at ``frac`` of that or more, upright (above ``tall`` m); 0 within reach."""
    cmd = env.command_manager.get_term(command_name)
    v_cmd = cmd.walk_velocity()
    speed = v_cmd.norm(dim=-1)
    along = (_vel_heading(env) * v_cmd).sum(-1) / speed.clamp(min=1e-6)
    fast = torch.sigmoid((along / speed.clamp(min=1e-6) - frac) / 0.05)
    far = (cmd.hand_share().amax(-1) < 0.5) & (speed > min_speed)
    up = env.scene["robot"].data.root_link_pos_w[:, 2] > tall
    return fast * (far & up).float()


def still_symmetry(env, std: float = 0.3) -> torch.Tensor:
    """rest_symmetry with no order only: two hands pointing need not mirror each other."""
    return no_order(env).float() * torch.exp(-asymmetry(env).square() / std**2)


def still_feet(env, sensor_name: str) -> torch.Tensor:
    """1 with a foot in the air and nothing to walk (José: "que se quede quieto y no pegando saltos")."""
    down = (env.scene[sensor_name].data.found > 0).reshape(env.num_envs, -1).all(-1)
    return (_nothing_to_walk(env) & ~down).float()


def still_joints(env, action_name: str = ACTION_TERM) -> torch.Tensor:
    """Sum of all joint speeds squared with no order, legs and waist only while
    pointing from the spot (rad^2/s^2, each joint at most 4)."""
    term = env.action_manager.get_term(action_name)
    v2 = env.scene["robot"].data.joint_vel[:, term.joint_ids].square().clamp(max=4.0)
    legs = v2[:, _joint_cols(env, LEG_WAIST_KEYS, action_name)].sum(-1)
    return torch.where(no_order(env), v2.sum(-1), 0.25 * legs * _nothing_to_walk(env).float())


def walk_no_turn(env) -> torch.Tensor:
    """Yaw rate squared: move in any direction, but keep facing forward."""
    return env.scene["robot"].data.root_link_ang_vel_w[:, 2].square()


def walk_turn(env, command_name: str = COMMAND) -> torch.Tensor:
    """(yaw rate - asked yaw rate)^2: turn what the order asks, else keep the heading."""
    w = env.command_manager.get_term(command_name).yaw_rate()
    return (env.scene["robot"].data.root_link_ang_vel_w[:, 2] - w).square()


def walk_face(env, command_name: str = COMMAND) -> torch.Tensor:
    """(1 + cos(heading error)) / 2: 1 facing the point, 0 with it behind. Pays
    from any angle; walk_heading_hold only near the end of the turn."""
    return 0.5 * (1.0 + env.command_manager.get_term(command_name).heading_error().cos())


def walk_heading_hold(env, std: float = 0.25, command_name: str = COMMAND) -> torch.Tensor:
    """exp(-dyaw^2 / std^2): still facing where it faced when the goal was
    given. walk_no_turn alone (yaw RATE) let RL learn to turn towards the
    goal (block 1: 34 deg mean drift, 69 deg on 'right')."""
    e = env.command_manager.get_term(command_name).heading_error()
    return torch.exp(-e.square() / std**2)


# Standing stage (José, 2026-12-06): "primero que se pare, se quede quieto,
# no se caiga ... sin torques excedidos, ni movimientos exagerados de
# reincorporación, con las plantas bien apoyadas, con correcciones a
# empujones bien hechas para que los pies no resbalen, las manos con los
# dedos en el ángulo medio de recorrido".
LEG_WAIST_KEYS = ("hip", "knee", "ankle", "waist")
FINGER_KEYS = ("thumb", "index", "middle", "ring", "pinky", "little")


def _joint_cols(env, keys, action_name: str = ACTION_TERM) -> torch.Tensor:
    term = env.action_manager.get_term(action_name)
    cache = getattr(term, "_cols_cache", None)
    if cache is None:
        cache = term._cols_cache = {}
    if keys not in cache:
        cache[keys] = torch.tensor([i for i, n in enumerate(term.joint_names) if any(k in n for k in keys)],
                                   device=env.device, dtype=torch.long)
    return cache[keys]


def home_pose(env, std: float = 0.15, action_name: str = ACTION_TERM) -> torch.Tensor:
    """exp(-mean((q - home)^2) / std^2) over legs and waist (rad): recover
    from a push with small corrections, not big re-balancing motions."""
    term = env.action_manager.get_term(action_name)
    cols = _joint_cols(env, LEG_WAIST_KEYS, action_name)
    robot = env.scene["robot"]
    ids = term.joint_ids[cols]
    d = robot.data.joint_pos[:, ids] - robot.data.default_joint_pos[:, ids]
    return torch.exp(-d.square().mean(-1) / std**2)


def fingers_mid(env, std: float = 0.25, action_name: str = ACTION_TERM) -> torch.Tensor:
    """exp(-mean(q_norm^2) / std^2) over the finger joints, q_norm = 0 at
    mid-range (equal muscles): hands relaxed half-open."""
    cols = _joint_cols(env, FINGER_KEYS, action_name)
    q = joint_pos_normalized(env, action_name)[:, cols]
    return torch.exp(-q.square().mean(-1) / std**2)


def leg_joint_vel(env, action_name: str = ACTION_TERM) -> torch.Tensor:
    """Sum of leg/waist joint speeds squared (rad^2/s^2)."""
    term = env.action_manager.get_term(action_name)
    ids = term.joint_ids[_joint_cols(env, LEG_WAIST_KEYS, action_name)]
    return env.scene["robot"].data.joint_vel[:, ids].square().sum(-1)


def hands_rest(env) -> torch.Tensor:
    """Guard posture for both hands, 0..2 (walking mode: no hand has a reach target)."""
    return _guard_each(env).sum(-1)


def _guard_each(env) -> torch.Tensor:
    """How much each hand is in its guard box, 0..1 [N, 2]."""
    from mjlab_tasks.velocity.mdp import _guard_points

    _, palms = _guard_points(env)
    x, z = palms[..., 0], palms[..., 2]
    y_own = palms[..., 1] * palms.new_tensor([1.0, -1.0])

    def out(v, lo, hi):
        return (lo - v).clamp(min=0.0) + (v - hi).clamp(min=0.0)

    d2 = out(x, 0.10, 0.20).square() + out(y_own, 0.04, 0.12).square() + out(z, 0.0, 0.20).square()
    return torch.exp(-d2 / 0.08**2)


def feet_slip(env, sensor_name: str, asset_cfg) -> torch.Tensor:
    """Foot xy speed squared while in contact (mjlab's feet_slip without
    the velocity-command gate: this family has no velocity command)."""
    asset = env.scene[asset_cfg.name]
    contact = (env.scene[sensor_name].data.found > 0).float()
    v = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2].square().sum(-1)
    return (v * contact).sum(-1)


def co_contraction(env, action_name: str = ACTION_TERM) -> torch.Tensor:
    """Mean co-contraction min(a_ag, a_ant) over joints. Logged with weight
    0 to watch how much the policy co-contracts; a later version maps it to
    joint stiffness."""
    a = env.action_manager.get_term(action_name).activations
    return torch.minimum(a[..., 0], a[..., 1]).mean(-1)


# ---------------------------------------------------------------- events


def push_all_directions(env, env_ids, max_xy: tuple[float, float] = (0.5, 0.6), min_frac: float = 0.3,
                        z: float = 0.2, ang: tuple[float, float, float] = (0.4, 0.4, 0.5),
                        start_scale: float = 0.3, ramp_steps: int = 0) -> None:
    """Stand stage push (José, 2026-12-06: "empujones más fuertes laterales y
    de todas las direcciones"). A kick added to the root velocity, like
    mjlab's push_by_setting_velocity, but the horizontal part has a uniform
    direction on the circle (a box range under-samples diagonals and
    over-samples weak kicks) and a magnitude in [min_frac, 1] x the
    ellipse (max_xy = front/back, sideways in m/s, sideways the strongest).
    Plus a vertical kick up to +-z m/s and a spin up to +-ang (roll, pitch,
    yaw) rad/s.

    Strength ramps linearly from start_scale to 1 over ramp_steps policy
    steps of this env (env.common_step_counter), so a policy trained on
    small pushes is not thrown at full kicks from the first iteration;
    ramp_steps=0 means full strength at once (the gate uses that).
    """
    from mjlab.envs.mdp.events import resolve_env_ids
    env_ids = resolve_env_ids(env, env_ids)
    n = len(env_ids)
    if n == 0:
        return
    dev = env.device
    scale = 1.0 if ramp_steps <= 0 else min(1.0, start_scale + (1 - start_scale) * env.common_step_counter / ramp_steps)
    th = torch.rand(n, device=dev) * 2 * torch.pi
    mag = min_frac + (1 - min_frac) * torch.rand(n, device=dev)
    dv = torch.zeros(n, 6, device=dev)
    dv[:, 0] = max_xy[0] * mag * torch.cos(th)
    dv[:, 1] = max_xy[1] * mag * torch.sin(th)
    dv[:, 2] = z * (2 * torch.rand(n, device=dev) - 1)
    dv[:, 3:] = torch.tensor(ang, device=dev) * (2 * torch.rand(n, 3, device=dev) - 1)
    rob = env.scene["robot"]
    vel = rob.data.root_link_vel_w[env_ids].clone()
    vel += scale * dv
    rob.write_root_link_velocity_to_sim(vel, env_ids=env_ids)
