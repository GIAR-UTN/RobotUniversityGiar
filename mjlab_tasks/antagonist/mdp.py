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


def walk_track(env, std: float = 0.25, command_name: str = COMMAND) -> torch.Tensor:
    """exp(-|v - v_cmd|^2 / std^2): the pelvis moves as the point and magnitude ask."""
    v_cmd = env.command_manager.get_term(command_name).walk_velocity()
    return torch.exp(-(_vel_heading(env) - v_cmd).square().sum(-1) / std**2)


def walk_arrive(env, std: float = 0.3, command_name: str = COMMAND) -> torch.Tensor:
    """exp(-d^2 / std^2): being on the point."""
    d = env.command_manager.get_term(command_name).walk_vector().norm(dim=-1)
    return torch.exp(-d.square() / std**2)


def walk_stand_still(env, command_name: str = COMMAND) -> torch.Tensor:
    """Pelvis horizontal speed squared once on the point."""
    cmd = env.command_manager.get_term(command_name)
    on = cmd.walk_vector().norm(dim=-1) <= cmd.cfg.walk_deadband
    return on.float() * _vel_heading(env).square().sum(-1)


def walk_no_turn(env) -> torch.Tensor:
    """Yaw rate squared: move in any direction, but keep facing forward."""
    return env.scene["robot"].data.root_link_ang_vel_w[:, 2].square()


def walk_heading_hold(env, std: float = 0.25, command_name: str = COMMAND) -> torch.Tensor:
    """exp(-dyaw^2 / std^2): still facing where it faced when the goal was
    given. walk_no_turn alone (yaw RATE) let RL learn to turn towards the
    goal (block 1: 34 deg mean drift, 69 deg on 'right')."""
    e = env.command_manager.get_term(command_name).heading_error()
    return torch.exp(-e.square() / std**2)


# Walk stage, "face" semantics (José, 2026-12-06: "quiero que apunte el
# centro del cuerpo, los ojos a la coordenada"): turn towards the point and
# walk to it forwards.


def walk_face(env, std: float = 0.5, command_name: str = COMMAND) -> torch.Tensor:
    """exp(-bearing^2 / std^2) while there is an order to move: the body
    (pelvis heading) points at the coordinate."""
    cmd = env.command_manager.get_term(command_name)
    return torch.exp(-cmd.walk_bearing().square() / std**2) * cmd.walk_moving().float()


def walk_turn(env, std: float = 0.5, command_name: str = COMMAND) -> torch.Tensor:
    """exp(-(wz - wz_cmd)^2 / std^2): turn towards the point at the asked
    rate, and don't spin once on it (asked rate 0)."""
    cmd = env.command_manager.get_term(command_name)
    wz = env.scene["robot"].data.root_link_ang_vel_w[:, 2]
    return torch.exp(-(wz - cmd.walk_yaw_rate()).square() / std**2)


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
    from mjlab_tasks.velocity.mdp import _guard_points

    _, palms = _guard_points(env)
    x, z = palms[..., 0], palms[..., 2]
    y_own = palms[..., 1] * palms.new_tensor([1.0, -1.0])

    def out(v, lo, hi):
        return (lo - v).clamp(min=0.0) + (v - hi).clamp(min=0.0)

    d2 = out(x, 0.10, 0.20).square() + out(y_own, 0.04, 0.12).square() + out(z, 0.0, 0.20).square()
    return torch.exp(-d2 / 0.08**2).sum(-1)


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
