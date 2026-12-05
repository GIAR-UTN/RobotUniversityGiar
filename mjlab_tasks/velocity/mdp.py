"""Observation terms that mjlab core doesn't ship but external G1 policies
were trained with."""
import torch


def phase(env, period: float, command_name: str) -> torch.Tensor:
    """Gait-phase clock [sin, cos] with `period` seconds, zeroed while the
    command is ~standing (|cmd| < 0.1). A verbatim port of unitree_rl_mjlab's
    src/tasks/velocity/mdp/observations.py::phase (Apache-2.0). Its G1
    velocity policy reads exactly this as observation slots 9-10."""
    global_phase = (env.episode_length_buf * env.step_dt) % period / period
    out = torch.zeros(env.num_envs, 2, device=env.device)
    out[:, 0] = torch.sin(global_phase * torch.pi * 2.0)
    out[:, 1] = torch.cos(global_phase * torch.pi * 2.0)
    standing = torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) < 0.1
    return torch.where(standing.unsqueeze(1), torch.zeros_like(out), out)


def gait_phase(env, period: float, offset: float = 0.5) -> torch.Tensor:
    """Per-leg gait-phase clock [sin_L, sin_R, cos_L, cos_R] with `period`
    seconds and a left/right `offset` (0.5 = alternating gait). No standing
    mask: the DWAQ blind-stairs policy (Rugiar-G1Edu-Velocity-DWAQ) was
    trained with the phase always running, and reads exactly these four
    values as the LAST four observation slots.

    Matches unitree_rl_lab / LeggedLab's DWAQ phase term
    (g1_dwaq_env.py::compute_current_observations: sin(phase) then
    cos(phase), each two legs) and deploy_mujoco2026's `gait_phase`
    observation (params period=0.8, offset=0.5)."""
    phase_left = (env.episode_length_buf * env.step_dt) % period / period
    phase_right = (phase_left + offset) % 1.0
    out = torch.zeros(env.num_envs, 4, device=env.device)
    out[:, 0] = torch.sin(phase_left * torch.pi * 2.0)
    out[:, 1] = torch.sin(phase_right * torch.pi * 2.0)
    out[:, 2] = torch.cos(phase_left * torch.pi * 2.0)
    out[:, 3] = torch.cos(phase_right * torch.pi * 2.0)
    return out


def joint_pos(env, asset_cfg) -> torch.Tensor:
    """Absolute joint positions (no default-pose subtraction).

    mjlab's own `joint_pos_rel` subtracts the entity's default pose, but the
    LEAPP velocity-height policy (Rugiar-G1Edu-Velocity-Height) does that
    subtraction *inside its own ONNX graph* from a fixed training default.
    Feeding it raw positions keeps the env's own reset pose free to differ
    without silently shifting the policy's observation."""
    asset = env.scene[asset_cfg.name]
    return asset.data.joint_pos[:, asset_cfg.joint_ids]


def joint_vel(env, asset_cfg) -> torch.Tensor:
    """Absolute joint velocities (default joint velocity is zero, so this is
    numerically identical to `joint_vel_rel` today, but explicit for the same
    reason as `joint_pos` above)."""
    asset = env.scene[asset_cfg.name]
    return asset.data.joint_vel[:, asset_cfg.joint_ids]


def root_quat_w(env, asset_cfg) -> torch.Tensor:
    """Root orientation quaternion in world frame, wxyz (mjlab's convention).

    The LEAPP graph needs the quaternion itself (it computes projected
    gravity internally), so the actor observation carries it instead of the
    derived projected-gravity vector."""
    asset = env.scene[asset_cfg.name]
    return asset.data.root_link_quat_w


def track_base_height(env, command_name: str, std: float = 0.2) -> torch.Tensor:
    """Exponential reward for tracking the command term's target base height.

    The mjlab-native counterpart of agile's `track_base_height_exp_smooth`:
    same exp(-error^2 / std^2) shape, but reads the height command straight
    from our `UniformVelocityHeightCommand` and the simulated root height
    (no low-pass filtering — mjlab's command is already smooth while
    standing/walking)."""
    term = env.command_manager.get_term(command_name)
    target = term.height_command
    actual = env.scene["robot"].data.root_link_pos_w[:, 2]
    return torch.exp(-torch.square(target - actual) / std**2)


def base_height_above_command(env, command_name: str, tolerance: float = 0.02,
                              scale: float = 0.05) -> torch.Tensor:
    """One-sided penalty for carrying the body HIGHER than the commanded
    height (José, 2026-12-04: walk faster crouched without raising the
    head). track_base_height pays for being close in both directions; this
    term only charges the cheap way out of a fast crouched gait, standing up
    a bit. With `upright` keeping the torso vertical, head height = pelvis
    height + a constant. ((z - target - tolerance) / scale)^2, capped at 2.25
    (7.5 cm over) so a fresh crouch command doesn't swamp every other term."""
    term = env.command_manager.get_term(command_name)
    excess = env.scene["robot"].data.root_link_pos_w[:, 2] - term.height_command - tolerance
    return (excess / scale).clamp(0.0, 1.5).square()


# --- Revo 2 hands (Rugiar-G1Edu-Hands) -------------------------------------


def hand_closure(env, asset_cfg, upper: torch.Tensor | None = None) -> torch.Tensor:
    """Mean normalized closure (0 open .. 1 closed) of the 6 actuated joints of
    each hand -> [N, 2] (left, right). ``asset_cfg.joint_names`` must list the
    12 actuated hand joints, left hand first."""
    asset = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    hi = asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids, 1]
    closure = (q / hi.clamp(min=1e-3)).clamp(0.0, 1.0)
    return closure.view(q.shape[0], 2, -1).mean(-1)


def track_grip(env, command_name: str, asset_cfg, std: float) -> torch.Tensor:
    """exp(-sum_hands (closure - grip_cmd)^2 / std^2), grip in command[:, 4:6]."""
    target = env.command_manager.get_command(command_name)[:, 4:6]
    err = (hand_closure(env, asset_cfg) - target).square().sum(-1)
    return torch.exp(-err / std**2)


# --- Hardware care ----------------------------------------------------------


def torque_saturation(env, threshold: float = 0.8, asset_name: str = "robot") -> torch.Tensor:
    """Penalty for driving any motor near its rated torque.

    Per actuator r = |force| / effort_limit (the actuator's forcerange, i.e.
    the effort limit the sim clamps at). Above ``threshold`` the excess is
    normalized to 0..1 and squared, then summed over actuators. Sitting on
    the clamp is what heats the real motors and makes motions abrupt, while
    plain L2 torque mostly sees the big leg motors; this term treats a 2 Nm
    finger and a 139 Nm knee alike."""
    asset = env.scene[asset_name]
    cache = env.__dict__.setdefault("_rugiar_effort_limit", {})
    if asset_name not in cache:
        ids = asset.indexing.ctrl_ids
        ids = ids.cpu().numpy() if hasattr(ids, "cpu") else ids
        hi = env.sim.mj_model.actuator_forcerange[ids, 1]
        cache[asset_name] = torch.as_tensor(hi, dtype=torch.float32, device=env.device).clamp(min=1e-3)
    ratio = asset.data.actuator_force.abs() / cache[asset_name]
    excess = ((ratio - threshold) / (1.0 - threshold)).clamp(min=0.0)
    return excess.square().sum(-1)


# --- Hands away from the legs ------------------------------------------------

# The URDF spells the two hands differently (left_thumb_tip_Link vs
# right_thumb_tip), hence the regexes.
HAND_POINTS = tuple(f"^{s}_{b}$" for s in ("left", "right")
                    for b in ("base_link", "thumb_tip(_Link)?", "index_tip(_Link)?", "pinky_tip(_Link)?"))
LEG_SEGMENTS = tuple((f"{s}_{a}", f"{s}_{b}") for s in ("left", "right")
                     for a, b in (("hip_pitch_link", "knee_link"), ("knee_link", "ankle_roll_link")))


def _hand_leg_axis_distance(env, asset_name: str = "robot") -> torch.Tensor:
    """[N, P, S] distance from each hand point (palm + 3 fingertips per hand)
    to each leg bone axis (hip->knee, knee->ankle, both legs), in meters."""
    asset = env.scene[asset_name]
    cache = env.__dict__.setdefault("_rugiar_hand_leg_ids", {})
    if asset_name not in cache:
        pts, _ = asset.find_bodies(HAND_POINTS, preserve_order=True)
        a, _ = asset.find_bodies([s[0] for s in LEG_SEGMENTS], preserve_order=True)
        b, _ = asset.find_bodies([s[1] for s in LEG_SEGMENTS], preserve_order=True)
        cache[asset_name] = tuple(torch.as_tensor(x, device=env.device) for x in (pts, a, b))
    pts, a, b = cache[asset_name]
    pos = asset.data.body_link_pos_w
    p = pos[:, pts].unsqueeze(2)            # [N, P, 1, 3]
    A = pos[:, a].unsqueeze(1)              # [N, 1, S, 3]
    AB = (pos[:, b] - pos[:, a]).unsqueeze(1)
    t = ((p - A) * AB).sum(-1) / AB.square().sum(-1).clamp(min=1e-6)
    closest = A + t.clamp(0.0, 1.0).unsqueeze(-1) * AB
    return (p - closest).norm(dim=-1)


def hand_leg_clearance(env, margin: float, asset_name: str = "robot") -> torch.Tensor:
    """Penalty for bringing a hand close to a leg (José, 2026-12-04: the hands
    must not hit the legs). Contact sensors only fire once geoms touch; this
    term starts earlier: for every hand point within ``margin`` of a leg bone
    axis the normalized intrusion ((margin - d) / margin, 0..1) is squared and
    summed. ``margin`` is on the bone AXIS, so it includes the leg's own
    radius (calibrated against mj_geomDistance, see the task cfg)."""
    d = _hand_leg_axis_distance(env, asset_name)
    return ((margin - d) / margin).clamp(min=0.0).square().sum(dim=(1, 2))


def contact_count(env, sensor_names, force_threshold: float = 1.0) -> torch.Tensor:
    """Sum of mjlab's self_collision_cost over several contact sensors:
    substeps (of the sensor's force history) with any contact above
    ``force_threshold`` newtons."""
    from mjlab.tasks.velocity.mdp import self_collision_cost

    return sum(self_collision_cost(env, n, force_threshold) for n in sensor_names)


# --- Precise velocity tracking (v4) ------------------------------------------


def track_lin_vel_xy_fine(env, command_name: str, std: float = 0.15) -> torch.Tensor:
    """exp(-|v_xy cmd - v_xy|^2 / std^2), body frame, xy only.

    mjlab's track_linear_velocity (std 0.5, plus a z-velocity error) still
    pays ~70% when a 0.3 m/s lateral command is ignored, which is how v3
    lost its sidestep. This sharp, xy-only twin makes small lateral
    commands -- and sideways drift while walking forward -- worth tracking."""
    cmd = env.command_manager.get_command(command_name)[:, :2]
    actual = env.scene["robot"].data.root_link_lin_vel_b[:, :2]
    return torch.exp(-(cmd - actual).square().sum(-1) / std**2)


def track_yaw_rate_fine(env, command_name: str, std: float = 0.25) -> torch.Tensor:
    """exp(-(wz cmd - wz)^2 / std^2), yaw rate only (the stock term also
    charges roll/pitch rates, which a gait always has)."""
    cmd = env.command_manager.get_command(command_name)[:, 2]
    actual = env.scene["robot"].data.root_link_ang_vel_b[:, 2]
    return torch.exp(-(cmd - actual).square() / std**2)


# --- Guard posture: hands tucked, protected (v5) ------------------------------
#
# José, 2026-12-04: the hands are the most valuable part of the robot. Keep
# them as close as possible to the body's centre axis, but never touching the
# torso or each other, with no joint at its limit -- "the gesture of someone
# protecting their hands". Everything is measured in the torso_link frame, so
# the posture is the same standing, crouched or leaning. Calibrated with
# scratchpad/guard_study.py (mj_geomDistance on the real meshes): the most
# tucked collision-free pose with every arm joint <= 70 % of its travel puts
# each palm ~13 cm in front of the torso, ~7 cm off the midline, 5-12 cm above
# torso_link (belly / low chest), 5 cm from the torso surface and 8-10 cm from
# the other hand.

GUARD_HAND_BODIES = ("left_base_link", "right_base_link")  # Revo 2 palms


def _guard_points(env, asset_name: str = "robot"):
    """(hand points in torso frame [N, 8, 3], palms in torso frame [N, 2, 3]).
    Points = palm + thumb/index/pinky tips per hand, HAND_POINTS order
    (left 4, then right 4)."""
    from mjlab.utils.lab_api.math import quat_apply_inverse

    asset = env.scene[asset_name]
    cache = env.__dict__.setdefault("_rugiar_guard_ids", {})
    if asset_name not in cache:
        pts, _ = asset.find_bodies(HAND_POINTS, preserve_order=True)
        torso, _ = asset.find_bodies(("torso_link",), preserve_order=True)
        cache[asset_name] = (torch.as_tensor(pts, device=env.device), int(torso[0]))
    pts, torso = cache[asset_name]
    pos = asset.data.body_link_pos_w
    o = pos[:, torso].unsqueeze(1)
    q = asset.data.body_link_quat_w[:, torso].unsqueeze(1)
    p = pos[:, pts] - o
    local = quat_apply_inverse(q.expand(-1, p.shape[1], -1).reshape(-1, 4), p.reshape(-1, 3)).view(p.shape)
    return local, local[:, [0, 4]]


def hand_guard_pose(env, x_range=(0.10, 0.20), y_range=(0.04, 0.12), z_range=(0.0, 0.20),
                    std: float = 0.08, asset_name: str = "robot") -> torch.Tensor:
    """Reward (0..1) for each palm inside the guard box, torso frame: x in front,
    |y| on its OWN side of the midline (a crossed hand is outside the box), z
    at belly / low-chest height. Outside the box it decays as
    exp(-dist_to_box^2 / std^2). Mean over the two hands.

    The box's inner faces encode "as close to the centre axis as possible";
    the clearance terms below keep that from becoming a touch."""
    _, palms = _guard_points(env, asset_name)
    x, z = palms[..., 0], palms[..., 2]
    y_own = palms[..., 1] * palms.new_tensor([1.0, -1.0])  # left palm +y, right palm -y

    def out(v, lo, hi):
        return (lo - v).clamp(min=0.0) + (v - hi).clamp(min=0.0)

    d2 = out(x, *x_range).square() + out(y_own, *y_range).square() + out(z, *z_range).square()
    return torch.exp(-d2 / std**2).mean(dim=-1)


def hand_torso_clearance(env, margin: float = 0.13, z_range=(-0.10, 0.40),
                         asset_name: str = "robot") -> torch.Tensor:
    """Penalty before a hand reaches the torso: every hand point closer than
    ``margin`` to the torso's vertical axis (torso frame, between pelvis and
    neck) adds ((margin - d) / margin)^2. Axis -> surface offset is ~10 cm
    in front of the chest (guard_study.py), so 0.13 keeps ~3-5 cm of air."""
    local, _ = _guard_points(env, asset_name)
    zc = local[..., 2].clamp(*z_range)
    d = torch.sqrt(local[..., 0].square() + local[..., 1].square() + (local[..., 2] - zc).square())
    return ((margin - d) / margin).clamp(min=0.0).square().sum(dim=-1)


def hand_hand_clearance(env, margin: float = 0.12, asset_name: str = "robot") -> torch.Tensor:
    """Penalty before the hands touch each other: every (left point, right
    point) pair closer than ``margin`` adds ((margin - d) / margin)^2. In the
    guard study the palms sat 13-17 cm apart with 8-10 cm of surface gap."""
    local, _ = _guard_points(env, asset_name)
    left, right = local[:, :4].unsqueeze(2), local[:, 4:].unsqueeze(1)
    d = (left - right).norm(dim=-1)
    return ((margin - d) / margin).clamp(min=0.0).square().sum(dim=(1, 2))


def joint_range_comfort(env, threshold: float = 0.8, asset_cfg=None) -> torch.Tensor:
    """Penalty for joints near either end of their travel: per joint, the
    position as a fraction of the half-range from the centre; beyond
    ``threshold`` the excess (normalised to 0..1) is squared and summed.
    Stricter than mjlab's dof_pos_limits (soft limit 0.9) so the arms settle
    in a relaxed pose instead of resting against a stop."""
    from mjlab.managers.scene_entity_config import SceneEntityCfg

    asset_cfg = asset_cfg or SceneEntityCfg("robot")
    asset = env.scene[asset_cfg.name]
    lim = asset.data.joint_pos_limits[:, asset_cfg.joint_ids]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    mid, half = lim.mean(-1), (lim[..., 1] - lim[..., 0]).clamp(min=1e-6) / 2
    frac = (q - mid).abs() / half
    return ((frac - threshold) / (1.0 - threshold)).clamp(min=0.0).square().sum(dim=-1)


# ---------------------------------------------------------------------------
# v6 (José, 2026-12-04): flat feet. v4 stood on the OUTER edge of both soles
# (8-11 deg of roll) with the ankle-roll joints pushed past their stop
# (104-119 % of the half-range), and crouched with ankle pitch at its limit.
# On the real robot that is a 2 cm line of support and a motor loading the
# mechanical stop. See scratchpad feet_eval.py / feet_side.py.

FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")


def feet_flat(env, sensor_name: str = "feet_ground_contact", asset_name: str = "robot") -> torch.Tensor:
    """Penalty for a tilted sole while that foot is on the ground: the
    squared horizontal part of gravity in the foot frame (= sin^2 of the
    sole's tilt; 10 deg -> 0.03 per foot). Swing feet are free."""
    from mjlab.utils.lab_api.math import quat_apply_inverse

    asset = env.scene[asset_name]
    cache = env.__dict__.setdefault("_rugiar_feet_ids", {})
    if asset_name not in cache:
        ids, _ = asset.find_bodies(FOOT_BODIES, preserve_order=True)
        cache[asset_name] = torch.as_tensor(ids, device=env.device)
    ids = cache[asset_name]
    q = asset.data.body_link_quat_w[:, ids]                      # [B, 2, 4]
    g = torch.tensor((0.0, 0.0, -1.0), device=env.device).expand(q.shape[0] * q.shape[1], 3)
    g_foot = quat_apply_inverse(q.reshape(-1, 4), g).view(q.shape[0], q.shape[1], 3)
    tilt_sq = g_foot[..., :2].square().sum(-1)                   # [B, 2]
    found = env.scene[sensor_name].data.found
    in_contact = (found > 0).float() if found is not None else torch.ones_like(tilt_sq)
    cost = (tilt_sq * in_contact).sum(-1)
    env.extras.setdefault("log", {})["Metrics/foot_tilt_deg"] = torch.rad2deg(
        torch.asin(tilt_sq.clamp(max=1.0).sqrt())).mean()
    return cost


def physics_blowup(env, max_joint_vel: float = 100.0, max_root_vel: float = 15.0,
                   asset_name: str = "robot") -> torch.Tensor:
    """Termination: an env whose physics exploded (non-finite state, joint
    speeds far beyond any motor's, the base flying off). hands_v5/v6 on
    Kaggle saw step rewards of 1e9-1e31 from such envs, which poisoned the
    critic and the obs normaliser and ended the run within minutes. Ending
    the episode resets that env on this very step, so its garbage never
    reaches the next observation."""
    asset = env.scene[asset_name]
    jv = asset.data.joint_vel
    rv = asset.data.root_link_lin_vel_w
    bad = ~torch.isfinite(jv).all(-1) | ~torch.isfinite(rv).all(-1) | ~torch.isfinite(asset.data.joint_pos).all(-1)
    bad |= jv.abs().nan_to_num(0.0).max(-1).values > max_joint_vel
    bad |= rv.norm(dim=-1).nan_to_num(0.0) > max_root_vel
    return bad


def turn_in_place(env, command_name: str, wz_min: float = 0.3, vxy_max: float = 0.05,
                  asset_name: str = "robot") -> torch.Tensor:
    """Squared base xy speed while the command is a pure turn.

    José (2026-12-05): the smaller the turning circle the better. v6 turns in
    place with a 0.06-0.10 m radius; the plain velocity tracking barely sees
    that drift, this term looks only at it."""
    cmd = env.command_manager.get_command(command_name)
    pure = (cmd[:, :2].norm(dim=-1) < vxy_max) & (cmd[:, 2].abs() > wz_min)
    v = env.scene[asset_name].data.root_link_lin_vel_b[:, :2]
    return v.square().sum(-1) * pure.float()
