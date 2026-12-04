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
