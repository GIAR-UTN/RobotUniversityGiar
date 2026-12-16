"""Two hand targets: the "click where to go" control.

Command layout (8 wide), one block of 4 per hand, left first:

    [lx, ly, lz, lm,  rx, ry, rz, rm]

* ``x, y, z`` -- where the target is, in meters, relative to the pelvis in
  its HEADING frame (yaw only: x forward, y left, z up). The target itself
  is a fixed point in the world; this vector is recomputed every step, so it
  shrinks as the robot gets there -- like clicking a spot in a game, not
  pushing a joystick.
* ``m`` -- the magnitude, 0..1: how strongly that hand should go for its
  target. 0 = no target for that hand (it rests).

How a policy reads the target is up to how it was trained; this task trains
it as "bring that palm to that point, walking there if it is out of reach".
On a gamepad the natural mapping is one stick per hand for x/y and L1/L2 for
the magnitude, but that is a driver choice, not part of the policy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat

from .reach_zones import FIGURE, ReachFigure, turn_order

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
    from mjlab.viewer.debug_visualizer import DebugVisualizer

PALM_BODIES = ("left_base_link", "right_base_link")  # Revo 2 palms
# Palm centre in the palm body's frame (between the base collision box and
# the finger roots; the fingers extend along +z of left/right_base_link).
PALM_OFFSET = (0.0, 0.0, 0.06)
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# Revo 2 fingertips (regexes: the left hand's bodies end in _tip_Link, the right's in _tip)
TIP_BODIES = tuple(f"{side}_{f}_tip(_Link)?" for side in ("left", "right") for f in FINGERS)


@dataclass(kw_only=True)
class HandTargetCommandCfg(CommandTermCfg):
    entity_name: str = "robot"

    near_x: tuple[float, float] = (0.15, 0.55)
    """Forward offset of a target within arm's reach (heading frame)."""
    near_y_out: tuple[float, float] = (-0.15, 0.45)
    """Sideways offset towards the hand's OWN side (mirrored for the right)."""
    near_z: tuple[float, float] = (-0.45, 0.55)
    """Height relative to the pelvis (pelvis ~0.72 m: floor-ish to head-high)."""

    rel_far_envs: float = 0.15
    """Share of targets placed out of reach, so the robot has to walk."""
    far_distance: tuple[float, float] = (0.8, 2.0)
    far_angle: tuple[float, float] = (-math.pi / 2, math.pi / 2)

    rel_idle_hand: float = 0.25
    """Probability that a hand gets no target (m = 0)."""
    rel_shared_target: float = 0.15
    """Probability that both hands get the same point (bimanual reach)."""
    magnitude_range: tuple[float, float] = (0.3, 1.0)

    walk_axis: bool = False
    """Walking mode (José, 2026-12-05/06): both hand blocks carry the SAME
    point, like a cursor in a ~1 m square around the robot. x, y, z are
    ALWAYS a real position in space (here a point on the floor, seen from
    the pelvis in its heading frame, so z ~ -pelvis height); the point is
    WHERE to go (ahead, behind, to a side: walk there without turning). The
    magnitude is an extra channel; in this mode it is the speed (1 = the
    gait's top speed in that direction), drawn as the radius of the circle
    on the floor around the point.
    The first antagonist policy learns only this, so the whole body
    coordinates a gait; grasping, kicking etc. branch from its weights."""
    walk_square: float = 1.0
    """Half-side of the square the goal is sampled in (m, heading frame)."""
    walk_ring: tuple[float, float] | None = None
    """If set, (r_min, r_max) m: the goal is drawn on a ring ("corona")
    around the robot instead of the square -- any direction, at a distance
    in that range (José, 2026-12-07: "apuntan a toda la corona ... puntos
    lejanos, de 2 o 3 metros"). Both hand blocks carry the same point."""
    walk_max_speed: tuple[float, float, float] = (1.0, 0.6, 0.4)
    """Top speed forward, backward, sideways (m/s): the v6.8 teacher's envelope."""
    walk_gain: float = 1.5
    """Speed is also capped at walk_gain x distance, so the robot slows down and stops on the point."""
    walk_deadband: float = 0.1
    rel_stand: float = 0.15
    """Walking mode: share of "stand" commands: both targets zero, magnitude
    zero (José, 2026-12-06: "targets izq y der a cero, con cero
    intensidad"). Magnitude 0 means no order in this family; the rewards
    still use the spot where the robot stood (target_w), so it learns to
    stay there and come back after a push."""
    walk_magnitude: tuple[float, float] = (0.2, 1.0)
    walk_z: tuple[float, float] = (0.0, 0.0)
    """Height of the point above the floor (m), drawn per command, the same
    for both blocks. The walk stage uses (0, 0.2) (José, 2026-12-07: "que
    tenga un mínimo ruido de 0 a 20 cm, para que no quede aplastado en el
    espacio"): practically on the floor, never numerically constant."""
    walk_far: bool = False
    """The SAME point in both hands, anywhere in the figure's far (blue) band, in
    any direction (stage walk_far): turn to face it and go there, the faster the
    farther out it is, stopping once it enters the reach zone. See give_far."""
    far_speed: tuple[float, float] = (0.2, 1.5)
    """walk_far: asked speed (m/s) at the band's inner border and outer edge."""
    rel_edge: float = 0.0
    """walk_far: share of the points placed right on the outer edge (top speed)."""
    reach_frame: str = "palm"
    """What a hand reaches with (José, 2026-12-09): "palm", the palm centre and its +z axis (wrist
    to fingers); or "fingertips", the circle the five fingertips make: its centre is where the
    hand is, the normal of its plane (taken towards the fingers) is where it points, so the best
    paid hand closes its fingers round the point and faces it. See reach_pos_w / reach_axis_w."""
    object_radius: float = 0.0
    """If > 0 (stage point_volume; José, 2026-12-09): the magnitude is the SIZE of the object at
    the point, a ball of radius magnitude x object_radius m, and the fingertips should make a ring
    of that radius round it (circle_radius). The walking speed then ignores it (walk_magnitude)."""
    rel_size: tuple[float, float] = (1.0, 1.0)
    """With object_radius: each hand's magnitude is drawn in this range, so the ball sizes vary."""
    walk_point: bool = False
    """Walk and point (stage walk_point, with walk_far; José, 2026-12-08): the point goes on
    existing inside the green zone, where each HAND goes to its own one (left target,
    left hand). Far: the legs; near: hands and legs together; see hand_share."""
    brake_decel: float | None = None
    """Far orders (face): the asked speed never exceeds sqrt(2 x brake_decel x metres left), so
    it can stop where the walking ends (José, 2026-12-10: it ran into the green and overshot --
    1.5 m/s at the blue's edge and 0.2 m/s at the green's are only 0.34 m apart). m/s^2; None = off."""
    stop_level: float = 1.0
    """Level where the legs stop bringing the robot closer. walk_point goes on, ever slower, into the green."""
    share_levels: tuple[float, float] = (1.2, 0.9)
    """walk_point: a hand starts to go for its point at the first level and is all for it at the second."""
    rel_near: float = 0.0
    rel_one_point: float = 0.0
    """walk_point: share of orders given straight in the green zone, and of near/spot orders with one hand only."""
    rel_approach: float = 0.0
    """walk_point: share of orders that are the whole story (José, 2026-12-08): a far point held for
    approach_hold s, then left in the world, so it comes closer as the robot walks, enters the
    green, and the hands get approach_stay s with it."""
    approach_hold: tuple[float, float] = (0.5, 3.0)
    approach_stay: tuple[float, float] = (5.0, 8.0)
    order_fit: tuple[float, float, float] | None = None
    """walk_point/point_volume (José, 2026-12-09: train the TRANSIENT, not the steady state): when
    set, (a, b, hold) -- rel_order_fit of the orders last a + b x d0 + hold s, d0 = farthest hand to
    its point (m) when the order is given; an approach order adds its approach_hold before. The
    same rule as the web's random points (MjlabWalkTargetAdapter._order_fit). None = the old
    lengths (resampling_time_range, approach_hold + approach_stay), every older stage unchanged."""
    rel_hand_near: float = 0.0
    """Points brought to the hands (José, 2026-12-10, "como con un bebé: se las acercamos"): share of
    the orders whose point is drawn right next to where EACH hand is now, nearer more often than
    farther (hand_near_dist), above it more often than below (hand_near_up), so every small move
    toward it pays and the hands climb order after order. They last hand_near_s (fixed). The rest
    keep the stage's mix (a few far points, so walking is not forgotten). 0 = off (old stages)."""
    hand_near_dist: tuple[float, float] = (0.03, 0.30)
    """Distance (m) of a brought point from its hand: lo + (hi - lo) x U^2, dense near the hand."""
    hand_near_up: float = 0.75
    """Probability that a brought point is above its hand rather than below."""
    hand_near_s: float = 3.0
    """Length (s) of a brought-point order, fixed."""
    rel_order_fit: float = 0.7
    """With order_fit: share of the orders sized by it; the rest keep the long stays (5-7 s), so
    holding still at the point is not forgotten."""
    rel_low_z: float = 0.0
    low_z: tuple[float, float] = (0.0, 0.2)
    rel_new_z: float = 0.0
    new_z: tuple[float, float] = (0.0, 0.0)
    """point_volume's curriculum: share of the orders drawn in new_z, the slice this portion added
    on top of the last one (José, 2026-12-09: more points where it is new)."""
    """walk_point: share of the orders whose point is drawn in low_z instead of all of walk_z (stage
    point_volume keeps part of its orders on the floor, the skill it starts from)."""
    pelvis_height: tuple[float, float] = (0.36, 0.72)
    """walk_point: pelvis height (m) for a point in the green at 0.2 m or lower / 0.75 m or higher; see asked_height."""
    near_level: tuple[float, float] = (0.5, 1.0)
    point_half_gap: tuple[float, float] = (0.0, 0.2)
    """walk_point: each hand's point is this far (m) to its own side of the place asked for."""
    point_jitter: float = 0.08
    walk_two: bool = False
    """One point PER HAND, in the figure's outer band (stage walk_two), as the
    two sticks give them: the same point = displacement without turning, one
    hand only = the same; different angles = turn that angle (reach_zones.turn_order)."""
    rel_one_hand: float = 0.2
    rel_different: float = 0.45
    """Shares of walk_two orders; the rest have the same point in both hands."""
    rel_carried: float = 0.8
    """walk_two, walk_far: share of the orders (without a turn) whose points travel with the
    robot (a held stick). The others stay fixed in the world: walk there and stop."""
    turn_gain: float = 2.0
    turn_max: float = 1.0
    """Asked yaw rate = turn_gain x angle left, at most turn_max (rad/s)."""

    def build(self, env: ManagerBasedRlEnv) -> "HandTargetCommand":
        return HandTargetCommand(self, env)


class HandTargetCommand(CommandTerm):
    cfg: HandTargetCommandCfg

    def __init__(self, cfg: HandTargetCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.entity_name]
        ids, _ = self.robot.find_bodies(PALM_BODIES, preserve_order=True)
        self._palm_ids = torch.as_tensor(ids, device=self.device)
        self._palm_offset = torch.tensor(PALM_OFFSET, device=self.device)
        tips, _ = self.robot.find_bodies(TIP_BODIES, preserve_order=True)
        self._tip_ids = torch.as_tensor(tips, device=self.device).view(2, len(FINGERS))
        self.target_w = torch.zeros(self.num_envs, 2, 3, device=self.device)
        self.magnitude = torch.zeros(self.num_envs, 2, device=self.device)
        self._command = torch.zeros(self.num_envs, 8, device=self.device)
        # walk_two: points that travel with the robot (heading frame, xy).
        self.carried = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # (the order: see give_sticks and reach_zones.turn_order)
        self._a0 = torch.zeros(self.num_envs, 2, device=self.device)
        self._a1 = torch.zeros(self.num_envs, 2, device=self.device)
        self._lv = torch.zeros(self.num_envs, 2, device=self.device)
        self.turn = torch.zeros(self.num_envs, device=self.device)
        # walk_far order (give_far): each hand's point keeps its bearing in the
        # world; heading_yaw0 is the bearing of the point (the mean of the two).
        self.face = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.bearing = torch.zeros(self.num_envs, 2, device=self.device)
        self.plant_in = torch.full((self.num_envs,), float("inf"), device=self.device)  # s until a held point is left in the world
        # Viewer only, never in training (None there). The walking policies so
        # far saw ONE point, the same in both blocks, 1 m or more away: at the
        # figure's edge they crawl and with a single hand they do not walk
        # (legged_gym/scripts/two_stick_probe.py). With a distance here, the
        # policy gets that known order -- both blocks, this many metres away
        # in the direction of walk_vector() -- while target_w keeps the two real
        # points. Leave it None for a policy trained on two points.
        self.walk_bridge_m: float | None = None
        # Walking mode: the heading (yaw) when the current goal was given;
        # the policy should keep it (walk sideways/back, don't turn).
        self.heading_yaw0 = torch.zeros(self.num_envs, device=self.device)
        self.metrics["palm_error"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["active_hands"] = torch.zeros(self.num_envs, device=self.device)

    # Geometry shared with the rewards.

    def pelvis_frame(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(pelvis position [N, 3], heading quaternion [N, 4])."""
        return self.robot.data.root_link_pos_w, yaw_quat(self.robot.data.root_link_quat_w)

    def palm_pos_w(self) -> torch.Tensor:
        """Palm centres in the world [N, 2, 3]."""
        pos = self.robot.data.body_link_pos_w[:, self._palm_ids]
        quat = self.robot.data.body_link_quat_w[:, self._palm_ids]
        off = self._palm_offset.expand(self.num_envs, 2, 3)
        return pos + quat_apply(quat.reshape(-1, 4), off.reshape(-1, 3)).view(self.num_envs, 2, 3)

    def palm_axis_w(self) -> torch.Tensor:
        """+z of each palm body, wrist to fingers, in the world [N, 2, 3]."""
        q = self.robot.data.body_link_quat_w[:, self._palm_ids]
        w, x, y, z = q.unbind(-1)
        return torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)

    def fingertips_w(self) -> torch.Tensor:
        """The five fingertips of each hand in the world [N, 2, 5, 3], thumb first."""
        return self.robot.data.body_link_pos_w[:, self._tip_ids]

    def fingertip_circle_w(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The circle the fingertips make: centre [N, 2, 3] (their mean) and unit normal [N, 2, 3]
        of their best plane (Newell's method round thumb, index, middle, ring, pinky), turned
        to the side the fingers point to (the palm's +z), so a hand closing round a ball looks at it."""
        p = self.fingertips_w()
        c = p.mean(-2)
        d = p - c.unsqueeze(-2)
        n = torch.cross(d, d.roll(-1, dims=-2), dim=-1).sum(-2)
        n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        n = n * torch.where((n * self.palm_axis_w()).sum(-1, keepdim=True) < 0, -1.0, 1.0)
        return c, n

    def reach_pos_w(self) -> torch.Tensor:
        """Where each hand is, for reaching its point [N, 2, 3]: see cfg.reach_frame."""
        return self.fingertip_circle_w()[0] if self.cfg.reach_frame == "fingertips" else self.palm_pos_w()

    def reach_axis_w(self) -> torch.Tensor:
        """Where each hand points [N, 2, 3], unit: see cfg.reach_frame."""
        return self.fingertip_circle_w()[1] if self.cfg.reach_frame == "fingertips" else self.palm_axis_w()

    def palm_error(self) -> torch.Tensor:
        """Hand-to-target distance per hand [N, 2] (reach_pos_w: the palm, or the fingertips' circle)."""
        return (self.reach_pos_w() - self.target_w).norm(dim=-1)

    # CommandTerm API.

    @property
    def command(self) -> torch.Tensor:
        return self._command

    def yaw(self) -> torch.Tensor:
        q = self.robot.data.root_link_quat_w
        return torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))

    def heading_error(self) -> torch.Tensor:
        """Walking mode: yaw now minus yaw when the goal was given, wrapped (rad)."""
        return torch.remainder(self.yaw() - self.heading_yaw0 + math.pi, 2 * math.pi) - math.pi

    def walk_vector(self) -> torch.Tensor:
        """Walking mode: the goal relative to the pelvis, heading frame, xy [N, 2]:
        the mean of the targets that carry an order (magnitude > 0). With none
        (stand) both count: target_w is then the spot to stay on."""
        pos, heading = self.pelvis_frame()
        w = (self.magnitude > 0).float()
        w = torch.where(w.sum(-1, keepdim=True) > 0, w, torch.ones_like(w))
        goal = (self.target_w * w.unsqueeze(-1)).sum(1) / w.sum(-1, keepdim=True)
        rel = quat_apply_inverse(heading, goal - pos)[:, :2]
        ids = (self.turn != 0).nonzero().flatten()
        if len(ids):  # turning: the direction to walk is where the points will coincide
            rel[ids] = self._polar(ids, self._a1[ids]).mean(1)
        return rel

    def walk_magnitude(self) -> torch.Tensor:
        """Mean magnitude of the hands that carry an order, 0 if none [N]. With object_radius the
        magnitude is a size, not a speed: 1 for any order."""
        if self.cfg.object_radius > 0:
            return (self.magnitude > 0).any(-1).float()
        return self.magnitude.sum(-1) / (self.magnitude > 0).sum(-1).clamp(min=1)

    def object_size(self) -> torch.Tensor:
        """Radius (m) of the ball at each hand's point [N, 2] (object_radius x magnitude; 0 = none)."""
        return self.magnitude * self.cfg.object_radius

    def circle_radius(self) -> torch.Tensor:
        """Radius of the fingertips' ring [N, 2]: their mean distance to its centre."""
        p = self.fingertips_w()
        return (p - p.mean(-2, keepdim=True)).norm(dim=-1).mean(-1)

    def walk_moving(self) -> torch.Tensor:
        """Is there an order to move: magnitude > 0 and the point beyond the deadband [N] bool."""
        return (self.walk_magnitude() > 0) & (self.walk_vector().norm(dim=-1) > self.cfg.walk_deadband)

    def walk_velocity(self) -> torch.Tensor:
        """Walking mode: the velocity the command asks for, heading frame [N, 2]:
        towards the point, at magnitude x the top speed in that direction,
        slowing down near it, zero on it."""
        rel = self.walk_vector()
        dist = rel.norm(dim=-1)
        u = rel / dist.unsqueeze(-1).clamp(min=1e-6)
        lv, stop = self.figure.level(rel[:, 0], rel[:, 1]), self.cfg.stop_level
        s = (lv - 1.0) / (self.figure.outer - 1.0)
        slow, fast = self.cfg.far_speed
        fade = ((lv - stop) / (1.0 - stop)).clamp(0.0, 1.0) if stop < 1.0 else (s > 0.0).float()
        # walk_far: the turn first (nothing to walk with the point beside or behind).
        far = (self.walk_magnitude() * (slow + (fast - slow) * s.clamp(0.0, 1.0)) * fade
               * self.heading_error().cos().clamp(min=0.0))
        if self.cfg.brake_decel:
            far = torch.minimum(far, (2.0 * self.cfg.brake_decel * self.walk_left()).sqrt())
        fwd, back, side = self.cfg.walk_max_speed
        cx = torch.where(u[:, 0] >= 0, torch.full_like(dist, fwd), torch.full_like(dist, back))
        top = 1.0 / ((u[:, 0] / cx).square() + (u[:, 1] / side).square()).sqrt().clamp(min=1e-6)
        speed = torch.minimum(self.walk_magnitude() * top, self.cfg.walk_gain * (dist - self.cfg.walk_deadband))
        # First the turn: no walking with 90 deg or more to go, full speed once done.
        speed = speed * (1.0 - self.turn_left().abs() / (math.pi / 2)).clamp(min=0.0)
        speed = speed.clamp(min=0.0) * (dist > self.cfg.walk_deadband).float()
        return u * torch.where(self.face, far, speed).unsqueeze(-1)

    def walk_left(self) -> torch.Tensor:
        """Metres left to walk [N]: to the point, or (walk_far) until it is within reach."""
        rel = self.walk_vector()
        stop = self.cfg.stop_level
        lv = self.figure.level(rel[:, 0], rel[:, 1]).clamp(min=stop)
        return rel.norm(dim=-1) * torch.where(self.face, 1.0 - stop / lv, torch.ones_like(lv))

    def asked_height(self) -> torch.Tensor:
        """walk_point: the pelvis height that suits the order [N]: tall in the blue, whatever the point's
        height; from the border of the green inwards, as low as the point is (still walking or not)."""
        lo, hi = self.cfg.pelvis_height
        on, rel = (self.magnitude > 0).float(), self.walk_vector()
        green = ((1.02 - self.figure.level(rel[:, 0], rel[:, 1])) / 0.05).clamp(0.0, 1.0)
        z = (self.target_w[..., 2] * on).sum(-1) / on.sum(-1).clamp(min=1.0)
        low = ((0.75 - z) / 0.55).clamp(0.0, 1.0) * on.amax(-1)
        return hi - (hi - lo) * low * green * green * (3.0 - 2.0 * green)

    def hand_share(self) -> torch.Tensor:
        """walk_point: how much each hand goes for its point, 0 (far: the legs' business) .. 1 (near) [N, 2]."""
        p, (lo, hi) = self.hand_points(), self.cfg.share_levels
        s = ((lo - self.figure.level(p[..., 0], p[..., 1])) / (lo - hi)).clamp(0.0, 1.0)
        return s * s * (3.0 - 2.0 * s) * (self.magnitude > 0)

    def aim_w(self, gap: float = 0.14) -> torch.Tensor:
        """Where each palm should go [N, 2, 3]: its own point. Two points closer than
        ``gap`` would make the hands collide, so then each stays to its own side of them."""
        t = self.target_w
        yaw = self.yaw()
        left = torch.stack([-yaw.sin(), yaw.cos(), torch.zeros_like(yaw)], -1)
        apart = ((t[:, 0] - t[:, 1]) * left).sum(-1)
        close = (self.magnitude > 0).all(-1) & ((t[:, 0] - t[:, 1]).norm(dim=-1) < gap)
        push = 0.5 * (gap - apart) * close
        return t + torch.stack([push, -push], -1).unsqueeze(-1) * left.unsqueeze(1)

    def aim_error(self) -> torch.Tensor:
        """Palm to aim_w distance per hand [N, 2]."""
        return (self.reach_pos_w() - self.aim_w()).norm(dim=-1)

    def set_walk(self, env_ids: torch.Tensor, x: float, y: float = 0.0, magnitude: float = 1.0) -> None:
        """External control (stick, MCP, a vision process): go to (x, y) m in
        the heading frame at ``magnitude`` x top speed. Both targets equal."""
        for hand in (0, 1):
            self.set_floor_target(env_ids, hand, x, y, magnitude)

    def set_floor_target(self, env_ids: torch.Tensor, hand: int, x: float, y: float, magnitude: float) -> None:
        """One hand's point on the floor, (x, y) m in the heading frame."""
        self.set_target(env_ids, hand, torch.tensor([float(x), float(y), 0.0], device=self.device), magnitude)
        self.target_w[env_ids, hand, 2] = 0.0
        self.heading_yaw0[env_ids] = self.yaw()[env_ids]

    @property
    def figure(self) -> ReachFigure:
        return FIGURE

    def hand_points(self) -> torch.Tensor:
        """Both targets relative to the pelvis, heading frame, xy [N, 2, 2]."""
        pos, heading = self.pelvis_frame()
        q = heading.unsqueeze(1).expand(-1, 2, 4).reshape(-1, 4)
        return quat_apply_inverse(q, (self.target_w - pos.unsqueeze(1)).reshape(-1, 3)).view(-1, 2, 3)[..., :2]

    def _update_metrics(self) -> None:
        if self.cfg.walk_axis:
            self.metrics["palm_error"] += self.walk_vector().norm(dim=-1) * self._env.step_dt / max(
                self._env.max_episode_length_s, 1e-6)
            return
        active = (self.magnitude > 0).float()
        err = (self.palm_error() * active).sum(-1) / active.sum(-1).clamp(min=1.0)
        self.metrics["palm_error"] += err * self._env.step_dt / max(self._env.max_episode_length_s, 1e-6)
        self.metrics["active_hands"] = active.sum(-1)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        dev = self.device
        self.carried[env_ids], self.turn[env_ids], self.face[env_ids] = False, 0.0, False
        u = lambda lo_hi, *shape: torch.empty(*shape, device=dev).uniform_(*lo_hi)  # noqa: E731

        if self.cfg.walk_axis and self.cfg.walk_point:
            self._resample_point(env_ids)
            return

        if self.cfg.walk_axis and self.cfg.walk_far:
            m = u(self.cfg.walk_magnitude, n)
            m[torch.rand(n, device=dev) < self.cfg.rel_stand] = 0.0
            level = u((1.0, self.figure.outer), n)
            level[torch.rand(n, device=dev) < self.cfg.rel_edge] = self.figure.outer
            self.give_far(env_ids, u((-math.pi, math.pi), n), level, m,
                          torch.rand(n, device=dev) < self.cfg.rel_carried)
            self.target_w[env_ids, :, 2] = u(self.cfg.walk_z, n).unsqueeze(1)
            return

        if self.cfg.walk_axis and self.cfg.walk_two:
            fig = self.figure
            a, lv = u((-math.pi, math.pi), n, 2), u((1.0, fig.outer), n, 2)
            kind = torch.rand(n, device=dev)
            same = kind >= self.cfg.rel_different
            a[same, 1], lv[same, 1] = a[same, 0], lv[same, 0]
            # Half of the turns: one hand straight ahead, the usual way to ask for one.
            ahead = ~same & (torch.rand(n, device=dev) < 0.5)
            a[ahead, torch.randint(0, 2, (n,), device=dev)[ahead]] = 0.0
            m = u(self.cfg.walk_magnitude, n, 1).expand(n, 2).clone()
            one = same & (kind < self.cfg.rel_different + self.cfg.rel_one_hand)
            m[one, torch.randint(0, 2, (n,), device=dev)[one]] = 0.0
            stand = torch.rand(n, device=dev) < self.cfg.rel_stand
            m[stand] = 0.0
            self.give_sticks(env_ids, a, lv, m)
            self.carried[env_ids] &= ~same | (torch.rand(n, device=dev) < self.cfg.rel_carried)
            self.target_w[env_ids, :, 2] = u(self.cfg.walk_z, n).unsqueeze(1)
            return

        if self.cfg.walk_axis:
            if self.cfg.walk_ring is not None:
                r, a = u(self.cfg.walk_ring, n), u((-math.pi, math.pi), n)
                xy = torch.stack([r * torch.cos(a), r * torch.sin(a)], -1)
            else:
                h = self.cfg.walk_square
                xy = torch.stack([u((-h, h), n), u((-h, h), n)], -1)
            stand = torch.rand(n, device=dev) < self.cfg.rel_stand
            xy[stand] = 0.0
            local = torch.zeros(n, 2, 3, device=dev)
            local[..., :2] = xy.unsqueeze(1)
            pos, heading = self.pelvis_frame()
            q = heading[env_ids].unsqueeze(1).expand(n, 2, 4).reshape(-1, 4)
            w = pos[env_ids].unsqueeze(1) + quat_apply(q, local.reshape(-1, 3)).view(n, 2, 3)
            w[..., 2] = u(self.cfg.walk_z, n).unsqueeze(1)  # a real point on (or just above) the floor
            self.heading_yaw0[env_ids] = self.yaw()[env_ids]
            self.target_w[env_ids] = w
            m = u(self.cfg.walk_magnitude, n)
            m[stand] = 0.0  # magnitude 0 = no order: the whole command is zeros, stay put
            self.magnitude[env_ids] = m.unsqueeze(1).expand(n, 2)
            return

        # Near targets, per hand, heading frame. y is towards the hand's own side.
        local = torch.stack([u(self.cfg.near_x, n, 2), u(self.cfg.near_y_out, n, 2), u(self.cfg.near_z, n, 2)], -1)
        local[:, 1, 1] *= -1.0  # right hand: own side is -y
        # Far targets: both hands share a point ahead, at reaching height.
        far = torch.rand(n, device=dev) < self.cfg.rel_far_envs
        if far.any():
            k = int(far.sum())
            r, a = u(self.cfg.far_distance, k), u(self.cfg.far_angle, k)
            p = torch.stack([r * torch.cos(a), r * torch.sin(a), u((-0.1, 0.4), k)], -1)
            local[far] = p.unsqueeze(1).expand(k, 2, 3)
        shared = (torch.rand(n, device=dev) < self.cfg.rel_shared_target) & ~far
        if shared.any():  # one point on the midline, both hands
            mid = local[shared, 0] * local.new_tensor([1.0, 0.0, 1.0])
            local[shared] = mid.unsqueeze(1).expand(-1, 2, 3)

        pos, heading = self.pelvis_frame()
        q = heading[env_ids].unsqueeze(1).expand(n, 2, 4).reshape(-1, 4)
        self.target_w[env_ids] = pos[env_ids].unsqueeze(1) + quat_apply(q, local.reshape(-1, 3)).view(n, 2, 3)

        m = u(self.cfg.magnitude_range, n, 2)
        idle = torch.rand(n, 2, device=dev) < self.cfg.rel_idle_hand
        idle[far] = False
        m[idle] = 0.0
        self.magnitude[env_ids] = m

    def _resample_point(self, ids: torch.Tensor) -> None:
        """walk_point's choreography, one scene per order, in any sequence: no order (be
        still); a far point held by the sticks (walk); a fixed place in the blue that
        becomes green on the way (walk, then point); a place already in the green."""
        n, dev, cfg, fig = len(ids), self.device, self.cfg, self.figure
        u = lambda lo, hi, *s: torch.empty(*(s or (n,)), device=dev).uniform_(lo, hi)  # noqa: E731
        kind = torch.rand(n, device=dev)
        stand = kind < cfg.rel_stand
        near = ~stand & (kind < cfg.rel_stand + cfg.rel_near)
        approach = ~stand & ~near & (kind < cfg.rel_stand + cfg.rel_near + cfg.rel_approach)
        held = approach | (~stand & ~near & (torch.rand(n, device=dev) < cfg.rel_carried))
        level = u(1.0, fig.outer)
        level[torch.rand(n, device=dev) < cfg.rel_edge] = fig.outer
        level = torch.where(near, u(*cfg.near_level), level)
        a = u(-math.pi, math.pi)
        # Half of the near places are ahead: where they are after walking up to them.
        a = torch.where(near & (torch.rand(n, device=dev) < 0.5), u(-0.5, 0.5), a)
        # Held: the same point in both hands, as in walk_far, or (half) each its own; one stick alone too.
        own = (~held | approach | (torch.rand(n, device=dev) < 0.5)).float()
        gap = torch.stack([u(*cfg.point_half_gap)] * 2, -1) * own.unsqueeze(-1) * torch.tensor([1.0, -1.0], device=dev)
        mag = (~stand).float().unsqueeze(-1).expand(n, 2).clone()
        if cfg.object_radius > 0:
            mag = mag * u(*cfg.rel_size, n, 2)  # a ball of its own size in each hand
        one = ~stand & (torch.rand(n, device=dev) < cfg.rel_one_point)
        mag[one, torch.randint(0, 2, (n,), device=dev)[one]] = 0.0
        self.give_place(ids, a, level, gap, mag, held, u(-cfg.point_jitter, cfg.point_jitter, n, 2, 2) * own.view(n, 1, 1))
        hold = u(*cfg.approach_hold)
        self.plant_in[ids] = torch.where(approach, hold, torch.full_like(hold, float("inf")))
        self.time_left[ids] = torch.where(approach, hold + u(*cfg.approach_stay), self.time_left[ids])
        z = u(*cfg.walk_z)
        if cfg.rel_low_z > 0.0 or cfg.rel_new_z > 0.0:
            pick = torch.rand(n, device=dev)
            z = torch.where(pick < cfg.rel_low_z, u(*cfg.low_z), z)
            z = torch.where((pick >= cfg.rel_low_z) & (pick < cfg.rel_low_z + cfg.rel_new_z), u(*cfg.new_z), z)
        z2 = (z.unsqueeze(-1) + u(-0.05, 0.05, n, 2) * own.unsqueeze(-1)).clamp(*cfg.walk_z)
        self.target_w[ids, :, 2] = z2
        if cfg.rel_hand_near > 0.0:
            self._bring_to_hands(ids, ~stand & (torch.rand(n, device=dev) < cfg.rel_hand_near), mag)
            approach = approach & torch.isfinite(self.plant_in[ids])
        if cfg.order_fit is not None:  # the order lasts as long as the hands take to settle
            a_s, b_s, hold_s = cfg.order_fit
            on = self.magnitude[ids] > 0
            d0 = torch.where(on, self.aim_error()[ids], torch.zeros_like(z2)).amax(-1)
            plant = torch.where(approach, self.plant_in[ids], torch.zeros_like(d0))
            fit = (torch.rand(n, device=dev) < cfg.rel_order_fit)
            self.time_left[ids] = torch.where(fit, plant + a_s + b_s * d0 + hold_s, self.time_left[ids])

    def _bring_to_hands(self, ids: torch.Tensor, pick: torch.Tensor, mag: torch.Tensor) -> None:
        """For the orders ``pick`` [n]: each hand's point a short way from where that hand is now
        (cfg.rel_hand_near), fixed in the world, for hand_near_s seconds."""
        cfg, dev, fig = self.cfg, self.device, self.figure
        sub = ids[pick]
        m = len(sub)
        if m == 0:
            return
        lo, hi = cfg.hand_near_dist
        d = lo + (hi - lo) * torch.rand(m, 2, device=dev) ** 2
        v = torch.randn(m, 2, 3, device=dev)
        v = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        up = torch.rand(m, 2, device=dev) < cfg.hand_near_up
        v[..., 2] = torch.where(up, v[..., 2].abs(), -v[..., 2].abs())
        want = self.reach_pos_w()[sub] + d.unsqueeze(-1) * v
        want[..., 2] = want[..., 2].clamp(*cfg.walk_z)
        # In the heading frame round the root, as give_far/_place measure it; never inside the torso.
        yaw, root = self.yaw()[sub].unsqueeze(-1), self.robot.data.root_link_pos_w[sub].unsqueeze(1)
        rx, ry = want[..., 0] - root[..., 0], want[..., 1] - root[..., 1]
        x, y = yaw.cos() * rx + yaw.sin() * ry, -yaw.sin() * rx + yaw.cos() * ry
        level = fig.level(x, y).clamp(min=fig.inner * 1.05, max=fig.outer)
        mag_sub = mag[pick].clone()
        none = (mag_sub <= 0).all(-1)
        mag_sub[none] = 1.0 if cfg.object_radius <= 0 else 0.7
        self.give_far(sub, torch.atan2(y, x), level, mag_sub, torch.zeros(m, dtype=torch.bool, device=dev))
        self.target_w[sub, :, 2] = want[..., 2]
        self.plant_in[sub] = float("inf")
        self.time_left[sub] = cfg.hand_near_s

    def give_place(self, ids, angle, level, gap, magnitude, held, jitter=0.0) -> None:
        """give_far with each hand's point ``gap`` m [n, 2] to the left of the place at
        (angle, level) [n], as seen by a robot that faces it."""
        c, s = angle.cos(), angle.sin()
        r = level / self.figure.level(c, s)
        xy = (torch.stack([r * c, r * s], -1).unsqueeze(1) + gap.unsqueeze(-1) * torch.stack([-s, c], -1).unsqueeze(1) + jitter)
        lv = self.figure.level(xy[..., 0], xy[..., 1]).clamp(max=self.figure.outer)
        self.give_far(ids, torch.atan2(xy[..., 1], xy[..., 0]), lv, magnitude, held)

    def _polar(self, ids: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Points at the order's levels in directions ``a`` [n, 2] -> xy [n, 2, 2], heading frame."""
        c, s = a.cos(), a.sin()
        return (self._lv[ids] / self.figure.level(c, s)).unsqueeze(-1) * torch.stack([c, s], -1)

    def _place(self, ids: torch.Tensor) -> None:
        """Put the order's points around the robot; their angle is what is left to turn."""
        f = self.turn_left()[ids].abs() / self.turn[ids].abs().clamp(min=1e-6)
        a = self._a1[ids] + (self._a0[ids] - self._a1[ids]) * f.unsqueeze(-1)
        a = torch.where((self.turn[ids] == 0).unsqueeze(-1), self._a0[ids], a)
        a = torch.where(self.face[ids].unsqueeze(-1), self.bearing[ids] - self.yaw()[ids].unsqueeze(-1), a)
        xy, yaw = self._polar(ids, a), self.yaw()[ids].unsqueeze(1)
        c, s, pos = yaw.cos(), yaw.sin(), self.robot.data.root_link_pos_w[ids]
        self.target_w[ids, :, 0] = pos[:, :1] + c * xy[..., 0] - s * xy[..., 1]
        self.target_w[ids, :, 1] = pos[:, 1:2] + s * xy[..., 0] + c * xy[..., 1]

    def give_sticks(self, ids: torch.Tensor, angle: torch.Tensor, level: torch.Tensor, magnitude: torch.Tensor) -> None:
        """A NEW order from two held sticks, [n, 2] each, left hand first:
        direction (rad, heading frame), level in the figure, magnitude (0 = that
        hand has none). Give it once, when the sticks change: the turn counts
        from the heading the robot has now."""
        turn, a0, a1 = turn_order(angle)
        both = (magnitude > 0).all(-1)
        turn = torch.where(both, turn, torch.zeros_like(turn)).clamp(-2.97, 2.97)  # 170 deg: never the other way round
        self.face[ids] = False
        self.turn[ids], self._a0[ids], self._lv[ids] = turn, a0, level
        self._a1[ids] = torch.where((turn != 0).unsqueeze(-1), a1, a0)
        self.magnitude[ids] = magnitude
        self.heading_yaw0[ids] = self.yaw()[ids] + turn  # the heading to end with
        some = (magnitude > 0).any(-1)
        self.carried[ids] = some
        self._place(ids)
        self.target_w[ids, :, 2] = 0.0
        stand = ids[~some]
        self.target_w[stand, :, :2] = self.robot.data.root_link_pos_w[stand, :2].unsqueeze(1)

    def give_far(self, ids: torch.Tensor, angle: torch.Tensor, level: torch.Tensor, magnitude: torch.Tensor,
                 held: torch.Tensor) -> None:
        """A NEW order: direction (rad, heading frame now, + = left), level in the
        figure and magnitude (0 = none), [n] = the same point for both hands (what the
        stage trains) or [n, 2] = one per hand, left first; and whether it is held by a
        stick [n]. The robot ends up facing it (them). Held: each point keeps its
        direction in the WORLD and its level, so the robot turns to it once and then
        goes on that way. Not held: a fixed spot in the world."""
        angle, level, magnitude = (v if v.dim() == 2 else v.unsqueeze(-1).expand(len(ids), 2)
                                   for v in (angle, level, magnitude))
        self.give_sticks(ids, angle, level, magnitude)
        on = magnitude > 0
        some, yaw = on.any(-1), self.yaw()[ids]
        self.turn[ids] = 0.0
        self.bearing[ids] = yaw.unsqueeze(-1) + angle
        mean = (self._polar(ids, angle) * on.unsqueeze(-1)).sum(1)
        self.heading_yaw0[ids] = yaw + torch.atan2(mean[:, 1], mean[:, 0]) * (mean.norm(dim=-1) > 0.01)
        self.face[ids], self.carried[ids] = some, some & held
        self.plant_in[ids] = float("inf")
        self._place(ids[some])

    def update_sticks(self, ids: torch.Tensor, level: torch.Tensor, magnitude: torch.Tensor) -> None:
        """Same order, sticks pushed more or less: the turn goes on."""
        self._lv[ids], self.magnitude[ids] = level, magnitude

    def turn_left(self) -> torch.Tensor:
        """What is left of the order's turn, signed, 0 once done or overshot (rad) [N]."""
        left = -self.heading_error() * self.turn.sign()
        left = torch.minimum(left.clamp(min=0.0), self.turn.abs()) * self.turn.sign()
        return torch.where(self.face, -self.heading_error(), left)

    def yaw_rate(self) -> torch.Tensor:
        """The yaw rate the order asks for (rad/s) [N]."""
        return (-self.cfg.turn_gain * self.heading_error()).clamp(-self.cfg.turn_max, self.cfg.turn_max)

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        self.plant_in -= self._env.step_dt
        self.carried &= self.plant_in > 0.0
        ids = self.carried.nonzero().flatten()
        if len(ids):
            self._place(ids)
        pos, heading = self.pelvis_frame()
        spot = self.face & ~self.carried  # a fixed spot: its bearing changes on the way, kept once within reach
        if spot.any():
            spot &= self.walk_left() > 0.0
            d = self.walk_vector()
            self.heading_yaw0[:] = torch.where(spot, self.yaw() + torch.atan2(d[:, 1], d[:, 0]), self.heading_yaw0)
        if self.cfg.walk_axis and self.walk_bridge_m is not None:
            rel = self.walk_vector()
            u = rel / rel.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            block = torch.cat([u * self.walk_bridge_m, -pos[:, 2:3], self.walk_magnitude().unsqueeze(-1)], -1)
            block = block * self.walk_moving().unsqueeze(-1)  # points cancel out or no order -> zeros
            self._command[:] = block.repeat(1, 2)
            return
        rel = self.target_w - pos.unsqueeze(1)
        q = heading.unsqueeze(1).expand(-1, 2, 4).reshape(-1, 4)
        local = quat_apply_inverse(q, rel.reshape(-1, 3)).view(self.num_envs, 2, 3)
        # No target -> zeros. A walk_far point that is within reach is none either:
        # that zone belongs to another policy (the viewer does not send it), so
        # "arrived" and "no order" are one and the same for this one: stand.
        # walk_point is the policy that takes it on from there: it always sees it.
        mag = self.magnitude if self.cfg.walk_point else self.magnitude * (~self.face.unsqueeze(-1) | (self.figure.level(local[..., 0], local[..., 1]) > 1.0))
        local = local * (mag > 0).unsqueeze(-1)
        self._command[:] = torch.cat([local, mag.unsqueeze(-1)], -1).reshape(self.num_envs, 8)

    # External control (driver / web): set a target in the heading frame.

    def set_target(self, env_ids: torch.Tensor, hand: int, local_xyz: torch.Tensor, magnitude: float) -> None:
        pos, heading = self.pelvis_frame()
        self.target_w[env_ids, hand] = pos[env_ids] + quat_apply(heading[env_ids], local_xyz.expand(len(env_ids), 3))
        self.magnitude[env_ids, hand] = magnitude
        self.carried[env_ids] = False
        self.turn[env_ids], self.face[env_ids] = 0.0, False
        self.time_left[env_ids] = float("inf")  # hold until changed

    ghosts: list = []
    """Viewer only: (qpos, rgba, label) robots drawn see-through, e.g. the tutor's correction (point_correct.py)."""
    arrows: list = []
    """Viewer only: (start, end, rgba) extra arrows, e.g. where the tutor's harness pulls the pelvis."""

    def _ghost_model(self, rgba):
        import copy
        cache = self.__dict__.setdefault("_ghost_models", {})
        if rgba not in cache:
            m = copy.deepcopy(self._env.sim.mj_model)
            for gi in range(m.ngeom):
                if m.geom_contype[gi] != 0 or m.geom_conaffinity[gi] != 0:
                    m.geom_rgba[gi, 3] = 0
                else:
                    m.geom_rgba[gi] = rgba
            cache[rgba] = m
        return cache[rgba]

    def _debug_vis_impl(self, visualizer: "DebugVisualizer") -> None:
        for qpos, rgba, label in self.ghosts:
            visualizer.add_ghost_mesh(qpos, self._ghost_model(tuple(rgba)), alpha=float(rgba[3]), label=label)
        for p0, p1, rgba in self.arrows:
            visualizer.add_arrow(p0, p1, tuple(rgba), width=0.012)
        self._draw_points(visualizer)

    def _draw_points(self, visualizer: "DebugVisualizer") -> None:
        if self.cfg.walk_axis:
            self._walk_vis(visualizer)
            return
        colors = ((0.2, 0.5, 1.0, 0.8), (1.0, 0.4, 0.2, 0.8))  # left blue, right orange
        palms = self.palm_pos_w()
        for i in visualizer.get_env_indices(self.num_envs):
            for h in range(2):
                m = float(self.magnitude[i, h])
                if m <= 0.0:
                    continue
                t = self.target_w[i, h].cpu().numpy()
                visualizer.add_sphere(t, 0.02 + 0.04 * m, colors[h])
                visualizer.add_arrow(palms[i, h].cpu().numpy(), t, colors[h], width=0.005)

    def _walk_vis(self, visualizer: "DebugVisualizer") -> None:
        """Walking mode, drawn on the floor around the robot, turning with it:
          * the banded ellipse (reach_zones): blue = far, the robot walks
            there; green = within the hands' reach; red = the torso's own
            place;
          * one point per hand, left magenta and right orange, with a line from
            the robot. A thin line = no order for the feet (within reach);
          * the velocity the command asks for (green arrow) and the pelvis'
            actual velocity (white arrow), 1 m/s = 1 m, so "is it obeying?"
            is one glance.
        """
        pos, heading = self.pelvis_frame()
        v_cmd = self.walk_velocity()
        v_now = quat_apply_inverse(heading, self.robot.data.root_link_lin_vel_w)[:, :2]
        points = self.hand_points()
        fig, yaw = self.figure, self.yaw()
        # (the viser viewer has ONE opacity per primitive type)
        bands = ((fig.outer, (0.1, 0.35, 1.0, 0.65)), (1.0, (0.05, 0.7, 0.2, 0.65)), (fig.inner, (0.85, 0.1, 0.1, 0.65)))
        hands = ((0.9, 0.1, 0.8, 1.0), (1.0, 0.4, 0.1, 1.0))
        for i in visualizer.get_env_indices(self.num_envs):
            base = pos[i].cpu().numpy().copy()
            c, sn = math.cos(float(yaw[i])), math.sin(float(yaw[i]))
            mat = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
            for k, (lv, col) in enumerate(bands):
                base[2] = 0.004 + 0.004 * k
                visualizer.add_ellipsoid(base, np.array([fig.reach[0] * lv, fig.reach[1] * lv, 0.002]), mat, col)
            base[2] = 0.02
            for h, col in enumerate(hands):
                m = float(self.magnitude[i, h])
                x, y = (float(v) for v in points[i, h])
                if m <= 0.0 and fig.level(x, y) < fig.inner * 0.99:
                    continue  # released: no point
                p = base + mat @ np.array([x, y, 0.0])
                # left a bit wider than right, so both show on the same spot
                visualizer.add_cylinder(p, p + [0.0, 0.0, 0.01 + 0.01 * h], 0.05 - 0.018 * h, col)
                visualizer.add_cylinder(base, p, 0.007 if m > 0 else 0.002, col)
                z = float(self.target_w[i, h, 2])
                size = m * self.cfg.object_radius
                if m > 0 and (z > 0.05 or size > 0):  # the object: a ball at its height (its own size in point_volume) on a thin stem
                    top = p + [0.0, 0.0, z - p[2]]
                    visualizer.add_cylinder(p, top, 0.003, col)
                    visualizer.add_sphere(top, size if size > 0 else 0.03, col)
            for v, col, dz in ((v_cmd[i], (0.1, 0.9, 0.3, 0.9), 0.03), (v_now[i], (1.0, 1.0, 1.0, 0.9), 0.05)):
                w = mat @ np.array([float(v[0]), float(v[1]), 0.0])
                if np.linalg.norm(w) > 0.02:
                    base[2] = dz
                    visualizer.add_arrow(base.copy(), base + w, col, width=0.012)
