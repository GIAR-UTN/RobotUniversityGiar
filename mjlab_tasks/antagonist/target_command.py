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

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
    from mjlab.viewer.debug_visualizer import DebugVisualizer

PALM_BODIES = ("left_base_link", "right_base_link")  # Revo 2 palms
# Palm centre in the palm body's frame (between the base collision box and
# the finger roots; the fingers extend along +z of left/right_base_link).
PALM_OFFSET = (0.0, 0.0, 0.06)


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
    walk_face: bool = False
    """Walking mode, "face" semantics (José, 2026-12-06): the robot turns so
    the centre of its body -- and its eyes -- point at the coordinate, and
    walks there forwards. Off = the first walk policies' semantics (walk
    to the point without turning; still used by the stand stage)."""
    walk_turn_gain: float = 2.0
    """Face mode: asked yaw rate = gain x bearing to the point (rad/s per rad), clamped."""
    walk_max_yaw_rate: float = 1.0
    rel_follow: float = 0.0
    """Face mode: share of commands where the point is a cursor FIXED IN THE
    ROBOT'S VIEW (re-placed every step in its heading frame), like the
    stick: a point held diagonally ahead makes the robot walk in circles."""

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
        self.target_w = torch.zeros(self.num_envs, 2, 3, device=self.device)
        self.magnitude = torch.zeros(self.num_envs, 2, device=self.device)
        self._command = torch.zeros(self.num_envs, 8, device=self.device)
        # Walking mode: the heading (yaw) when the current goal was given;
        # the policy should keep it (walk sideways/back, don't turn).
        self.heading_yaw0 = torch.zeros(self.num_envs, device=self.device)
        # Face mode: cursor envs keep their point fixed in the heading frame.
        self.follow = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.follow_local = torch.zeros(self.num_envs, 2, device=self.device)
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

    def palm_error(self) -> torch.Tensor:
        """Palm-to-target distance per hand [N, 2]."""
        return (self.palm_pos_w() - self.target_w).norm(dim=-1)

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
        """Walking mode: the goal relative to the pelvis, heading frame, xy [N, 2]
        (mean of the two, equal, targets)."""
        pos, heading = self.pelvis_frame()
        return quat_apply_inverse(heading, self.target_w.mean(1) - pos)[:, :2]

    def walk_bearing(self) -> torch.Tensor:
        """Face mode: angle from the robot's heading to the point (rad, +left) [N]."""
        rel = self.walk_vector()
        return torch.atan2(rel[:, 1], rel[:, 0])

    def walk_moving(self) -> torch.Tensor:
        """Is there an order to move: magnitude > 0 and the point beyond the deadband [N] bool."""
        return (self.magnitude.mean(-1) > 0) & (self.walk_vector().norm(dim=-1) > self.cfg.walk_deadband)

    def walk_yaw_rate(self) -> torch.Tensor:
        """Face mode: the yaw rate asked for, turning towards the point [N]."""
        r = (self.cfg.walk_turn_gain * self.walk_bearing()).clamp(-self.cfg.walk_max_yaw_rate,
                                                                  self.cfg.walk_max_yaw_rate)
        return r * self.walk_moving().float()

    def walk_velocity(self) -> torch.Tensor:
        """Walking mode: the velocity the command asks for, heading frame [N, 2]:
        towards the point, at magnitude x the top speed in that direction,
        slowing down near it, zero on it."""
        rel = self.walk_vector()
        dist = rel.norm(dim=-1)
        u = rel / dist.unsqueeze(-1).clamp(min=1e-6)
        fwd, back, side = self.cfg.walk_max_speed
        cx = torch.where(u[:, 0] >= 0, torch.full_like(dist, fwd), torch.full_like(dist, back))
        top = 1.0 / ((u[:, 0] / cx).square() + (u[:, 1] / side).square()).sqrt().clamp(min=1e-6)
        if self.cfg.walk_face:
            # Forwards towards the point, faster the better it faces it:
            # a point behind or to the side means turn first, then walk.
            top = torch.full_like(dist, fwd) * u[:, 0].clamp(min=0.0)
        speed = torch.minimum(self.magnitude.mean(-1) * top, self.cfg.walk_gain * (dist - self.cfg.walk_deadband))
        speed = speed.clamp(min=0.0) * (dist > self.cfg.walk_deadband).float()
        return u * speed.unsqueeze(-1)

    def set_walk(self, env_ids: torch.Tensor, x: float, y: float = 0.0, magnitude: float = 1.0) -> None:
        """External control (stick, MCP, a vision process): go to (x, y) m in
        the heading frame at ``magnitude`` x top speed. Both targets equal."""
        for hand in (0, 1):
            self.set_target(env_ids, hand, torch.tensor([float(x), float(y), 0.0], device=self.device), magnitude)
        self.target_w[env_ids, :, 2] = 0.0  # on the floor
        self.heading_yaw0[env_ids] = self.yaw()[env_ids]
        self.follow[env_ids] = False  # an external caller re-places the point itself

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
        u = lambda lo_hi, *shape: torch.empty(*shape, device=dev).uniform_(*lo_hi)  # noqa: E731

        if self.cfg.walk_axis:
            h = self.cfg.walk_square
            xy = torch.stack([u((-h, h), n), u((-h, h), n)], -1)
            stand = torch.rand(n, device=dev) < self.cfg.rel_stand
            xy[stand] = 0.0
            local = torch.zeros(n, 2, 3, device=dev)
            local[..., :2] = xy.unsqueeze(1)
            pos, heading = self.pelvis_frame()
            q = heading[env_ids].unsqueeze(1).expand(n, 2, 4).reshape(-1, 4)
            w = pos[env_ids].unsqueeze(1) + quat_apply(q, local.reshape(-1, 3)).view(n, 2, 3)
            w[..., 2] = 0.0  # a real point ON THE FLOOR
            self.heading_yaw0[env_ids] = self.yaw()[env_ids]
            self.target_w[env_ids] = w
            m = u(self.cfg.walk_magnitude, n)
            m[stand] = 0.0  # magnitude 0 = no order: the whole command is zeros, stay put
            self.magnitude[env_ids] = m.unsqueeze(1).expand(n, 2)
            self.follow[env_ids] = (torch.rand(n, device=dev) < self.cfg.rel_follow) & ~stand
            self.follow_local[env_ids] = xy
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

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        pos, heading = self.pelvis_frame()
        if self.cfg.walk_axis and self.follow.any():
            ids = self.follow.nonzero().flatten()
            local = torch.zeros(len(ids), 3, device=self.device)
            local[:, :2] = self.follow_local[ids]
            w = pos[ids] + quat_apply(heading[ids], local)
            w[:, 2] = 0.0
            self.target_w[ids] = w.unsqueeze(1).expand(-1, 2, 3)
        rel = self.target_w - pos.unsqueeze(1)
        q = heading.unsqueeze(1).expand(-1, 2, 4).reshape(-1, 4)
        local = quat_apply_inverse(q, rel.reshape(-1, 3)).view(self.num_envs, 2, 3)
        local = local * (self.magnitude > 0).unsqueeze(-1)  # no target -> zeros
        self._command[:] = torch.cat([local, self.magnitude.unsqueeze(-1)], -1).reshape(self.num_envs, 8)

    # External control (driver / web): set a target in the heading frame.

    def set_target(self, env_ids: torch.Tensor, hand: int, local_xyz: torch.Tensor, magnitude: float) -> None:
        pos, heading = self.pelvis_frame()
        self.target_w[env_ids, hand] = pos[env_ids] + quat_apply(heading[env_ids], local_xyz.expand(len(env_ids), 3))
        self.magnitude[env_ids, hand] = magnitude
        self.time_left[env_ids] = float("inf")  # hold until changed

    def _debug_vis_impl(self, visualizer: "DebugVisualizer") -> None:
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
        """Walking mode, drawn on the floor (José: "proyectar ese punto en el
        piso cercano al robot ... y saber qué es lo que pasa"):
          * the goal: the real point (on the floor) with a yellow ring
            around it whose radius is the magnitude (speed);
          * the cursor's square (+-walk_square m around the robot, heading frame);
          * a floor line from the robot to the goal;
          * the velocity the command asks for (green arrow) and the pelvis'
            actual velocity (white arrow), 1 m/s = 1 m, so "is it obeying?"
            is one glance.
        """
        z = 0.01
        pos, heading = self.pelvis_frame()
        v_cmd = self.walk_velocity()
        v_now = quat_apply_inverse(heading, self.robot.data.root_link_lin_vel_w)[:, :2]
        h = self.cfg.walk_square
        corners = torch.tensor([[h, h, 0.0], [-h, h, 0.0], [-h, -h, 0.0], [h, -h, 0.0]], device=self.device)
        for i in visualizer.get_env_indices(self.num_envs):
            base = pos[i].clone(); base[2] = z
            q = heading[i].unsqueeze(0)
            goal = self.target_w[i].mean(0).clone(); goal[2] = z
            m = float(self.magnitude[i].mean())
            # cursor square
            c = (base.unsqueeze(0) + quat_apply(q.expand(4, 4), corners)).cpu().numpy()
            for k in range(4):
                visualizer.add_cylinder(c[k], c[(k + 1) % 4], 0.004, (0.6, 0.6, 0.6, 0.5))
            # goal disc + line to it
            g = goal.cpu().numpy()
            # the point itself, and a ring whose radius is the magnitude (0..1 -> 0.05..0.35 m)
            visualizer.add_cylinder(g, g + [0.0, 0.0, 0.008], 0.03, (1.0, 0.85, 0.1, 1.0))
            rad = 0.05 + 0.30 * m
            ring = [g + [rad * math.cos(2 * math.pi * k / 24), rad * math.sin(2 * math.pi * k / 24), 0.0]
                    for k in range(25)]
            for k in range(24):
                visualizer.add_cylinder(ring[k], ring[k + 1], 0.006, (1.0, 0.85, 0.1, 0.85))
            visualizer.add_cylinder(base.cpu().numpy(), g, 0.006, (1.0, 0.85, 0.1, 0.5))
            # commanded (green) vs actual (white) velocity, heading frame -> world
            for v, col, dz in ((v_cmd[i], (0.1, 0.9, 0.3, 0.9), 0.03), (v_now[i], (1.0, 1.0, 1.0, 0.9), 0.05)):
                w = quat_apply(q, torch.cat([v, v.new_zeros(1)]).unsqueeze(0))[0]
                if float(w.norm()) > 0.02:
                    s0 = base.clone(); s0[2] = dz
                    visualizer.add_arrow(s0.cpu().numpy(), (s0 + w).cpu().numpy(), col, width=0.012)
