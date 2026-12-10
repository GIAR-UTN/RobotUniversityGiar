"""The teacher of walk_point (walk and point), made of what already exists:

  still  a walk_far policy (walk_far_v17) stands with no order;
  order  g1edu_hands_v6.8, which takes a velocity AND a height command, goes there tall
         and crouches for a low point in the green zone; the arms go to their points by
         inverse kinematics.

RL alone did not find it: 200 iterations brought the hands from 73 to 66 cm and lost
the walk (1.0 -> 0.4 m/s), 2026-12-08. Used by point_distill.py; never at run time.

The arms' inverse kinematics is a table: random collision-free arm poses with their
palm in the torso frame; the one that best fits each point wins, staying close to
the pose the arm already has.

No hidden state: every decision comes from what the student can also sense (points,
pelvis height, the targets it just gave its joints) and slow motions are steps from
the CURRENT targets. The first version had timers and filters of its own and its
student fell half of the times near the points: the labels were not a function
of what it saw.
"""
from __future__ import annotations

import os

import torch

from . import mdp
from .antagonist_action import decode, encode_home
from .graft_policy import Layout, Teacher, _elu_mlp

ARM_KEYS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")


def arm_table(n: int = 60000, seed: int = 0, path: str | None = "logs/walk_point/arm_table.pt") -> dict:
    """Left arm: joint angles [n, 7], palm position and finger direction in the torso frame [n, 3]."""
    if path and os.path.exists(path):
        return torch.load(path)
    import mujoco
    import numpy as np

    from .sensors import get_spec
    from .target_command import PALM_BODIES, PALM_OFFSET
    m = get_spec().compile()
    d = mujoco.MjData(m)
    jid = [m.joint(f"left_{k}_joint").id for k in ARM_KEYS]
    adr, (lo, hi) = m.jnt_qposadr[jid], m.jnt_range[jid].T
    mid, half = (lo + hi) / 2, (hi - lo) / 2 * 0.85
    rng = np.random.default_rng(seed)
    palm, torso = m.body(PALM_BODIES[0]).id, m.body("torso_link").id
    arm = {b for b in range(m.nbody) if m.body(b).name.startswith("left_") and any(
        k in m.body(b).name for k in ("shoulder", "elbow", "wrist", "base", "thumb", "index", "middle", "ring", "pinky"))}

    def touching():
        out = set()
        for c in d.contact[:d.ncon]:
            a, b = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if c.dist < -0.002 and ((a in arm) != (b in arm)):
                out.add((min(a, b), max(a, b)))
        return out

    def pose(q):
        d.qpos[:] = m.qpos0
        d.qpos[2] = 5.0
        d.qpos[adr] = q
        mujoco.mj_kinematics(m, d), mujoco.mj_comPos(m, d), mujoco.mj_collision(m, d)

    pose(np.zeros(7))
    ignore = touching()
    Q, P, D = [], [], []
    while len(Q) < n:
        q = mid + half * rng.uniform(-1, 1, 7)
        q[4:] = np.clip(rng.normal(0, 0.45, 3), lo[4:] * 0.85, hi[4:] * 0.85)  # wrists near the middle
        pose(q)
        if touching() - ignore:
            continue
        R, o = d.xmat[torso].reshape(3, 3), d.xpos[torso]
        Rp = d.xmat[palm].reshape(3, 3)
        Q.append(q), P.append(R.T @ (d.xpos[palm] + Rp @ np.array(PALM_OFFSET) - o)), D.append(R.T @ Rp[:, 2])
    t = {k: torch.tensor(np.array(v), dtype=torch.float32) for k, v in (("q", Q), ("p", P), ("d", D))}
    t["half"] = torch.tensor(half, dtype=torch.float32)
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(t, path)
    return t


class _V68(Teacher):
    """v6.8 with the stage's orders as velocity and height, blind to what its arms do."""
    height, vmax = None, 0.8

    def command(self) -> torch.Tensor:
        cmd = self.env.command_manager.get_term(mdp.COMMAND)
        out = torch.zeros(self.env.num_envs, 6, device=self.device)
        out[:, :2] = cmd.walk_velocity().clamp(-self.vmax, self.vmax)
        out[:, 2] = cmd.yaw_rate() * (cmd.heading_error().abs() > 0.1) * (cmd.magnitude > 0).any(-1)
        out[:, 3] = 0.72 if self.height is None else self.height
        return out


def _smooth(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


class PointTeacher:
    LEAN = 0.30
    """Waist pitch (rad) while reaching for the floor."""
    FACING = 0.4
    """cos of the heading error from which the arms start to go for the points."""
    DOWN = 0.08
    """Crouching: the height asked is this much below the pelvis (m), until the command's asked_height."""
    VMAX = 1.25
    """Top speed asked of v6.8 (m/s); 1.5 works too but falls more when it has to stop and crouch."""
    ARMS_WAIT = 0.12
    """With a low point the arms go for it as the pelvis comes down, from 0.68 m over this much (m):
    stretched while still standing they made v6.8 walk on."""
    BEND_ARRIVE, BEND_TURN = (0.2, 0.15), (0.4, 0.25)
    """The waist leans once nearly there (m) and nearly facing the point (rad), each over its second number."""
    ARM_RATE, WAIST_RATE = 2.5, 2.0
    """Fastest the arms and the waist's lean change (rad/s)."""

    def __init__(self, env, far_ckpt: str, near_ckpt: str, table: dict | None = None):
        dev, n = env.device, env.num_envs
        self.env, self.cmd = env, env.command_manager.get_term(mdp.COMMAND)
        self.term = env.action_manager.get_term(mdp.ACTION_TERM)
        load = lambda p: torch.load(p, map_location="cpu", weights_only=False)["actor_state_dict"]  # noqa: E731
        self.far = {k: v.float().to(dev) for k, v in load(far_ckpt).items() if k.startswith("mlp.")}
        self.v68 = _V68(load(near_ckpt), Layout(env), env, dev)
        self.v68.vmax = self.VMAX
        self.scale_pj = self.v68.scale_pj
        self.table = {k: v.to(dev) for k, v in (table or arm_table()).items()}
        names = list(self.term.joint_names)
        self.arms = torch.tensor([[names.index(f"{s}_{k}_joint") for k in ARM_KEYS] for s in ("left", "right")], device=dev)
        self.mirror = torch.tensor([[1.0] * 7, [-1.0 if ("roll" in k or "yaw" in k) else 1.0 for k in ARM_KEYS]], device=dev)
        self.waist = names.index("waist_pitch_joint")
        self.torso = env.scene["robot"].find_bodies(("torso_link",))[0][0]
        self.goal, self.t = torch.zeros(n, 2, 7, device=dev), 0
        self.reset(torch.arange(n, device=dev))

    def reset(self, ids: torch.Tensor) -> None:
        self._decide()
        self.v68.push(self.term.targets, ids)
        self._arms_wanted = self.term.targets[:, self.arms.reshape(-1)]
        self._lean_now = torch.zeros(self.env.num_envs, device=self.env.device)

    def _decide(self) -> None:
        """What each part should be doing, from the state alone."""
        cmd, z = self.cmd, self.env.scene["robot"].data.root_link_pos_w[:, 2]
        on = cmd.magnitude > 0
        order = on.any(-1)
        err = cmd.heading_error()
        # Whose legs: v6.8 with any order (it runs taller and faster than walk_far, and with one stick too) and
        # to stand up from a crouch; walk_far to be still, which it does better.
        self.near = torch.where(order, torch.ones_like(z), _smooth((0.56 - z) / 0.06))
        when = lambda arrive, turn: (order * _smooth((arrive[0] - cmd.walk_left()) / arrive[1])  # noqa: E731
                                     * _smooth((turn[0] - err.abs()) / turn[1]))
        pz = (cmd.target_w[..., 2] * on).sum(-1) / on.sum(-1).clamp(min=1)
        floor = ((0.75 - pz) / 0.55).clamp(0.0, 1.0)
        self.bend = when(self.BEND_ARRIVE, self.BEND_TURN) * floor
        want = cmd.asked_height()
        self.v68.height = torch.where(want < z, torch.maximum(want, z - self.DOWN), want)
        self.reach = cmd.hand_share() * _smooth((err.cos() - self.FACING) / 0.5).unsqueeze(-1)
        self.reach = self.reach * torch.maximum(1.0 - floor, _smooth((0.68 - z) / self.ARMS_WAIT)).unsqueeze(-1)

    def _solve(self) -> None:
        """Best table pose for each hand's point, from where the torso is now."""
        from mjlab.utils.lab_api.math import quat_apply_inverse
        rob, n = self.env.scene["robot"], self.env.num_envs
        pos = rob.data.body_link_pos_w[:, self.torso].unsqueeze(1)
        quat = rob.data.body_link_quat_w[:, self.torso].unsqueeze(1).expand(n, 2, 4)
        t = quat_apply_inverse(quat.reshape(-1, 4), (self.cmd.aim_w() - pos).reshape(-1, 3)).view(n, 2, 3)
        t = t * t.new_tensor([[1.0, 1.0, 1.0], [1.0, -1.0, 1.0]])  # the right arm as a mirrored left one
        now = self.term.targets[:, self.arms] * self.mirror
        tb, best = self.table, []
        u = t - t.new_tensor([0.0, 0.12, 0.24])  # from the shoulder
        u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        for tt, uu, qq in zip(t.reshape(-1, 3).split(64), u.reshape(-1, 3).split(64), now.reshape(-1, 7).split(64)):
            cost = torch.cdist(tt, tb["p"]) + 0.06 * (1.0 - uu @ tb["d"].T) + 0.02 * torch.cdist(qq / tb["half"], tb["q"] / tb["half"])
            # The mean of the best few: one table pose jumps to the next as the torso sways.
            v, i = cost.topk(8, largest=False)
            w = torch.softmax(-(v - v[:, :1]) / 0.01, -1)
            best.append((tb["q"][i] * w.unsqueeze(-1)).sum(1))
        self.goal = torch.cat(best).view(n, 2, 7) * self.mirror

    def targets(self, obs: torch.Tensor) -> torch.Tensor:
        """Joint targets [N, 41] for the state the env is in now."""
        if self.t % 3 == 0:
            self._solve()
        self.t += 1
        now, dt = self.term.targets, self.env.step_dt
        a, b = decode(_elu_mlp(self.far, obs), self.term.mid, self.term.half_range), self.v68.targets_pj()
        w = self.near.unsqueeze(-1)
        y = (1.0 - w) * a + w * b
        idx = self.arms.reshape(-1)
        self._arms_wanted = b[:, idx]
        r = self.reach.repeat_interleave(7, dim=-1)
        arms = (1.0 - r) * y[:, idx] + r * self.goal.reshape(-1, 14)
        # Reaching and coming back are slow; the swing of the walk is left alone.
        step = self.ARM_RATE * dt
        y[:, idx] = now[:, idx] + (0.15 * (arms - now[:, idx])).clamp(-step, step) * r + (arms - now[:, idx]).clamp(-2 * step, 2 * step) * (1 - r)
        step = self.WAIST_RATE * dt
        lean = self._lean_now + (self.LEAN * self.bend - self._lean_now).clamp(-step, step)
        self._lean_next = lean
        y[:, self.waist] += lean
        return y

    def raw(self, obs: torch.Tensor) -> torch.Tensor:
        return encode_home(self.targets(obs), self.term.mid, self.term.half_range)

    def after_step(self, done_ids: torch.Tensor) -> None:
        self._decide()
        # How far the waist leans already, as the joint shows it (v6.8 alone keeps it near its default).
        q = self.env.scene["robot"].data.joint_pos[:, self.term.joint_ids[self.waist]]
        self._lean_now = (q - self.v68.default[:, self.waist]).clamp(0.0, self.LEAN)
        idx, b = self.arms.reshape(-1), self.v68.buf
        r = self.reach.repeat_interleave(7, dim=-1)
        # v6.8 never had its arms away from the guard, nor leant: show it its own idea of both.
        seen = self.term.targets.clone()
        seen[:, idx] = (1 - r) * seen[:, idx] + r * self._arms_wanted
        seen[:, self.waist] -= self._lean_now
        self.v68.push(seen, done_ids)
        want = self._arms_wanted - self.v68.default[:, idx]
        b["joint_pos"][:, -1, idx] = (1 - r) * b["joint_pos"][:, -1, idx] + r * want
        b["joint_vel"][:, -1, idx] *= 1 - r
        b["joint_pos"][:, -1, self.waist] -= self._lean_now
