"""Expert tutor, end-of-order corrections (José, 2026-12-14): the policy plays its order to
the end ALONE; then the expert says where it should have ended (the final posture) and one more
short period is played, from where it is towards that posture; the student learns that move.
Then the next order. Never online: an expert system cannot drive the robot in real time,
that is what the network is for.

    SIMULATOR=mjlab python legged_gym/scripts/point_correct.py \
        --start policies/g1edu_antagonist_point_volume_v6/train_checkpoint.pt --out policies/tutor_v6_{n} --exam

The final posture (ArmCorrector.final_pose), from the balls alone:
  legs   the symmetric squat (soles flat, feet where they are) whose pelvis height is the
         command's asked_height: the hip-height / ball-height relation;
  waist  upright: the torso moves parallel to itself, up or down;
  arms   inverse kinematics (PointTeacher's arm table) of each ball from where the torso
         WILL be (its height moved to the goal, upright, facing as now).
Within reach only: if the order ends far from the balls (walking is the legs' business) the
order is not corrected.

The correction period (--period s): the label is "from the joints now, a step towards the
final posture" (state-dependent, so it is DAgger: the student learns it from where it really
ended). A share --beta of the robots also acts it out, held by a harness on the pelvis (height,
upright, a fixed --reach from the balls) since a rigid posture would make it fall; the rest
only get the labels. Outside the correction periods the student's own targets are the labels,
weighted --keep (an anchor: what it already does is not forgotten).

The number to watch: hand-to-ball at the END of each order, before the correction.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from . import mdp
from .antagonist_action import decode, encode_home
from .graft_policy import build
from .point_teacher import ARM_KEYS, PointTeacher, arm_table


class ArmCorrector(PointTeacher):
    """The expert: the final posture for the balls, and the harness that holds a robot in it.
    Shared by training (this file) and the web's tutor view (mjlab_adapter.set_tutor_view)."""

    def __init__(self, env, table_path: str | None = None):  # noqa: D107 (no super().__init__: no leg teachers)
        dev = env.device
        self.env, self.cmd = env, env.command_manager.get_term(mdp.COMMAND)
        self.term = env.action_manager.get_term(mdp.ACTION_TERM)
        self.rob = env.scene["robot"]
        self.table = {k: v.to(dev) for k, v in (arm_table(path=table_path) if table_path else arm_table()).items()}
        names = list(self.term.joint_names)
        self.arms = torch.tensor([[names.index(f"{s}_{k}_joint") for k in ARM_KEYS] for s in ("left", "right")], device=dev)
        self.mirror = torch.tensor([[1.0] * 7, [-1.0 if ("roll" in k or "yaw" in k) else 1.0 for k in ARM_KEYS]], device=dev)
        self.torso = self.rob.find_bodies(("torso_link",))[0][0]
        self.pelvis = self.rob.find_bodies(("pelvis",))[0][0]
        j = lambda *k: torch.tensor([names.index(x) for x in k], device=dev)  # noqa: E731
        self.hip, self.knee, self.ankle = (j(f"left_{k}_joint", f"right_{k}_joint") for k in ("hip_pitch", "knee", "ankle_pitch"))
        self.waist3 = j("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
        self.posture = torch.cat([self.arms.reshape(-1), self.hip, self.knee, self.ankle, self.waist3])
        """The joints the expert decides; the rest (hip roll/yaw, ankle roll) stay the student's."""
        self.sq_a, self.sq_h = self._squat_table(dev)
        self.ankles = self.rob.find_bodies(("left_ankle_roll_link", "right_ankle_roll_link"), preserve_order=True)[0]
        self.tips = self.cmd._tip_ids.reshape(-1)          # [10]: left thumb..pinky, right thumb..pinky
        from .target_command import PALM_BODIES
        self.palms = self.rob.find_bodies(PALM_BODIES, preserve_order=True)[0]
        legs_waist = torch.cat([self.hip, self.knee, self.ankle, self.waist3])
        self.upper = torch.tensor([i for i, nm in enumerate(names) if not any(k in nm for k in ("hip", "knee", "ankle", "waist"))],
                                  device=dev)
        """Arms, wrists and fingers: what the magnets move."""
        self.rolls = j(*(f"{s}_{k}_joint" for s in ("left", "right") for k in ("hip_roll", "hip_yaw", "ankle_roll")))
        self.stiff = torch.cat([legs_waist, self.rolls])
        """During a correction these go (rate-limited) to the squat, upright waist and, for hip roll/yaw and
        ankle roll, to the student's own targets at the order's end; arms, wrists and fingers follow where
        the magnets and physics take them. (Hip and ankle roll left limp, target = where they are, let the
        body fall to a side with hands and feet held: José saw it, 2026-12-14.)"""

    FINGER_ANGLES = (3.14159, 0.9, 0.3, -0.3, -0.9)
    """Where each fingertip sits on the ring (rad, thumb first): the four fingers over the top, the
    thumb opposite, under it."""

    def ring_points(self) -> torch.Tensor:
        """The magnets' places [N, 2, 5, 3]: a ring of the ball's radius round its centre, in the plane
        facing the torso (José, 2026-12-14: "un imán en las yemas", "el aro que incluye la esfera")."""
        c = self.cmd.aim_w()                                                  # [N, 2, 3]
        r = self.cmd.object_size().clamp(min=0.03).unsqueeze(-1)              # [N, 2, 1]
        torso = self.rob.data.body_link_pos_w[:, self.torso].unsqueeze(1)
        n = c - torso
        n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        up = torch.zeros_like(n)
        up[..., 2] = 1.0
        u = up - (up * n).sum(-1, keepdim=True) * n
        u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        v = torch.cross(n, u, dim=-1)
        th = torch.tensor(self.FINGER_ANGLES, device=c.device)
        ring = th.cos().view(1, 1, 5, 1) * u.unsqueeze(2) + th.sin().view(1, 1, 5, 1) * v.unsqueeze(2)
        return c.unsqueeze(2) + r.unsqueeze(2) * ring

    def magnets(self, k: torch.Tensor):
        """Forces [N, 12, 3] on the 10 fingertips (to their ring places) and the 2 palms (just behind
        the ball), x k [N]; body ids to write them to."""
        d = self.rob.data
        tips = d.body_link_pos_w[:, self.tips]                                # [N, 10, 3]
        goal = self.ring_points().reshape(-1, 10, 3)
        ft = 300.0 * (goal - tips)
        ft = ft * (8.0 / ft.norm(dim=-1, keepdim=True).clamp(min=8.0)) - 1.0 * d.body_link_lin_vel_w[:, self.tips]
        c = self.cmd.aim_w()
        torso = d.body_link_pos_w[:, self.torso].unsqueeze(1)
        n = c - torso
        n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        palm_goal = c - n * (self.cmd.object_size().clamp(min=0.03).unsqueeze(-1) + 0.04)
        fp = 400.0 * (palm_goal - d.body_link_pos_w[:, self.palms])
        fp = fp * (60.0 / fp.norm(dim=-1, keepdim=True).clamp(min=60.0)) - 8.0 * d.body_link_lin_vel_w[:, self.palms]
        on = (self.cmd.magnitude > 0).float()                                 # a hand with no ball: no magnet
        ft = ft * on.repeat_interleave(5, -1).unsqueeze(-1)
        fp = fp * on.unsqueeze(-1)
        f = torch.cat([ft, fp], 1) * k.view(-1, 1, 1)
        return f, torch.cat([self.tips, torch.as_tensor(self.palms, device=f.device)])

    @staticmethod
    def _squat_table(dev):
        """Symmetric squat (hip -a, knee 2a, ankle -a: torso upright, soles flat): a -> pelvis over ankle (m)."""
        import mujoco
        import numpy as np

        from .sensors import get_spec
        m = get_spec().compile()
        d = mujoco.MjData(m)
        pel, ank = m.body("pelvis").id, m.body("left_ankle_roll_link").id
        A, H = np.linspace(0.0, 0.85, 60), []
        for a in A:
            d.qpos[:] = m.qpos0
            for s, k, v in [(s, k, v) for s in ("left", "right") for k, v in (("hip_pitch", -a), ("knee", 2 * a), ("ankle_pitch", -a))]:
                d.qpos[m.jnt_qposadr[m.joint(f"{s}_{k}_joint").id]] = v
            mujoco.mj_kinematics(m, d)
            H.append(d.xpos[pel][2] - d.xpos[ank][2])
        return torch.tensor(A, dtype=torch.float32, device=dev), torch.tensor(H, dtype=torch.float32, device=dev)

    def reach(self) -> torch.Tensor:
        """How much the balls are the hands' business now [N]: 0 far (walk), 1 within reach."""
        on = self.cmd.magnitude > 0
        return (self.cmd.hand_share() * on).amax(-1)

    def squat(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Squat angle a [N] whose pelvis reaches asked_height from where the ankles are, and that height (world z)."""
        ank = self.rob.data.body_link_pos_w[:, self.ankles, 2].mean(-1)
        rel = (self.cmd.asked_height() - ank).clamp(float(self.sq_h[-1]), float(self.sq_h[0]))
        i = torch.searchsorted(-self.sq_h, -rel).clamp(1, len(self.sq_h) - 1)
        h0, h1, a0, a1 = self.sq_h[i - 1], self.sq_h[i], self.sq_a[i - 1], self.sq_a[i]
        return a0 + (a1 - a0) * (rel - h0) / (h1 - h0), ank + rel

    def _arms_from(self, torso_pos: torch.Tensor, yaw_quat: torch.Tensor, now: torch.Tensor) -> torch.Tensor:
        """Arm table poses [N, 2, 7] for the balls, seen from a torso at torso_pos, upright, facing yaw_quat."""
        from mjlab.utils.lab_api.math import quat_apply_inverse
        n = self.env.num_envs
        quat = yaw_quat.unsqueeze(1).expand(n, 2, 4)
        t = quat_apply_inverse(quat.reshape(-1, 4), (self.cmd.aim_w() - torso_pos.unsqueeze(1)).reshape(-1, 3)).view(n, 2, 3)
        t = t * t.new_tensor([[1.0, 1.0, 1.0], [1.0, -1.0, 1.0]])  # the right arm as a mirrored left one
        q_now = now * self.mirror
        tb, best = self.table, []
        u = t - t.new_tensor([0.0, 0.12, 0.24])
        u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        for tt, uu, qq in zip(t.reshape(-1, 3).split(64), u.reshape(-1, 3).split(64), q_now.reshape(-1, 7).split(64)):
            cost = torch.cdist(tt, tb["p"]) + 0.06 * (1.0 - uu @ tb["d"].T) + 0.02 * torch.cdist(qq / tb["half"], tb["q"] / tb["half"])
            v, i = cost.topk(8, largest=False)
            w = torch.softmax(-(v - v[:, :1]) / 0.01, -1)
            best.append((tb["q"][i] * w.unsqueeze(-1)).sum(1))
        return torch.cat(best).view(n, 2, 7) * self.mirror

    def yaw_quat(self) -> torch.Tensor:
        q = self.rob.data.root_link_quat_w
        yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
        z = torch.zeros_like(yaw)
        return torch.stack([torch.cos(yaw / 2), z, z, torch.sin(yaw / 2)], -1)

    def final_pose(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Where the robot should have ended for these balls: joint targets [N, 41] (the student's y
        for the joints the expert does not decide) and the pelvis height (world z) [N]."""
        a, h = self.squat()
        out = y.clone()
        a1 = a.unsqueeze(-1)
        for ids, v in ((self.hip, -a1), (self.knee, 2 * a1), (self.ankle, -a1), (self.waist3, torch.zeros_like(a1))):
            out[:, ids] = v.expand(-1, len(ids))
        d = self.rob.data
        torso = d.body_link_pos_w[:, self.torso].clone()
        torso[:, 2] += h - d.body_link_pos_w[:, self.pelvis, 2]  # the torso moves parallel to itself
        out[:, self.arms.reshape(-1)] = self._arms_from(torso, self.yaw_quat(), y[:, self.arms]).reshape(-1, 14)
        return out, h

    def harness(self, goal_z: torch.Tensor, reach: float, k: torch.Tensor):
        """External wrench on the pelvis [N, 1, 3] x2: to goal_z, upright, `reach` m from the balls' middle; x k [N]."""
        from mjlab.utils.lab_api.math import quat_apply
        n, d, p = self.env.num_envs, self.rob.data, self.pelvis
        f = torch.zeros(n, 1, 3, device=self.env.device)
        t = torch.zeros(n, 1, 3, device=self.env.device)
        z, vz = d.body_link_pos_w[:, p, 2], d.body_link_lin_vel_w[:, p, 2]
        f[:, 0, 2] = (2000.0 * (goal_z - z) - 150.0 * vz).clamp(-150.0, 400.0)
        on = (self.cmd.magnitude > 0).float().unsqueeze(-1)
        mid = (self.cmd.target_w * on).sum(1) / on.sum(1).clamp(min=1.0)
        to = (mid - d.body_link_pos_w[:, p])[:, :2]
        dist = to.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        f[:, 0, :2] = (600.0 * (dist - reach) * to / dist - 80.0 * d.body_link_lin_vel_w[:, p, :2]).clamp(-150.0, 150.0)
        zw = torch.tensor([0.0, 0.0, 1.0], device=self.env.device).expand(n, 3)
        up = quat_apply(d.body_link_quat_w[:, p], zw)
        t[:, 0] = 120.0 * torch.cross(up, zw, dim=-1) - 15.0 * d.body_link_ang_vel_w[:, p]
        kk = k.view(-1, 1, 1)
        return f * kk, t * kk

    def harness_goal(self, goal_z: torch.Tensor, reach: float) -> torch.Tensor:
        """Where the harness takes the pelvis [N, 3] (for drawing)."""
        d, p = self.rob.data, self.pelvis
        pos = d.body_link_pos_w[:, p].clone()
        on = (self.cmd.magnitude > 0).float().unsqueeze(-1)
        mid = (self.cmd.target_w * on).sum(1) / on.sum(1).clamp(min=1.0)
        to = (mid - pos)[:, :2]
        dist = to.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        pos[:, :2] += to / dist * (dist - reach)
        pos[:, 2] = goal_z
        return pos


def _nanmean(v):
    v = [x for x in v if x == x]
    return sum(v) / len(v) if v else float("nan")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", required=True, help="student's first weights (train_checkpoint.pt)")
    p.add_argument("--out", required=True, help="the result's folder; {n} = the first free number")
    p.add_argument("--num_envs", type=int, default=256)
    p.add_argument("--minutes", type=float, default=30)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--period", type=float, default=1.5, help="seconds played towards the final posture after each order")
    p.add_argument("--step_rad", type=float, default=0.06, help="a label is at most this far from the joints now (rad): ~3 rad/s, a smooth move")
    p.add_argument("--beta", type=float, default=0.5, help="share of the robots that act the correction out (held by the harness)")
    p.add_argument("--reach_only", action="store_true", help="balls only within arm's reach (no walking)")
    p.add_argument("--min_order", type=float, default=2.0, help="an order may end early (quiet) only after this many s")
    p.add_argument("--quiet_s", type=float, default=0.5, help="quiet this long = it does not improve any more (s)")
    p.add_argument("--quiet_rad", type=float, default=0.4, help="settled: mean joint speed below this (rad/s) for 0.3 s")
    p.add_argument("--max_settle", type=float, default=2.0, help="the longest wait for the body to settle (s)")
    p.add_argument("--max_pull", type=float, default=3.0, help="the longest pull (s); it ends sooner once the tips are quiet")
    p.add_argument("--keep", type=float, default=1.0, help="weight of the student's own targets as labels outside corrections")
    p.add_argument("--harness", type=float, default=1.0, help="harness strength during the acted corrections (0 = none)")
    p.add_argument("--reach", type=float, default=0.35, help="harness: pelvis to the balls' middle, horizontally (m)")
    p.add_argument("--min_reach", type=float, default=0.3, help="an order is corrected only if its end is this much within reach")
    p.add_argument("--magnet", type=float, default=1.0, help="fingertip and palm magnets' strength (1 = 8 N a tip, 60 N a palm)")
    p.add_argument("--learn", choices=("arms", "all"), default="arms",
                   help="what a pull teaches: arms, wrists and fingers (legs keep the student's own balance), or every joint")
    p.add_argument("--look", type=int, default=10, help="a pulled step's label = the joints this many steps later")
    p.add_argument("--z_min", type=float, default=0.6)
    p.add_argument("--z_max", type=float, default=1.3)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--exam", action="store_true", help="at the end, the point_volume exam (walk_point_eval) of start and "
                                                       "result; the result's meta.json gets its gate")
    a = p.parse_args()
    if "{n}" in a.out:
        n = 1
        while os.path.exists(a.out.format(n=n)):
            n += 1
        a.out = a.out.format(n=n)
    print("out", a.out, flush=True)

    import mjlab_tasks.antagonist.g1_edu_antagonist_env_cfg as cfgmod
    orig = cfgmod.rugiar_g1_edu_antagonist_env_cfg

    def staged(stage=None, **kw):
        cfg = orig(stage=stage, **kw)
        cmd = next(iter(cfg.commands.values()))
        cmd.walk_z = (a.z_min, a.z_max)
        cfg.episode_length_s = 60.0   # an episode = one order and its correction (finish() ends it), never cut short
        if a.z_min > 0.0:
            cmd.rel_low_z = 0.0
        if a.reach_only:   # the tutor's scene: balls ahead within arm's reach, no walking (José, 2026-12-14)
            cmd.rel_stand, cmd.rel_near, cmd.rel_approach = 0.0, 1.0, 0.0
            cmd.near_level = (0.5, 1.0)
        return cfg

    cfgmod.rugiar_g1_edu_antagonist_env_cfg = staged
    env, wrapped, runner = build(a.num_envs, "cpu", a.threads, stage="point_volume")
    ck = torch.load(a.start, map_location="cpu", weights_only=False)
    runner.alg.actor.load_state_dict(ck["actor_state_dict"])
    mlp, term = runner.alg.actor.mlp, env.action_manager.get_term(mdp.ACTION_TERM)
    ex = ArmCorrector(env)
    cmd, rob, N, dt = ex.cmd, ex.rob, a.num_envs, env.step_dt
    acts = torch.arange(N) < a.beta * N                  # these get corrections (magnets + harness)
    phase = torch.zeros(N, dtype=torch.long)             # 0 its order, 1 settling, 2 pulled by the magnets
    timer, still = torch.zeros(N), torch.zeros(N)        # seconds in the phase, seconds quiet
    goal_y, goal_z = torch.zeros(N, term.joint_ids.numel()), torch.zeros(N)
    held = {}                                            # env -> its states since its order ended, waiting for the label
    from mjlab.utils.lab_api.math import quat_apply
    zw = torch.tensor([0.0, 0.0, 1.0]).expand(N, 3)
    u = env.unwrapped if hasattr(env, "unwrapped") else env

    def finish(ids):
        """This episode is over (one order and its correction): a fresh start next step, as in the web."""
        if len(ids):
            u.episode_length_buf[ids] = u.max_episode_length
            phase[ids], timer[ids], still[ids] = 0, 0.0, 0.0

    opt = torch.optim.Adam(mlp.parameters(), lr=a.lr)
    env.reset()
    obs = wrapped.get_observations()
    t0, it, keep = time.time(), 0, []
    ends, ends_far, corrected, falls_a, falls_o = [], 0, 0, 0, 0
    tip_err, waits, pulls, orders_s = [], [], [], []
    prev_hb = torch.zeros(N)
    while (done := (time.time() - t0) / 60 / a.minutes) < 1.0:
        X, Y, W = [], [], []
        for _ in range(a.steps):
            with torch.no_grad():
                raw = mlp(obs["actor"])
                y = decode(raw, term.mid, term.half_range)
                d = rob.data
                # 1. An order ends: measure it; the ones within reach wait to settle, the rest start afresh.
                # The body is quiet: it does not improve any more (mean joint speed and pelvis speed low).
                qv = d.joint_vel[:, term.joint_ids].abs().mean(-1)
                pv = d.root_link_lin_vel_w[:, :2].norm(dim=-1)
                on_b = cmd.magnitude > 0
                hb = ((cmd.aim_w() - cmd.reach_pos_w()).norm(dim=-1) * on_b).sum(-1) / on_b.sum(-1).clamp(min=1)
                gain = (prev_hb - hb) / dt                    # hands closing in on the balls (m/s)
                prev_hb = hb
                quiet1 = (qv < a.quiet_rad) & (pv < 0.15) & (gain.abs() < 0.05)
                s0 = phase == 0
                still[s0] = torch.where(quiet1[s0], still[s0] + dt, torch.zeros_like(still[s0]))
                # An order ends as soon as the robot is quiet (after --min_order s), or at its time limit.
                ending = s0 & (((timer >= a.min_order) & (still >= a.quiet_s)) | (cmd.time_left <= dt * 1.01))
                if bool(ending.any()):
                    ids = ending.nonzero().flatten()
                    hand = (cmd.aim_w() - cmd.reach_pos_w()).norm(dim=-1)
                    on = cmd.magnitude > 0
                    d_end = (hand * on).sum(-1) / on.sum(-1).clamp(min=1)
                    ends.extend(d_end[ids].tolist())
                    near = ids[(ex.reach()[ids] >= a.min_reach) & acts[ids]]
                    ends_far += int(((ex.reach()[ids] < a.min_reach)).sum())
                    finish(ids[~torch.isin(ids, near)])
                    orders_s.extend(timer[ids].tolist())
                    phase[near], timer[near] = 1, 0.0      # quiet already: the pull starts next step
                    cmd.time_left[near] = 1e6                      # the same balls until it is corrected
                    for e in near.tolist():
                        held[e] = []
                # 2. Settling: the policy goes on alone until the body is quiet; that is where it ended.
                s1 = phase == 1
                still[s1] = torch.where(quiet1[s1], still[s1] + dt, torch.zeros_like(still[s1]))
                go2 = s1 & ((still >= a.quiet_s) | (timer >= a.max_settle))
                if bool(go2.any()):
                    g, h = ex.final_pose(y)
                    goal_y[go2], goal_z[go2] = g[go2], h[go2]
                    waits.extend(timer[go2].tolist())
                    phase[go2], timer[go2], still[go2] = 2, 0.0, 0.0
                    corrected += int(go2.sum())
                # 3. Pulled: magnets on the fingertips and palms, legs to the squat, harness; until the tips are quiet.
                s2 = phase == 2
                q = d.joint_pos[:, term.joint_ids]
                tgt = q.clone()
                tgt[:, ex.stiff] = (q + (goal_y - q).clamp(-a.step_rad, a.step_rad))[:, ex.stiff]
                raw_x = torch.where(s2.unsqueeze(-1), encode_home(tgt, term.mid, term.half_range), raw)
                kk = s2.float()
                fm, ids_m = ex.magnets(kk * a.magnet)
                rob.write_external_wrench_to_sim(fm, torch.zeros_like(fm), body_ids=ids_m)
                f, tq = ex.harness(goal_z, a.reach, kk * a.harness)
                rob.write_external_wrench_to_sim(f, tq, body_ids=[ex.pelvis])
                tv = d.body_link_lin_vel_w[:, ex.tips].norm(dim=-1).mean(-1)
                still[s2] = torch.where(tv[s2] < 0.05, still[s2] + dt, torch.zeros_like(still[s2]))
                upright = (quat_apply(d.root_link_quat_w, zw)[:, 2] > 0.85) & (d.root_link_pos_w[:, 2] > 0.3)
                # Its own states (order, settling) and the pulled ones wait for the final posture as their label.
                for e in (s1 | s2).nonzero().flatten().tolist():
                    if bool(upright[e]):
                        held[e].append((obs["actor"][e].clone(), y[e]))
                # Outside corrections: its own targets (an anchor, weight --keep).
                free = (phase == 0) & upright
                if bool(free.any()):
                    X.append(obs["actor"][free].clone()), Y.append(y[free]), W.append(torch.full((int(free.sum()),), a.keep))
                rel = s2 & (((still >= 0.3) & (timer >= 0.6)) | (timer >= a.max_pull))
                if bool(rel.any()):
                    te = (d.body_link_pos_w[:, ex.tips] - ex.ring_points().reshape(-1, 10, 3)).norm(dim=-1).mean(-1)
                    tip_err.extend(te[rel].tolist())
                    pulls.extend(timer[rel].tolist())
                    q_final = d.joint_pos[:, term.joint_ids]
                    for e in rel.nonzero().flatten().tolist():
                        for o, y0 in held.pop(e, []):
                            lab = y0.clone()
                            learn = ex.upper if a.learn == "arms" else slice(None)
                            lab[learn] = q_final[e, learn]
                            X.append(o.unsqueeze(0)), Y.append(lab.unsqueeze(0)), W.append(torch.ones(1))
                    finish(rel.nonzero().flatten())
            obs, _, dones, extras = wrapped.step(raw_x)
            fell = dones.bool() & ~extras.get("time_outs", torch.zeros_like(dones)).bool()
            falls_a += int((fell & (phase > 0)).sum())
            falls_o += int((fell & (phase == 0)).sum())
            timer = timer + dt
            for e in dones.nonzero().flatten().tolist():   # a fall or a reset: nothing it held teaches
                held.pop(e, None)
            phase[dones.bool()], timer[dones.bool()], still[dones.bool()] = 0, 0.0, 0.0
        if not X:
            continue
        X, Y, W = torch.cat(X), torch.cat(Y), torch.cat(W)
        ok = torch.isfinite(X).all(-1) & (X.abs() < 100).all(-1) & torch.isfinite(Y).all(-1) & (W > 0)
        keep = [*keep[-29:], (X[ok], Y[ok], W[ok])]
        for g in opt.param_groups:
            g["lr"] = a.lr * (1.0 if done < 0.6 else 1.0 - 0.9 * (done - 0.6) / 0.4)
        total = 0.0
        for bx, by, bw in [keep[-1], *(keep[int(i)] for i in torch.randint(len(keep), (3,)))]:
            for mb in torch.randperm(len(bx)).split(1536):
                r = mlp(bx[mb])
                err = ((decode(r, term.mid[:1], term.half_range[:1]) - by[mb]) / term.half_range[:1]).square().mean(-1)
                loss = (err * bw[mb]).sum() / bw[mb].sum()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mlp.parameters(), 1.0)
                opt.step()
            total = loss.item()
        if it % 10 == 0:
            last = ends[-200:]
            mean_end = sum(last) / len(last) if last else float("nan")
            print(f"it {it} {100 * done:.0f} % loss {total:.5f}  hand-ball at order end {mean_end:.3f} m "
                  f"({len(ends)} orders, {corrected} corrected, {ends_far} ended far)  falls: being corrected {falls_a}, "
                  f"tips to ring at the end of a pull {_nanmean(tip_err[-500:]):.3f} m, order {_nanmean(orders_s[-500:]):.1f} s, settle {_nanmean(waits[-500:]):.1f} s, "
                  f"pull {_nanmean(pulls[-500:]):.1f} s, "
                  f"own orders {falls_o} | iteration: {a.steps} steps = {a.steps * dt:.2f} s simulated x {N} robots, "
                  f"{(time.time() - t0) / (it + 1):.2f} s of wall time", flush=True)
            if not torch.isfinite(torch.tensor(total)):
                raise SystemExit("diverged")
        it += 1
    os.makedirs(a.out, exist_ok=True)
    runner.save(os.path.join(a.out, "train_checkpoint.pt"))
    from mjlab.rl import MjlabOnPolicyRunner
    MjlabOnPolicyRunner.export_policy_to_onnx(runner, a.out, "checkpoint.onnx")
    base = os.path.basename(os.path.dirname(a.start))
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump({"task": "Rugiar-G1Edu-Antagonist", "stage": "point_volume", "simulator": "mjlab",
                   "category": "g1edu-mjlab-antagonist", "base_policy": base,
                   "trained_via": f"point_correct.py: expert tutor, end-of-order corrections ({a.period} s towards the final "
                                  f"posture, {a.beta:.0%} acted with harness {a.harness}) on {base}, balls {a.z_min}-{a.z_max} m, "
                                  f"{it} iterations, {corrected} corrections"}, f, indent=1)
    print("wrote", a.out, "iterations", it, flush=True)
    if a.exam:
        import subprocess
        import sys
        out = os.path.join(a.out, "exam.json")
        zs = sorted({max(0.1, a.z_min), round((max(0.1, a.z_min) + a.z_max) / 2, 2), a.z_max})
        subprocess.run([sys.executable, "legged_gym/scripts/walk_point_eval.py", "--checkpoint", a.start,
                        os.path.join(a.out, "train_checkpoint.pt"), "--stage", "point_volume", "--k", "32", "--seconds", "10",
                        "--threads", str(a.threads), "--zs", *map(str, zs), "--out", out],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        ev = json.load(open(out))
        for name, e in zip(("start", "result"), ev):
            print(f"exam {name:7} score {e['score']:.3f}  hand {e['hand_m']:.3f} m  falls {e['fall_rate']:.3f}  "
                  + "  ".join(f"z{z}:{v['score']:.2f}/{v['hand_m']:.2f}" for z, v in e["by_z"].items()), flush=True)
        meta_p = os.path.join(a.out, "meta.json")
        meta = json.load(open(meta_p))
        meta["gate"] = {k: ev[1][k] for k in ("score", "hand_m", "fall_rate", "by_z") if k in ev[1]}
        meta["gate"]["start_score"] = ev[0]["score"]
        json.dump(meta, open(meta_p, "w"), indent=1)


if __name__ == "__main__":
    main()
