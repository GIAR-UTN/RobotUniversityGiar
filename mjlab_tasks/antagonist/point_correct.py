"""Deterministic corrections during training (José, 2026-12-14): the student drives, a
corrector bends its arms towards the points, and the corrected targets are the labels.

    SIMULATOR=mjlab python legged_gym/scripts/point_correct.py \
        --start policies/g1edu_antagonist_point_volume_v6/train_checkpoint.pt --out policies/correct_v6_a

Why: the hand pull (mjlab_train --hand_pull, 2026-12-13) made the touch rewards appear
while it pulled, but PPO credits the actions the policy chose, and the hand got there
whatever it chose; when the pull faded the rewards faded with it. A correction is a label:
"in this state, these joint targets".

The corrector is the student plus a fix, never a second policy:
  legs, waist   the student's own targets (labels keep what it already does);
  arms          student + GAIN x (IK pose for the point - student), only within reach
                (hand_share) and roughly facing the point; IK is PointTeacher's arm table.
In a share BETA of the robots (decaying) the corrected arms are also executed, so the student
sees the states where its hand is at the ball; elsewhere it drives alone and is only labelled
(DAgger). Only the corrected muscles are rewritten when executing.

--body (José, 2026-12-14: "fijar los pies, levantar el torso a la altura correcta, torso fijo, mover
las manos"): near the point the legs are also corrected, to the symmetric squat whose pelvis height is
the command's asked_height (the hip-height / point-height relation), and the waist to upright; the arm
IK then works from the right height. --harness holds the executed robots' pelvis at that height and
upright with an external spring that fades out over the run, since a rigid pose would make them fall.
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
from .point_teacher import ARM_KEYS, PointTeacher, _smooth, arm_table


class ArmCorrector(PointTeacher):
    """PointTeacher's arm inverse kinematics (``_solve``) without its legs."""

    def __init__(self, env, gain: float, body: bool = False, table_path: str | None = None):  # noqa: D107
        dev = env.device
        self.env, self.cmd = env, env.command_manager.get_term(mdp.COMMAND)
        self.term = env.action_manager.get_term(mdp.ACTION_TERM)
        self.table = {k: v.to(dev) for k, v in (arm_table(path=table_path) if table_path else arm_table()).items()}
        names = list(self.term.joint_names)
        self.arms = torch.tensor([[names.index(f"{s}_{k}_joint") for k in ARM_KEYS] for s in ("left", "right")], device=dev)
        self.mirror = torch.tensor([[1.0] * 7, [-1.0 if ("roll" in k or "yaw" in k) else 1.0 for k in ARM_KEYS]], device=dev)
        self.torso = env.scene["robot"].find_bodies(("torso_link",))[0][0]
        self.gain, self.t = gain, 0
        self.goal = torch.zeros(env.num_envs, 2, 7, device=dev)
        self.body = body
        if body:
            j = lambda *k: torch.tensor([names.index(x) for x in k], device=dev)  # noqa: E731
            self.hip, self.knee, self.ankle = (j(f"left_{k}_joint", f"right_{k}_joint") for k in ("hip_pitch", "knee", "ankle_pitch"))
            self.waist3 = j("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
            self.sq_a, self.sq_h = self._squat_table(dev)
            rob = env.scene["robot"]
            self.ankles = rob.find_bodies(("left_ankle_roll_link", "right_ankle_roll_link"), preserve_order=True)[0]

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

    def pelvis_goal(self) -> torch.Tensor:
        """The pelvis height asked for the point (world z) [N]."""
        return self.cmd.asked_height()

    def squat(self) -> torch.Tensor:
        """Squat angle a [N] whose pelvis reaches pelvis_goal from where the ankles are now."""
        ank = self.env.scene["robot"].data.body_link_pos_w[:, self.ankles, 2].mean(-1)
        rel = (self.pelvis_goal() - ank).clamp(float(self.sq_h[-1]), float(self.sq_h[0]))
        i = torch.searchsorted(-self.sq_h, -rel).clamp(1, len(self.sq_h) - 1)
        h0, h1, a0, a1 = self.sq_h[i - 1], self.sq_h[i], self.sq_a[i - 1], self.sq_a[i]
        return a0 + (a1 - a0) * (rel - h0) / (h1 - h0)

    def correct(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Student targets [N, 41] -> corrected targets, and how much each hand is corrected [N, 2]."""
        if self.t % 3 == 0:
            self._solve()
        self.t += 1
        cmd = self.cmd
        w = cmd.hand_share() * _smooth((cmd.heading_error().cos() - self.FACING) / 0.5).unsqueeze(-1)
        w = w * (cmd.magnitude > 0)
        idx = self.arms.reshape(-1)
        out = y.clone()
        r = (self.gain * w).repeat_interleave(7, dim=-1)
        out[:, idx] = y[:, idx] + r * (self.goal.reshape(-1, 14) - y[:, idx])
        if self.body:
            g = (self.gain * w.amax(-1)).unsqueeze(-1)
            a = self.squat().unsqueeze(-1)
            for ids, v in ((self.hip, -a), (self.knee, 2 * a), (self.ankle, -a), (self.waist3, torch.zeros_like(a))):
                out[:, ids] = y[:, ids] + g * (v - y[:, ids])
        self.w = w
        return out, w


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", required=True, help="student's first weights (train_checkpoint.pt)")
    p.add_argument("--out", required=True)
    p.add_argument("--num_envs", type=int, default=256)
    p.add_argument("--minutes", type=float, default=30)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gain", type=float, default=0.6, help="share of the way to the IK pose a correction asks")
    p.add_argument("--beta", type=float, default=0.5, help="share of the robots that execute the correction at first")
    p.add_argument("--beta_end", type=float, default=0.15)
    p.add_argument("--z_min", type=float, default=0.05)
    p.add_argument("--z_max", type=float, default=1.0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--body", action="store_true", help="also correct legs (squat to the asked pelvis height) and waist (upright)")
    p.add_argument("--harness", type=float, default=0.0,
                   help="executed robots: external spring holding the pelvis at the asked height and upright, "
                        "this x full strength (1 = 400 N cap, 120 N m/rad), fading to 0 at 80 %% of the run")
    p.add_argument("--reach", type=float, default=0.35, help="--harness: pelvis to the points' middle, horizontally (m)")
    p.add_argument("--exam", action="store_true", help="at the end, the point_volume exam (walk_point_eval) of start and result; "
                                                       "the result's meta.json gets its gate")
    a = p.parse_args()
    if "{n}" in a.out:  # one new policy per run: the first free number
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
        if a.z_min > 0.0:
            cmd.rel_low_z = 0.0
        return cfg

    cfgmod.rugiar_g1_edu_antagonist_env_cfg = staged
    env, wrapped, runner = build(a.num_envs, "cpu", a.threads, stage="point_volume")
    ck = torch.load(a.start, map_location="cpu", weights_only=False)
    runner.alg.actor.load_state_dict(ck["actor_state_dict"])
    mlp, term = runner.alg.actor.mlp, env.action_manager.get_term(mdp.ACTION_TERM)
    fix = ArmCorrector(env, a.gain, a.body)
    fixed = fix.arms.reshape(-1)
    if a.body:
        fixed = torch.cat([fixed, fix.hip, fix.knee, fix.ankle, fix.waist3])
    arm_raw = torch.stack([2 * fixed, 2 * fixed + 1], -1).reshape(-1)
    rob = env.scene["robot"]
    pelvis = rob.find_bodies(("pelvis",))[0]

    def harness(drive, k):
        """Spring on the pelvis: up to the asked height, upright; only the driven robots."""
        f = torch.zeros(a.num_envs, 1, 3)
        t = torch.zeros(a.num_envs, 1, 3)
        if k > 0.0:
            z = rob.data.body_link_pos_w[:, pelvis[0], 2]
            vz = rob.data.body_link_lin_vel_w[:, pelvis[0], 2]
            g = fix.w.amax(-1) if hasattr(fix, "w") else torch.zeros(a.num_envs)  # only near the point
            f[:, 0, 2] = (2000.0 * (fix.pelvis_goal() - z) - 150.0 * vz).clamp(-150.0, 400.0)
            # Torso parallel to itself towards the points: the pelvis a fixed REACH (m) from their middle, flat.
            on = (fix.cmd.magnitude > 0).float().unsqueeze(-1)
            mid = (fix.cmd.target_w * on).sum(1) / on.sum(1).clamp(min=1.0)
            pos = rob.data.body_link_pos_w[:, pelvis[0]]
            to = (mid - pos)[:, :2]
            dist = to.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            vxy = rob.data.body_link_lin_vel_w[:, pelvis[0], :2]
            f[:, 0, :2] = (600.0 * (dist - a.reach) * to / dist - 80.0 * vxy).clamp(-150.0, 150.0)
            f = f * (k * g).view(-1, 1, 1)
            from mjlab.utils.lab_api.math import quat_apply
            up = quat_apply(rob.data.body_link_quat_w[:, pelvis[0]], torch.tensor([0.0, 0.0, 1.0]).expand(a.num_envs, 3))
            tilt = torch.cross(up, torch.tensor([0.0, 0.0, 1.0]).expand(a.num_envs, 3), dim=-1)
            t[:, 0] = (k * g).unsqueeze(-1) * (120.0 * tilt - 15.0 * rob.data.body_link_ang_vel_w[:, pelvis[0]])
            m = drive.float().view(-1, 1, 1)
            f, t = f * m, t * m
        rob.write_external_wrench_to_sim(f, t, body_ids=pelvis)
    opt = torch.optim.Adam(mlp.parameters(), lr=a.lr)
    env.reset()
    obs = wrapped.get_observations()
    t0, it, keep = time.time(), 0, []
    while (done := (time.time() - t0) / 60 / a.minutes) < 1.0:
        beta = a.beta + (a.beta_end - a.beta) * min(1.0, done / 0.7)
        X, Y, falls, wsum, dist = [], [], torch.zeros(a.num_envs), 0.0, 0.0
        drive = torch.arange(a.num_envs) < beta * a.num_envs
        for _ in range(a.steps):
            with torch.no_grad():
                raw = mlp(obs["actor"])
                y = decode(raw, term.mid, term.half_range)
                yc, w = fix.correct(y)
                ex = raw.clone()
                ex[:, arm_raw] = encode_home(yc, term.mid, term.half_range)[:, arm_raw]
                harness(drive, a.harness * max(0.0, 1.0 - done / 0.8) if a.body else 0.0)
                raw = torch.where(drive.unsqueeze(-1), ex, raw)
                wsum += float(w.mean())
                dist += float((fix.cmd.aim_w() - fix.cmd.reach_pos_w()).norm(dim=-1).mean())
            X.append(obs["actor"].clone()), Y.append(yc)
            obs, _, dones, extras = wrapped.step(raw)
            falls += (dones.bool() & ~extras.get("time_outs", torch.zeros_like(dones)).bool()).float()
        X, Y = torch.cat(X), torch.cat(Y)
        ok = torch.isfinite(X).all(-1) & (X.abs() < 100).all(-1) & torch.isfinite(Y).all(-1)
        keep = [*keep[-29:], (X[ok], Y[ok])]
        for g in opt.param_groups:
            g["lr"] = a.lr * (1.0 if done < 0.6 else 1.0 - 0.9 * (done - 0.6) / 0.4)
        total = 0.0
        for bx, by in [keep[-1], *(keep[int(i)] for i in torch.randint(len(keep), (3,)))]:
            for mb in torch.randperm(len(bx)).split(1536):
                r = mlp(bx[mb])
                loss = ((decode(r, term.mid[:1], term.half_range[:1]) - by[mb]) / term.half_range[:1]).square().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mlp.parameters(), 1.0)
                opt.step()
            total = loss.item()
        if it % 10 == 0:
            k = int(drive.sum())
            print(f"it {it} {100 * done:.0f} % beta {beta:.2f} loss {total:.5f} correcting {wsum / a.steps:.2f} "
                  f"hand-point {dist / a.steps:.3f} m  falls: corrected {int(falls[:k].sum())} of {k}, "
                  f"alone {int(falls[k:].sum())} of {a.num_envs - k}", flush=True)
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
                   "trained_via": f"point_correct.py: deterministic arm corrections (IK, gain {a.gain}) on {base}, "
                                  f"{'arms+legs+waist, harness ' + str(a.harness) + ', ' if a.body else ''}DAgger beta {a.beta}->{a.beta_end}, points {a.z_min}-{a.z_max} m, {it} iterations"},
                  f, indent=1)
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
