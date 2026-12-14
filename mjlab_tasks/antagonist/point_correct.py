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
(DAgger). Only the arm muscles are rewritten when executing: the legs keep their own co-contraction.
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

    def __init__(self, env, gain: float):  # noqa: D107 (no super().__init__: no leg teachers)
        dev = env.device
        self.env, self.cmd = env, env.command_manager.get_term(mdp.COMMAND)
        self.term = env.action_manager.get_term(mdp.ACTION_TERM)
        self.table = {k: v.to(dev) for k, v in arm_table().items()}
        names = list(self.term.joint_names)
        self.arms = torch.tensor([[names.index(f"{s}_{k}_joint") for k in ARM_KEYS] for s in ("left", "right")], device=dev)
        self.mirror = torch.tensor([[1.0] * 7, [-1.0 if ("roll" in k or "yaw" in k) else 1.0 for k in ARM_KEYS]], device=dev)
        self.torso = env.scene["robot"].find_bodies(("torso_link",))[0][0]
        self.gain, self.t = gain, 0
        self.goal = torch.zeros(env.num_envs, 2, 7, device=dev)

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
    a = p.parse_args()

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
    fix = ArmCorrector(env, a.gain)
    arm_raw = torch.stack([2 * fix.arms.reshape(-1), 2 * fix.arms.reshape(-1) + 1], -1).reshape(-1)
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
                                  f"DAgger beta {a.beta}->{a.beta_end}, points {a.z_min}-{a.z_max} m, {it} iterations"},
                  f, indent=1)
    print("wrote", a.out, "iterations", it)


if __name__ == "__main__":
    main()
