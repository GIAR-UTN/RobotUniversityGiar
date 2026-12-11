"""walk_point's first policy: DAgger from PointTeacher, starting at the walk_far
policy's own weights (José, 2026-12-08: "a partir de esta"). RL goes on from there.

    SIMULATOR=mjlab python legged_gym/scripts/point_distill.py --out policies/g1edu_antagonist_walk_point_v0

The student drives most of the robots and the teacher the others, all of them at
first and a quarter for good, so that the good motion is always in the data. The
teacher labels every state with the joint targets it would ask for.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from . import mdp
from .antagonist_action import decode
from .graft_policy import build
from .point_teacher import PointTeacher


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--far", default="policies/g1edu_antagonist_walk_far_v17/train_checkpoint.pt")
    p.add_argument("--near", default="../RobotUniversityGiar-hands/policies/g1edu_hands_v6_8/train_checkpoint.pt")
    p.add_argument("--start", default=None, help="student's first weights (default: --far)")
    p.add_argument("--out", required=True)
    p.add_argument("--num_envs", type=int, default=256)
    p.add_argument("--minutes", type=float, default=30)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--beta", type=float, default=1.0, help="share of the robots the teacher drives at first")
    p.add_argument("--rel_near", type=float, default=None, help="share of the orders in the green zone (default: the stage's)")
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    env, wrapped, runner = build(a.num_envs, "cpu", a.threads, stage="walk_point")
    start = torch.load(a.start or a.far, map_location="cpu", weights_only=False)["actor_state_dict"]
    runner.alg.actor.load_state_dict(start)
    mlp, term = runner.alg.actor.mlp, env.action_manager.get_term(mdp.ACTION_TERM)
    if a.rel_near is not None:
        env.command_manager.get_term(mdp.COMMAND).cfg.rel_near = a.rel_near
    teacher = PointTeacher(env, a.far, a.near)
    opt = torch.optim.Adam(mlp.parameters(), lr=a.lr)
    env.reset()
    obs = wrapped.get_observations()
    teacher.reset(torch.arange(a.num_envs))
    t0, it, keep = time.time(), 0, []   # keep: a replay of the last batches, so that no scene is forgotten
    while (done := (time.time() - t0) / 60 / a.minutes) < 1.0:
        beta = max(0.25, a.beta - done / 0.4)
        X, Y, falls = [], [], torch.zeros(a.num_envs)
        for _ in range(a.steps):
            with torch.no_grad():
                y = teacher.raw(obs["actor"])
                raw = torch.where(torch.arange(a.num_envs).unsqueeze(-1) < beta * a.num_envs, y, mlp(obs["actor"]))
                raw = raw + 0.05 * torch.randn_like(raw)
            X.append(obs["actor"].clone()), Y.append(decode(y, term.mid, term.half_range))
            obs, _, dones, ex = wrapped.step(raw)
            falls += (dones.bool() & ~ex.get("time_outs", torch.zeros_like(dones)).bool()).float()
            teacher.after_step(dones.nonzero().flatten())
        X, Y = torch.cat(X), torch.cat(Y)
        ok = torch.isfinite(X).all(-1) & (X.abs() < 100).all(-1) & torch.isfinite(Y).all(-1)  # a physics blow-up
        keep = [*keep[-39:], (X[ok], Y[ok])]
        for g in opt.param_groups:
            g["lr"] = a.lr * (1.0 if done < 0.6 else 1.0 - 0.9 * (done - 0.6) / 0.4)
        total = 0.0
        batches = [keep[-1], *(keep[int(i)] for i in torch.randint(len(keep), (3,)))]
        for bx, by in batches:
            for mb in torch.randperm(len(bx)).split(1536):
                r = mlp(bx[mb])
                loss = (((decode(r, term.mid[:1], term.half_range[:1]) - by[mb]) / teacher.scale_pj) ** 2).mean()
                loss = loss + 1e-3 * r.view(len(mb), -1, 2).sum(-1).square().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mlp.parameters(), 1.0)
                opt.step()
            total = loss.item()
        if it % 20 == 0:
            k = int(beta * a.num_envs)
            print(f"it {it} {100 * done:.0f} % beta {beta:.2f} loss {total:.4f} falls: teacher {int(falls[:k].sum())} of {k}, student {int(falls[k:].sum())} of {a.num_envs - k}", flush=True)
            if not torch.isfinite(torch.tensor(total)):
                raise SystemExit("diverged")
        it += 1
    os.makedirs(a.out, exist_ok=True)
    runner.save(os.path.join(a.out, "train_checkpoint.pt"))
    from mjlab.rl import MjlabOnPolicyRunner
    MjlabOnPolicyRunner.export_policy_to_onnx(runner, a.out, "checkpoint.onnx")
    base = os.path.basename(os.path.dirname(a.start or a.far))
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump({"task": "Rugiar-G1Edu-Antagonist", "stage": "walk_point", "simulator": "mjlab",
                   "category": "g1edu-mjlab-antagonist", "base_policy": base,
                   "trained_via": f"point_distill.py: DAgger from {base} (far) + {os.path.basename(os.path.dirname(a.near))} "
                                  f"(near, crouch) + arm inverse kinematics, {it} iterations"}, f, indent=1)
    print("wrote", a.out, "iterations", it)


if __name__ == "__main__":
    main()
