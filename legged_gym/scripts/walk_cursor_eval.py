"""Headless gate for the antagonist family's walk stage
(Rugiar-G1Edu-Antagonist, stage walk, "face" semantics -- José 2026-12-06:
the body and eyes point at the coordinate, the robot walks there forwards).

Cases: a point 1 m away in 8 directions -- ahead, behind, sides, diagonals,
symmetric -- (magnitude 1, and 0.5 ahead), and "stay" (no order). K envs
per case, 8 s each (time to turn around), policy deterministic, the stage's
training env (pushes and DR included).

Per case: final distance to the point, falls, facing error = |final heading
- direction from the start to the point| (for "stay": heading drift). One
score, lower is better:
    score = mean final error (m) + 2 x fall rate + 0.01 x mean facing error (deg)

Also reported, not scored: "circle", the cursor held diagonally ahead-left
in the robot's view (like the stick) -- it should keep turning left.

usage:
  python legged_gym/scripts/walk_cursor_eval.py --checkpoint policies/X/train_checkpoint.pt [--out res.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(REPO)
os.environ.setdefault("SIMULATOR", "mjlab")

import torch  # noqa: E402

D = 1.0 / math.sqrt(2)
CASES = [("ahead", 1, 0, 1.0), ("ahead_slow", 1, 0, 0.5), ("back", -1, 0, 1.0), ("left", 0, 1, 1.0),
         ("right", 0, -1, 1.0), ("ahead_left", D, D, 1.0), ("ahead_right", D, -D, 1.0),
         ("back_left", -D, D, 1.0), ("back_right", -D, -D, 1.0), ("stay", 0, 0, 0.0)]


def evaluate(checkpoint: str, k: int = 8, seconds: float = 8.0, threads: int = 4, seed: int = 0) -> dict:
    from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

    from mjlab_tasks.antagonist import mdp
    from mjlab_tasks.antagonist.graft_policy import build

    n = k * (len(CASES) + 1)
    torch.manual_seed(seed)  # same pushes / DR draws for every checkpoint compared
    env, wrapped, runner = build(n, "cpu", threads, "Rugiar-G1Edu-Antagonist", stage="walk")
    torch.manual_seed(seed)
    sd = torch.load(checkpoint, map_location="cpu", weights_only=False)
    runner.alg.actor.load_state_dict(sd["actor_state_dict"])
    mlp = runner.alg.actor.mlp
    cmd = env.command_manager.get_term(mdp.COMMAND)
    rob = env.scene["robot"]
    env.reset()
    obs = wrapped.get_observations()
    nc = len(CASES) * k  # the last k envs are the "circle" cursor
    for c, (_, x, y, m) in enumerate(CASES):
        cmd.set_walk(torch.arange(c * k, (c + 1) * k), x, y, m)
    circ = torch.arange(nc, n)
    cmd.set_walk(circ, D, D, 1.0)
    cmd.follow[circ] = True
    cmd.follow_local[circ] = torch.tensor([D, D])

    def yaw(q):
        return torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))

    def wrap(a):
        return torch.remainder(a + math.pi, 2 * math.pi) - math.pi

    y0 = yaw(rob.data.root_link_quat_w).clone()
    start = rob.data.root_link_pos_w[:, :2].clone()
    goal_w = cmd.target_w.mean(1).clone()
    goal_mag = cmd.magnitude.clone()
    want = torch.atan2(goal_w[:, 1] - start[:, 1], goal_w[:, 0] - start[:, 0])
    falls = torch.zeros(n)
    fell_once = torch.zeros(n, dtype=torch.bool)
    turned = torch.zeros(n)
    prev = y0.clone()
    for _ in range(int(seconds / env.step_dt)):
        with torch.no_grad():
            obs, _, dones, ex = wrapped.step(mlp(obs["actor"]))
        to = ex.get("time_outs", torch.zeros_like(dones))
        f = dones.bool() & ~to.bool()
        falls += f.float()
        fell_once |= f
        cur = yaw(rob.data.root_link_quat_w)
        turned += wrap(cur - prev)
        prev = cur
        if f.any():  # a reset env gets a new random command: put its goal back
            ids = f.nonzero().flatten()
            fixed = ids[ids < nc]
            cmd.target_w[fixed] = goal_w[fixed].unsqueeze(1).expand(-1, 2, 3)
            cmd.time_left[ids] = float("inf")
            cmd.magnitude[ids] = goal_mag[ids]
            cmd.follow[fixed] = False
            cmd.follow[ids[ids >= nc]] = True
            cmd.follow_local[ids[ids >= nc]] = torch.tensor([D, D])
    err = (rob.data.root_link_pos_w[:, :2] - goal_w[:, :2]).norm(dim=-1)
    yf = yaw(rob.data.root_link_quat_w)
    stay = torch.tensor([m == 0 for (_, _, _, m) in CASES for _ in range(k)] + [False] * (n - nc))
    face = torch.rad2deg(wrap(yf - torch.where(stay, y0, want))).abs()
    err[fell_once] = 1.0  # a fall counts as not arriving
    face[fell_once] = 180.0
    cases = {}
    for c, (name, *_r) in enumerate(CASES):
        s = slice(c * k, (c + 1) * k)
        cases[name] = {"error_m": round(float(err[s].mean()), 3), "falls": int(falls[s].sum()),
                       "face_deg": round(float(face[s].mean()), 1)}
    g = slice(0, nc)
    fall_rate = float(fell_once[g].float().mean())
    score = float(err[g].mean()) + 2.0 * fall_rate + 0.01 * float(face[g].mean())
    cs = slice(nc, n)
    circle = {"turned_deg": round(float(torch.rad2deg(turned[cs]).mean()), 1),
              "moved_m": round(float((rob.data.root_link_pos_w[cs, :2] - start[cs]).norm(dim=-1).mean()), 2),
              "falls": int(falls[cs].sum())}
    return {"checkpoint": checkpoint, "score": round(score, 4), "mean_error_m": round(float(err[g].mean()), 3),
            "fall_rate": round(fall_rate, 3), "mean_face_deg": round(float(face[g].mean()), 1),
            "cases": cases, "circle": circle}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    os.chdir(REPO)
    r = evaluate(a.checkpoint, a.k, threads=a.threads)
    print(json.dumps(r, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(r, f, indent=1)
