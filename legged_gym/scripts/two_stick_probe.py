"""How does an antagonist walking policy take two sticks? Not a gate: a look
at commands it never trained on (points at the figure's edge, one hand only,
a different point per hand). Points are re-placed around the robot every step,
like the sticks do. 16 envs per case, 8 s, play env (no pushes), no falls
replaced. Reports the pelvis velocity in the START heading, the yaw change
and the falls.

    python legged_gym/scripts/two_stick_probe.py policies/X/train_checkpoint.pt [...]
"""
from __future__ import annotations

import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(REPO)
os.environ.setdefault("SIMULATOR", "mjlab")

import torch  # noqa: E402

K, SECONDS = 16, 8.0
A, B, L, R, O = (1, 0), (-1, 0), (0, 1), (0, -1), (0, 0)
STICKS = {"both ahead": (A, A), "both back": (B, B), "both left": (L, L), "both right": (R, R),
          "left hand only, ahead": (A, O), "right hand only, ahead": (O, A),
          "R ahead + L left": (L, A), "L ahead + R right": (A, R), "L left + R right": (L, R),
          "L ahead + R back": (A, B), "released": (O, O)}


def main():
    from mjlab_tasks.antagonist import mdp
    from mjlab_tasks.antagonist.graft_policy import build
    from mjlab_tasks.antagonist.reach_zones import FIGURE, ReachFigure

    # Reference: the same directions at a fixed distance (what it trained on).
    figs = {"figure": FIGURE, **{f"{r:g} m": ReachFigure((r, r), 0.1, 1.0) for r in (1.0, 1.5, 2.5)}}
    cases = [(f, s) for f in figs for s in STICKS]
    n = K * len(cases)
    env, wrapped, runner = build(n, "cpu", 8, "Rugiar-G1Edu-Antagonist", stage="walk")
    term, rob = env.command_manager.get_term(mdp.COMMAND), env.scene["robot"]
    loc, mag = torch.zeros(n, 2, 2), torch.zeros(n, 2)
    for c, (f, s) in enumerate(cases):
        for h, st in enumerate(STICKS[s]):
            p = figs[f].from_stick(*st)
            if p is not None:
                loc[c * K:(c + 1) * K, h] = torch.tensor(p)
                mag[c * K:(c + 1) * K, h] = 1.0

    def pin():
        pos, yaw = rob.data.root_link_pos_w, term.yaw()
        c, s = yaw.cos().unsqueeze(1), yaw.sin().unsqueeze(1)
        term.target_w[..., 0] = pos[:, :1] + c * loc[..., 0] - s * loc[..., 1]
        term.target_w[..., 1] = pos[:, 1:2] + s * loc[..., 0] + c * loc[..., 1]
        term.target_w[..., 2] = 0.0
        term.magnitude[:] = mag
        term.time_left[:] = 1e9
        term.heading_yaw0[:] = yaw

    for ck in sys.argv[1:]:
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        runner.alg.actor.load_state_dict(sd["actor_state_dict"])
        mlp = runner.alg.actor.mlp
        torch.manual_seed(0)
        env.reset()
        pin()
        obs = wrapped.get_observations()
        y0, p0 = term.yaw().clone(), rob.data.root_link_pos_w[:, :2].clone()
        last, turn = y0.clone(), torch.zeros(n)
        fell, path = torch.zeros(n, dtype=torch.bool), torch.zeros(n, 2)
        steps = int(SECONDS / env.step_dt)
        for _ in range(steps):
            pin()
            with torch.no_grad():
                obs, _, dones, ex = wrapped.step(mlp(obs["actor"]))
            fell |= dones.bool()
            y = term.yaw()
            live = (~fell).float()
            turn += live * (torch.remainder(y - last + math.pi, 2 * math.pi) - math.pi)
            last = y.clone()
            # velocity in the robot's own heading, as the stick sees it
            v = rob.data.root_link_lin_vel_w
            path += live.unsqueeze(1) * env.step_dt * torch.stack(
                [v[:, 0] * y.cos() + v[:, 1] * y.sin(), -v[:, 0] * y.sin() + v[:, 1] * y.cos()], 1)
        print(f"\n{ck}\n{'figure':8}{'sticks':26}{'vx':>7}{'vy':>7}{'turn deg/s':>12}{'falls':>7}")
        for c, (f, s) in enumerate(cases):
            i = slice(c * K, (c + 1) * K)
            vx, vy = (path[i] / SECONDS).mean(0).tolist()
            print(f"{f:8}{s:26}{vx:7.2f}{vy:7.2f}{math.degrees(float(turn[i].mean())) / SECONDS:12.1f}{int(fell[i].sum()):7d}")


if __name__ == "__main__":
    main()
