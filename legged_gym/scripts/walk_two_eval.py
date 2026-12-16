"""Headless gate for the antagonist family's walk_two stage: one point per
hand, held like two sticks at the outer edge of the chosen figure. Cases:
DISPLACEMENT (both hands on the same point, 8 directions; one hand only, 4),
TURN (points that differ in angle: turn that angle, then walk) and "released".
K envs per case, SECONDS s, the stage's training env (pushes and DR included),
deterministic policy, fixed seed.

--bridge scores the policy as the viewer drives walk_v1 today (one point 1 m
away, both hands), which knows no turns: the bar for DISPLACEMENT.

  speed       displacement: velocity along the asked direction / asked speed, 0..1 (fall = 0)
  off         displacement: velocity across it / asked speed
  yaw_err_deg displacement: |heading - start heading| at the end
  turn_miss   turn: |heading - asked heading| at the end / asked turn, 0..1 (fall = 1)
  hands_dz_m  |height difference between the palms|, mean over the run
  drift_m     released only: how far it wandered

score (lower is better) = 2 (1 - speed) + off + 2 turn_miss + 0.01 yaw_err_deg
  + 2 falls + slip_per_m + 0.02 jerk_per_m + 0.001 impact_per_m
  + 0.5 t_over_80_s + 0.3 finger_dev + 0.5 drift_m + 3 hands_dz_m
(slip, jerk and impact per metre: displacement cases)

usage: python legged_gym/scripts/walk_two_eval.py --checkpoint X.pt [--bridge] [--out res.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(REPO)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("SIMULATOR", "mjlab")

import torch  # noqa: E402

D = math.sqrt(0.5)
A, B, L, R, O = (1, 0), (-1, 0), (0, 1), (0, -1), (0, 0)
CASES = {"ahead": (A, A), "ahead_left": ((D, D),) * 2, "left": (L, L), "back_left": ((-D, D),) * 2,
         "back": (B, B), "back_right": ((-D, -D),) * 2, "right": (R, R), "ahead_right": ((D, -D),) * 2,
         "L_only_ahead": (A, O), "R_only_ahead": (O, A), "L_only_left": (L, O), "R_only_right": (O, R),
         "turn_L_left_R_ahead": (L, A), "turn_L_ahead_R_right": (A, R), "turn_45_left": ((D, D), A),
         "turn_45_right": (A, (D, -D)), "turn_L_back_R_ahead": (B, A), "turn_L_ahead_R_back": (A, B),
         "released": (O, O)}


def evaluate(checkpoints: list[str], k: int = 16, seconds: float = 8.0, threads: int = 8, seed: int = 0,
             bridge: bool = False, level: float | None = None) -> list[dict]:
    from quality_metrics import QualityMeter

    from mjlab_tasks.antagonist import mdp
    from mjlab_tasks.antagonist.graft_policy import build

    n = k * len(CASES)
    env, wrapped, runner = build(n, "cpu", threads, "Rugiar-G1Edu-Antagonist", stage="walk_two")
    cmd, rob = env.command_manager.get_term(mdp.COMMAND), env.scene["robot"]
    cmd.walk_bridge_m = 1.0 if bridge else None
    fingers = mdp._joint_cols(env, mdp.FINGER_KEYS)
    ang, mag = torch.zeros(n, 2), torch.zeros(n, 2)
    for c, sticks in enumerate(CASES.values()):
        for h, st in enumerate(sticks):
            if st != O:
                ang[c * k:(c + 1) * k, h], mag[c * k:(c + 1) * k, h] = math.atan2(st[1], st[0]), 1.0
    lv = torch.full((n, 2), level or cmd.figure.outer)

    def order(j):
        cmd.give_sticks(j, ang[j], lv[j], mag[j])
        cmd.time_left[j] = float("inf")

    turning = torch.tensor([c.startswith("turn") for c in CASES]).repeat_interleave(k)
    still = mag.sum(-1) == 0
    moving = ~turning & ~still
    out = []
    for ck in checkpoints:
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        runner.alg.actor.load_state_dict(sd["actor_state_dict"])
        mlp = runner.alg.actor.mlp
        torch.manual_seed(seed)
        env.reset()
        order(torch.arange(n))
        env.command_manager.compute(0.0)
        qm = QualityMeter(env)
        qm.set_active(torch.ones(n, dtype=torch.bool))
        obs = wrapped.get_observations()
        p0, goal = rob.data.root_link_pos_w[:, :2].clone(), cmd.heading_yaw0.clone()
        err, along, across, asked, fin, hdz = (torch.zeros(n) for _ in range(6))
        drift, fell = torch.zeros(n), torch.zeros(n, dtype=torch.bool)
        steps = int(seconds / env.step_dt)
        for _ in range(steps):
            with torch.no_grad():
                obs, _, dones, ex = wrapped.step(mlp(obs["actor"]))
            f = dones.bool() & ~ex.get("time_outs", torch.zeros_like(dones)).bool()
            fell |= f
            qm.set_active(~fell)
            if dones.any():  # a reset draws a new order: put ours back
                j = dones.nonzero().flatten()
                order(j)
            live = (~fell).float()
            err = torch.where(fell, err, torch.rad2deg(torch.remainder(cmd.yaw() - goal + math.pi, 2 * math.pi) - math.pi).abs())
            vc, v = cmd.walk_velocity(), mdp._vel_heading(env)
            s = vc.norm(dim=-1)
            d = vc / s.unsqueeze(-1).clamp(min=1e-6)
            along += live * (v * d).sum(-1) * env.step_dt
            across += live * (v[:, 0] * d[:, 1] - v[:, 1] * d[:, 0]) * env.step_dt
            asked += s * env.step_dt
            fin += mdp.joint_pos_normalized(env)[:, fingers].abs().mean(-1) / steps
            hdz += mdp.palm_height_diff(env) / steps
            drift = torch.where(fell, drift, (rob.data.root_link_pos_w[:, :2] - p0).norm(dim=-1))
        env.scene.update = qm._orig_update  # one meter per checkpoint
        den = asked.clamp(min=1e-3)
        speed = (along / den).clamp(0, 1) * (~fell)
        off = (across.abs() / den)
        miss = torch.where(fell, torch.ones(n), (err / torch.rad2deg(cmd.turn).abs().clamp(min=1.0)).clamp(0, 1))
        q = [qm.results(j, max(float(along[j]), 0.5)) for j in range(n)]
        good = moving & ~fell

        def mean(v, sel):
            v = torch.as_tensor(v, dtype=torch.float32)
            return float(v[sel].mean()) if sel.any() else 1.0

        m = {"speed": mean(speed, moving), "off": mean(off, good), "yaw_err_deg": mean(err, good), "turn_miss": mean(miss, turning),
             "fall_rate": float(fell.float().mean()), "drift_m": mean(drift, still),
             **{a: mean([x[b] for x in q], good) for a, b in (
                 ("slip_per_m", "foot_slip_m_per_m"), ("jerk_per_m", "torque_rate_kNm_per_m"),
                 ("impact_per_m", "impact_excess_Ns_per_m"), ("t_over_80_s", "time_above_80pct_s"),
                 ("peak_torque", "peak_torque_ratio"))},
             "finger_dev": mean(fin, good), "hands_dz_m": mean(hdz, ~fell)}
        score = (2 * (1 - m["speed"]) + m["off"] + 2 * m["fall_rate"] + 0.01 * m["yaw_err_deg"] + 2 * m["turn_miss"] + m["slip_per_m"]
                 + 0.02 * m["jerk_per_m"] + 0.001 * m["impact_per_m"] + 0.5 * m["t_over_80_s"]
                 + 0.3 * m["finger_dev"] + 0.5 * m["drift_m"] + 3 * m["hands_dz_m"])
        cases = {}
        for c, name in enumerate(CASES):
            i = slice(c * k, (c + 1) * k)
            cases[name] = {"speed": round(float(speed[i].mean()), 2), "m_s": round(float(along[i].mean()) / seconds, 2),
                           "asked": round(float(asked[i].mean()) / seconds, 2),
                           "yaw_err_deg": round(float(err[i].mean()), 1), "hands_dz_cm": round(100 * float(hdz[i].mean()), 1), "falls": int(fell[i].sum())}
        out.append({"checkpoint": ck, "bridge": bridge, "score": round(score, 4),
                    **{a: round(b, 3) for a, b in m.items()}, "cases": cases})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, nargs="+")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--bridge", action="store_true")
    ap.add_argument("--level", type=float, default=None, help="where the points are (default: the outer edge). "
                    "1.245 = the edge the first walk_two runs trained on, before the blue band grew")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    os.chdir(REPO)
    res = evaluate(a.checkpoint, a.k, a.seconds, a.threads, bridge=a.bridge, level=a.level)
    for r in res:
        print(json.dumps({x: y for x, y in r.items() if x != "cases"}))
        for c, v in r["cases"].items():
            print(f"  {c:22}", v)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res[0] if len(res) == 1 else res, f, indent=1)
