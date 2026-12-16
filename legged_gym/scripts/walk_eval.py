"""Headless gate for the antagonist family's walk stage -- TRANSLATION
(Rugiar-G1Edu-Antagonist, José 2026-12-07): a point on a ring around the
robot, 2.5 m away; the robot walks there WITHOUT TURNING (forwards,
backwards, sideways, diagonally). "The robot walks towards the point
within a radius: that is the test."

Cases: 8 directions, symmetric (ahead, behind, sides, diagonals), all at
RADIUS m, magnitude 1. K envs per case, SECONDS s each, the stage's
training env on the flat floor (pushes and DR included), deterministic
policy, fixed seed so every checkpoint compared gets the same draws.
QualityMeter samples every physics substep.

Per env:
  arrived       came within ARRIVE_M of the point (any time)
  final_m       distance to the point at the end (a fall counts as RADIUS)
  advance       (start distance - closest distance) / start distance, 0..1
  t_arrive_s    time to first come within ARRIVE_M (SECONDS if never)
  turn_deg      |heading now - heading at the start|, mean over the run (should stay ~0)
  slip_per_m    feet sliding on the ground, per metre advanced
  jerk_per_m    sum of |torque changes| (kN m) per metre: smoothness
  impact_per_m  foot force beyond body weight (N s) per metre: stomping
  falls, foot_slip_m, t_over_80_s, peak_torque, finger_dev

score (lower is better) =
  final_m / RADIUS + (1 - arrive rate) + 2 x fall rate + slip_per_m
  + 0.02 x jerk_per_m + 0.001 x impact_per_m
  + 0.5 x t_over_80_s + 0.3 x finger_dev + 0.01 x turn_deg

usage:
  python legged_gym/scripts/walk_eval.py --checkpoint policies/X/train_checkpoint.pt [--out res.json]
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

TASK = "Rugiar-G1Edu-Antagonist"
RADIUS = 2.5
ARRIVE_M = 0.4
DIRS = [("ahead", 0), ("ahead_left", 45), ("left", 90), ("back_left", 135), ("back", 180),
        ("back_right", -135), ("right", -90), ("ahead_right", -45)]


def evaluate(checkpoint: str, k: int = 8, seconds: float = 12.0, threads: int = 4, seed: int = 0) -> dict:
    from quality_metrics import QualityMeter

    from mjlab_tasks.antagonist import mdp
    from mjlab_tasks.antagonist.graft_policy import build

    n = k * len(DIRS)
    torch.manual_seed(seed)
    env, wrapped, runner = build(n, "cpu", threads, TASK, stage="walk")
    torch.manual_seed(seed)
    sd = torch.load(checkpoint, map_location="cpu", weights_only=False)
    runner.alg.actor.load_state_dict(sd["actor_state_dict"])
    mlp = runner.alg.actor.mlp
    cmd = env.command_manager.get_term(mdp.COMMAND)
    rob = env.scene["robot"]
    fingers = mdp._joint_cols(env, mdp.FINGER_KEYS)
    qm = QualityMeter(env)
    env.reset()
    obs = wrapped.get_observations()
    for c, (_, deg) in enumerate(DIRS):
        a = math.radians(deg)
        cmd.set_walk(torch.arange(c * k, (c + 1) * k), RADIUS * math.cos(a), RADIUS * math.sin(a), 1.0)
    goal = cmd.target_w.mean(1)[:, :2].clone()
    start = rob.data.root_link_pos_w[:, :2].clone()
    d0 = (goal - start).norm(dim=-1)
    closest = d0.clone()
    fell = torch.zeros(n, dtype=torch.bool)
    arrived = torch.zeros(n, dtype=torch.bool)
    t_arr = torch.full((n,), seconds)
    turn = torch.zeros(n)
    fin_dev = torch.zeros(n)

    def yaw(q):
        return torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))

    y0 = yaw(rob.data.root_link_quat_w).clone()

    def turn_now():
        e = torch.remainder(yaw(rob.data.root_link_quat_w) - y0 + math.pi, 2 * math.pi) - math.pi
        return torch.rad2deg(e).abs()

    qm.set_active(torch.ones(n, dtype=torch.bool))
    steps = int(seconds / env.step_dt)
    for i in range(steps):
        with torch.no_grad():
            obs, _, dones, ex = wrapped.step(mlp(obs["actor"]))
        to = ex.get("time_outs", torch.zeros_like(dones))
        f = dones.bool() & ~to.bool()
        fell |= f
        qm.set_active(~fell)
        if f.any():  # keep a reset env's goal (it no longer counts anyway)
            ids = f.nonzero().flatten()
            cmd.target_w[ids, :, :2] = goal[ids].unsqueeze(1)
            cmd.time_left[ids] = float("inf")
            cmd.magnitude[ids] = 1.0
        dist = (rob.data.root_link_pos_w[:, :2] - goal).norm(dim=-1)
        live = ~fell
        closest = torch.where(live, torch.minimum(closest, dist), closest)
        new = live & ~arrived & (dist < ARRIVE_M)
        if new.any():
            t_arr[new] = (i + 1) * env.step_dt
        arrived |= new
        turn += turn_now() / steps
        fin_dev += mdp.joint_pos_normalized(env)[:, fingers].abs().mean(-1) / steps
    final = (rob.data.root_link_pos_w[:, :2] - goal).norm(dim=-1)
    final[fell] = RADIUS
    turn[fell] = 180.0
    advance = ((d0 - closest) / d0).clamp(0, 1)
    advance[fell & ~arrived] = 0.0
    # per metre advanced, so stopping short doesn't look clean
    q = [qm.results(j, max(float(d0[j] - closest[j]), 0.5)) for j in range(n)]
    ok = ~fell

    def mean_ok(v):
        v = torch.as_tensor(v, dtype=torch.float32)
        return float(v[ok].mean()) if ok.any() else 1.0

    m = {
        "arrive_rate": round(float(arrived.float().mean()), 3),
        "final_m": round(float(final.mean()), 3),
        "advance": round(float(advance.mean()), 3),
        "t_arrive_s": round(float(t_arr.mean()), 2),
        "turn_deg": round(float(turn.mean()), 1),
        "fall_rate": round(float(fell.float().mean()), 3),
        "foot_slip_m": round(mean_ok([x["foot_slip_m"] for x in q]), 3),
        "slip_per_m": round(mean_ok([x["foot_slip_m_per_m"] for x in q]), 3),
        "jerk_per_m": round(mean_ok([x["torque_rate_kNm_per_m"] for x in q]), 3),
        "impact_per_m": round(mean_ok([x["impact_excess_Ns_per_m"] for x in q]), 1),
        "t_over_80_s": round(mean_ok([x["time_above_80pct_s"] for x in q]), 3),
        "peak_torque": round(mean_ok([x["peak_torque_ratio"] for x in q]), 3),
        "finger_dev": round(mean_ok(fin_dev), 3),
        "impact_Ns": round(mean_ok([x["impact_excess_Ns"] for x in q]), 2),
    }
    score = (m["final_m"] / RADIUS + (1 - m["arrive_rate"]) + 2 * m["fall_rate"] + m["slip_per_m"]
             + 0.02 * m["jerk_per_m"] + 0.001 * m["impact_per_m"]
             + 0.5 * m["t_over_80_s"] + 0.3 * m["finger_dev"] + 0.01 * m["turn_deg"])
    cases = {}
    for c, (name, _) in enumerate(DIRS):
        s = slice(c * k, (c + 1) * k)
        cases[name] = {"arrived": round(float(arrived[s].float().mean()), 2), "final_m": round(float(final[s].mean()), 2),
                       "t_s": round(float(t_arr[s].mean()), 1),
                       "turn_deg": round(float(turn[s].mean()), 1), "falls": int(fell[s].sum())}
    return {"checkpoint": checkpoint, "score": round(score, 4), **m, "cases": cases}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    os.chdir(REPO)
    r = evaluate(a.checkpoint, a.k, a.seconds, threads=a.threads)
    print(json.dumps(r, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(r, f, indent=1)
