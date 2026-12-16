"""Headless gate for the antagonist family's walk_far stage: the same point in
both hands, in the figure's far (blue) band. The robot must end up FACING it and
go there, fast with the point on the outer edge, slower towards the inner border.

  edge_<deg>   held on the outer edge, 8 directions (+ = left): turn, then run
  mid_0, in_0  held ahead, halfway across the band / near its inner border
  spot_<deg>   a fixed spot, 4 directions: turn, get there, stop with it within reach
  released     no order

K envs per case, SECONDS s, the stage's training env (pushes and DR included),
deterministic policy, fixed seed.

  face_deg    angle between the robot's heading and the point, mean of the last 2 s (fall = 180)
  side_bias   |left - right| of that, over the mirrored directions / 180
  speed       held: progress towards the point / what the order asks at that
              distance from the start, i.e. the time spent turning counts (fall = 0)
  run_m_s     edge cases: speed towards the point, mean of the last 2 s
  off_target  in_0, mid_0: |speed - asked| / asked, last 2 s
  spot_left_m spot: metres left to bring it within reach; spot_v: speed at the end
  drift_m     released only; rest_v, rest_asym_rad: speed and left-right asymmetry of the posture (mdp.asymmetry), last 2 s

score (lower is better) = 3 face_deg/90 + side_bias + 2 (1 - speed) + off_target + 2 spot_left_m + spot_v
  + 3 falls + 0.5 slip_per_m + 0.02 jerk_per_m + 0.001 impact_per_m
  + 0.5 t_over_80_s + 0.3 finger_dev + 0.5 drift_m + 3 hands_dz_m + rest_asym_rad

usage: python legged_gym/scripts/walk_far_eval.py --checkpoint X.pt [Y.pt ...] [--out res.json]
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

# name: (direction deg, where in the band 0..1, held, order)
CASES = {**{f"edge_{d}": (d, 1.0, True, True) for d in (0, 45, 90, 135, 180, -135, -90, -45)},
         "mid_0": (0, 0.5, True, True), "in_0": (0, 0.1, True, True),
         **{f"spot_{d}": (d, 1.0, False, True) for d in (0, 90, 180, -90)},
         "released": (0, 0.0, False, False)}


def evaluate(checkpoints: list[str], k: int = 16, seconds: float = 8.0, threads: int = 8, seed: int = 0) -> list[dict]:
    from quality_metrics import QualityMeter

    from mjlab_tasks.antagonist import mdp
    from mjlab_tasks.antagonist.graft_policy import build

    n = k * len(CASES)
    env, wrapped, runner = build(n, "cpu", threads, "Rugiar-G1Edu-Antagonist", stage="walk_far")
    cmd, rob = env.command_manager.get_term(mdp.COMMAND), env.scene["robot"]
    fingers = mdp._joint_cols(env, mdp.FINGER_KEYS)
    col = lambda i: torch.tensor([float(c[i]) for c in CASES.values()]).repeat_interleave(k)  # noqa: E731
    ang, frac, held, mag = torch.deg2rad(col(0)), col(1), col(2).bool(), col(3)
    level = 1.0 + (cmd.figure.outer - 1.0) * frac
    slow, fast = cmd.cfg.far_speed
    ask = (slow + (fast - slow) * frac) * mag

    def order(j):
        cmd.give_far(j, ang[j], level[j], mag[j], held[j])
        cmd.time_left[j] = float("inf")

    is_ = lambda p: torch.tensor([c.startswith(p) for c in CASES]).repeat_interleave(k)  # noqa: E731
    edge, spot, still, steady = is_("edge"), is_("spot"), is_("released"), is_("mid") | is_("in_")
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
        p0 = rob.data.root_link_pos_w[:, :2].clone()
        way, face, v_end, fin, hdz, drift, left, asym = (torch.zeros(n) for _ in range(8))
        fell = torch.zeros(n, dtype=torch.bool)
        steps, tail = int(seconds / env.step_dt), int(2.0 / env.step_dt)
        for t in range(steps):
            with torch.no_grad():
                obs, _, dones, ex = wrapped.step(mlp(obs["actor"]))
            fell |= dones.bool() & ~ex.get("time_outs", torch.zeros_like(dones)).bool()
            qm.set_active(~fell)
            if dones.any():  # a reset draws a new order: put ours back
                order(dones.nonzero().flatten())
            live = (~fell).float()
            # Towards the point, in the world: heading_yaw0 is its bearing.
            v = rob.data.root_link_lin_vel_w[:, :2]
            to = v[:, 0] * cmd.heading_yaw0.cos() + v[:, 1] * cmd.heading_yaw0.sin()
            way += live * to * env.step_dt
            fin += mdp.joint_pos_normalized(env)[:, fingers].abs().mean(-1) / steps
            hdz += mdp.palm_height_diff(env) / steps
            if t >= steps - tail:
                face += torch.rad2deg(cmd.heading_error().abs()) / tail
                asym += mdp.asymmetry(env) / tail
                v_end += live * torch.where(spot | still, v.norm(dim=-1), to) / tail
            drift = torch.where(fell, drift, (rob.data.root_link_pos_w[:, :2] - p0).norm(dim=-1))
            left = torch.where(fell, left, cmd.walk_left())
        env.scene.update = qm._orig_update  # one meter per checkpoint
        face[fell] = 180.0
        speed = (way / (ask * seconds).clamp(min=1e-3)).clamp(0, 1) * (~fell)
        q = [qm.results(j, max(float(way[j]), 0.5)) for j in range(n)]
        good = (edge | steady) & ~fell

        def mean(x, sel):
            x = torch.as_tensor(x, dtype=torch.float32)
            return float(x[sel].mean()) if sel.any() else 1.0

        by = {c: slice(i * k, (i + 1) * k) for i, c in enumerate(CASES)}
        f = {c: float(face[s].mean()) for c, s in by.items()}
        m = {"face_deg": mean(face, edge | spot), "side_bias": sum(abs(f[f"edge_{d}"] - f[f"edge_-{d}"]) for d in (45, 90, 135)) / 540,
             "speed": mean(speed, edge), "run_m_s": mean(v_end, edge), "off_target": mean(((v_end - ask).abs() / ask.clamp(min=0.1)), steady),
             "spot_left_m": mean(left, spot), "spot_v": mean(v_end, spot),
             "fall_rate": float(fell.float().mean()), "drift_m": mean(drift, still),
             "rest_v": mean(v_end, still), "rest_asym_rad": mean(asym, still),
             **{a: mean([x[b] for x in q], good) for a, b in (
                 ("slip_per_m", "foot_slip_m_per_m"), ("jerk_per_m", "torque_rate_kNm_per_m"),
                 ("impact_per_m", "impact_excess_Ns_per_m"), ("t_over_80_s", "time_above_80pct_s"),
                 ("peak_torque", "peak_torque_ratio"))},
             "finger_dev": mean(fin, good), "hands_dz_m": mean(hdz, ~fell)}
        score = (3 * m["face_deg"] / 90 + m["side_bias"] + 2 * (1 - m["speed"]) + m["off_target"] + 2 * m["spot_left_m"] + m["spot_v"]
                 + 3 * m["fall_rate"] + 0.5 * m["slip_per_m"] + 0.02 * m["jerk_per_m"] + 0.001 * m["impact_per_m"]
                 + 0.5 * m["t_over_80_s"] + 0.3 * m["finger_dev"] + 0.5 * m["drift_m"] + 3 * m["hands_dz_m"] + m["rest_asym_rad"])
        cases = {c: {"face_deg": round(f[c], 1), "v_end": round(float(v_end[s].mean()), 2), "asked": round(float(ask[s].mean()), 2),
                     "left_m": round(float(left[s].mean()), 2), "hands_dz_cm": round(100 * float(hdz[s].mean()), 1),
                     "falls": int(fell[s].sum())} for c, s in by.items()}
        out.append({"checkpoint": ck, "score": round(score, 4), **{a: round(b, 3) for a, b in m.items()}, "cases": cases})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, nargs="+")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    os.chdir(REPO)
    res = evaluate(a.checkpoint, a.k, a.seconds, a.threads)
    for r in res:
        print(json.dumps({x: y for x, y in r.items() if x != "cases"}))
        for c, v in r["cases"].items():
            print(f"  {c:12}", v)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res[0] if len(res) == 1 else res, fh, indent=1)
