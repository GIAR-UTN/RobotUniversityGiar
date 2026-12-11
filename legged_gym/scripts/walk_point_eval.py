"""Headless gate for the antagonist family's walk_point stage (walk and point):
each hand at its own point near the floor, and walking not forgotten.

  near_<deg>   a place in the green zone, 10 cm above the floor, hands 20 cm apart
  close_0      the same, nearer the feet;  twin_0: the same point for both hands
  left_0, right_0   one hand only
  spot_<deg>   a fixed place on the blue edge: walk there, then point
  edge_*, mid_*   far points held by the sticks (edge_left / edge_right: one stick alone): walk there, tall
  released     no order: be still

K envs per case, SECONDS s, the stage's training env (pushes and DR included),
deterministic policy, fixed seed. All of the last 2 s unless said; a fall = the worst value.

  hand_m       hand to its point, mean of the hands with one (near, spot, one hand); the hand is the
               palm, or in stage point_volume the circle of its five fingertips (reach_frame)
  hand_10cm    share of those hands within 10 cm
  ring_m, ring_err_m  radius of the fingertips' ring, and its difference with the ball's (magnitude x
               object_radius; stage point_volume, magnitude 1 here): not in the score
  hand_dz_m    palm height minus point height, same hands, falls left out (not in the score)
  aim_deg      angle between the hand and the direction to its point (hands over 10 cm away)
  face_deg     heading to place;  run_m_s, speed: held far points, as in walk_far_eval
  short_m      how much the pelvis is below 0.72 m in those far cases
  step_rate    share of time with a foot in the air, with nothing to walk (near_0, close_0, released)
  rest_joint   RMS joint speed with no order (rad/s);  drift_m: released, whole run
  rest_asym_rad  left-right asymmetry with no order

score (lower is better; since 2026-12-08 16:40 with short_m and 3 more far cases) = 10 short_m + 5 hand_m + aim_deg/90 + 2 face_deg/90 + 2 (1 - speed) + 5 falls + 2 step_rate
  + rest_joint + drift_m + rest_asym_rad + 0.5 slip_per_m + 0.02 jerk_per_m + 0.5 t_over_80_s

usage: python legged_gym/scripts/walk_point_eval.py --checkpoint X.pt [Y.pt ...] [--out res.json]
       stage point_volume: --stage point_volume --seconds 10 --zs 0.1 0.5 0.9 (score = mean over the heights)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(REPO)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("SIMULATOR", "mjlab")

import torch  # noqa: E402

OUTER = 99.0  # = the figure's outer edge
# name: (direction deg, level, half gap m, left, right, held)
CASES = {**{f"near_{d}": (d, 0.8, 0.1, 1, 1, 0) for d in (0, 45, -45, 90, -90, 180)},
         "close_0": (0, 0.6, 0.1, 1, 1, 0), "twin_0": (0, 0.8, 0.0, 1, 1, 0),
         "left_0": (0, 0.8, 0.1, 1, 0, 0), "right_0": (0, 0.8, 0.1, 0, 1, 0),
         **{f"spot_{d}": (d, OUTER, 0.1, 1, 1, 0) for d in (0, 90, -90)},
         "edge_0": (0, OUTER, 0, 1, 1, 1), "edge_180": (180, OUTER, 0, 1, 1, 1), "mid_0": (0, 1.28, 0, 1, 1, 1),
         "mid_180": (180, 1.1, 0, 1, 1, 1), "edge_left_180": (180, OUTER, 0, 1, 0, 1), "edge_right_0": (0, OUTER, 0, 0, 1, 1),
         "released": (0, 0.8, 0, 0, 0, 0)}


def evaluate(checkpoints: list, k: int = 16, seconds: float = 8.0, threads: int = 8, seed: int = 0,
             z: float = 0.1, stage: str = "walk_point") -> list[dict]:
    from quality_metrics import QualityMeter

    from mjlab_tasks.antagonist import mdp
    from mjlab_tasks.antagonist.graft_policy import build

    n = k * len(CASES)
    env, wrapped, runner = build(n, "cpu", threads, "Rugiar-G1Edu-Antagonist", stage=stage)
    cmd, rob = env.command_manager.get_term(mdp.COMMAND), env.scene["robot"]
    col = lambda i: torch.tensor([float(c[i]) for c in CASES.values()]).repeat_interleave(k)  # noqa: E731
    ang, level, half = torch.deg2rad(col(0)), col(1).clamp(max=cmd.figure.outer), col(2)
    gap, mag, held = torch.stack([half, -half], -1), torch.stack([col(3), col(4)], -1), col(5).bool()

    def order(j):
        cmd.give_place(j, ang[j], level[j], gap[j], mag[j], held[j])
        cmd.target_w[j, :, 2] = z
        cmd.time_left[j] = float("inf")

    is_ = lambda *p: torch.tensor([c.startswith(p) for c in CASES]).repeat_interleave(k)  # noqa: E731
    still, walk, spot = is_("released"), is_("edge", "mid"), is_("spot")
    point = ~still & ~walk
    quiet = is_("near_0", "close_0", "released")
    slow, fast = cmd.cfg.far_speed
    ask = slow + (fast - slow) * ((level - 1.0) / (cmd.figure.outer - 1.0)).clamp(0, 1)
    body = torch.tensor([i for i, nm in enumerate(env.action_manager.get_term(mdp.ACTION_TERM).joint_names)
                         if not any(f in nm for f in mdp.FINGER_KEYS)])
    jid = env.action_manager.get_term(mdp.ACTION_TERM).joint_ids[body]
    out = []
    for ck in checkpoints:
        teacher = ck(env) if callable(ck) else None  # a function env -> point_teacher.PointTeacher
        if teacher is None:
            sd = torch.load(ck, map_location="cpu", weights_only=False)
            runner.alg.actor.load_state_dict(sd["actor_state_dict"])
        act = runner.alg.actor.mlp if teacher is None else teacher.raw
        torch.manual_seed(seed)
        env.reset()
        order(torch.arange(n))
        env.command_manager.compute(0.0)
        qm = QualityMeter(env)
        qm.set_active(torch.ones(n, dtype=torch.bool))
        obs = wrapped.get_observations()
        if teacher is not None:
            teacher.reset(torch.arange(n))
        p0 = rob.data.root_link_pos_w[:, :2].clone()
        way, face, v_end, drift, asym, air, jv, pelvis = (torch.zeros(n) for _ in range(8))
        hand, aim, dz, ring, rad = (torch.zeros(n, 2) for _ in range(5))
        fell = torch.zeros(n, dtype=torch.bool)
        steps, tail = int(seconds / env.step_dt), int(2.0 / env.step_dt)
        for t in range(steps):
            with torch.no_grad():
                obs, _, dones, ex = wrapped.step(act(obs["actor"]))
            if teacher is not None:
                teacher.after_step(dones.nonzero().flatten())
            fell |= dones.bool() & ~ex.get("time_outs", torch.zeros_like(dones)).bool()
            qm.set_active(~fell)
            if dones.any():
                order(dones.nonzero().flatten())
            live = (~fell).float()
            v = rob.data.root_link_lin_vel_w[:, :2]
            to = v[:, 0] * cmd.heading_yaw0.cos() + v[:, 1] * cmd.heading_yaw0.sin()
            way += live * to * env.step_dt
            if t >= steps - tail:
                face += torch.rad2deg(cmd.heading_error().abs()) / tail
                asym += mdp.asymmetry(env) / tail
                v_end += live * to / tail
                hand += cmd.aim_error() / tail
                dz += (cmd.reach_pos_w()[..., 2] - cmd.aim_w()[..., 2]) / tail
                rad += cmd.circle_radius() / tail
                ring += (cmd.circle_radius() - cmd.object_size()).abs() / tail
                aim += torch.rad2deg(mdp.point_cos(env).clamp(-1, 1).acos()) / tail
                air += (env.scene["feet_ground_contact"].data.found <= 0).reshape(n, -1).any(-1).float() / tail
                jv += rob.data.joint_vel[:, jid].square().mean(-1) / tail
                pelvis += rob.data.root_link_pos_w[:, 2] / tail
            drift = torch.where(fell, drift, (rob.data.root_link_pos_w[:, :2] - p0).norm(dim=-1))
        env.scene.update = qm._orig_update  # one meter per checkpoint
        face[fell], hand[fell], aim[fell], air[fell] = 180.0, 1.0, 180.0, 1.0
        speed = (way / (ask * seconds)).clamp(0, 1) * (~fell)
        q = [qm.results(j, max(float(way[j]), 0.5)) for j in range(n)]
        on = mag > 0
        per = (hand * on).sum(-1) / on.sum(-1).clamp(min=1)  # mean of the hands with a point
        aim = torch.where(hand > 0.1, aim, torch.zeros_like(aim))
        per_aim = (aim * on).sum(-1) / on.sum(-1).clamp(min=1)

        def mean(x, sel):
            x = torch.as_tensor(x, dtype=torch.float32)
            return float(x[sel].mean()) if sel.any() else 1.0

        per_dz = (dz * on).sum(-1) / on.sum(-1).clamp(min=1)
        per_ring = (ring * on).sum(-1) / on.sum(-1).clamp(min=1)
        per_rad = (rad * on).sum(-1) / on.sum(-1).clamp(min=1)
        m = {"hand_m": mean(per, point), "hand_dz_m": mean(per_dz, point & ~fell),
             "ring_m": mean(per_rad, point & ~fell), "ring_err_m": mean(per_ring, point & ~fell), "hand_10cm": float((hand < 0.1)[point][on[point]].float().mean()),
             "aim_deg": mean(per_aim, point), "face_deg": mean(face, ~still), "speed": mean(speed, walk), "short_m": mean((0.72 - pelvis).clamp(min=0.0), walk), "run_m_s": mean(v_end, is_("edge")),
             "fall_rate": float(fell.float().mean()), "step_rate": mean(air, quiet),
             "rest_joint": mean(jv, still & ~fell) ** 0.5, "drift_m": mean(drift, still), "rest_asym_rad": mean(asym, still),
             **{a: mean([x[b] for x in q], ~fell) for a, b in (("t_over_80_s", "time_above_80pct_s"), ("peak_torque", "peak_torque_ratio"))},
             **{a: mean([x[b] for x in q], walk & ~fell) for a, b in (
                 ("slip_per_m", "foot_slip_m_per_m"), ("jerk_per_m", "torque_rate_kNm_per_m"))}}
        score = (10 * m["short_m"] + 5 * m["hand_m"] + m["aim_deg"] / 90 + 2 * m["face_deg"] / 90 + 2 * (1 - m["speed"]) + 5 * m["fall_rate"]
                 + 2 * m["step_rate"] + m["rest_joint"] + m["drift_m"] + m["rest_asym_rad"] + 0.5 * m["slip_per_m"]
                 + 0.02 * m["jerk_per_m"] + 0.5 * m["t_over_80_s"])
        cases = {}
        for i, c in enumerate(CASES):
            s = slice(i * k, (i + 1) * k)
            cases[c] = {"hand_cm": [round(100 * float(h)) if o > 0 else None for h, o in zip(hand[s].mean(0), mag[i * k])],
                        "dz_cm": round(100 * float(per_dz[s].mean())), "aim_deg": round(float(per_aim[s].mean())), "face_deg": round(float(face[s].mean()), 1),
                        "v_end": round(float(v_end[s].mean()), 2), "pelvis_m": round(float(pelvis[s].mean()), 2),
                        "foot_up": round(float(air[s].mean()), 2), "falls": int(fell[s].sum())}
        out.append({"checkpoint": "teacher" if teacher else ck, "score": round(score, 4), **{a: round(b, 3) for a, b in m.items()}, "cases": cases})
    return out


def combine_heights(by_z: dict) -> list[dict]:
    """One record per checkpoint from the runs at each height: every number the mean over
    the heights, "by_z" the main ones at each, the cases named case@z."""
    out = []
    for j in range(len(next(iter(by_z.values())))):
        runs = {z: r[j] for z, r in by_z.items()}
        first = next(iter(runs.values()))
        rec = {"checkpoint": first["checkpoint"]}
        for key, v in first.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                rec[key] = round(sum(r[key] for r in runs.values()) / len(runs), 4)
        rec["by_z"] = {str(z): {key: r[key] for key in ("score", "hand_m", "hand_dz_m", "hand_10cm", "fall_rate")}
                       for z, r in runs.items()}
        rec["cases"] = {f"{c}@{z}": v for z, r in runs.items() for c, v in r["cases"].items()}
        out.append(rec)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=[], nargs="+")
    ap.add_argument("--teacher", nargs=2, metavar=("FAR", "NEAR"), help="also score point_teacher.PointTeacher made of these two")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--z", type=float, default=0.1, help="height of the points (m)")
    ap.add_argument("--zs", type=float, nargs="+", default=None,
                    help="several heights (m): every case at each, score = their mean (stage point_volume)")
    ap.add_argument("--stage", default="walk_point", help="the env the cases run in (walk_point, point_volume)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    os.chdir(REPO)
    if a.teacher:
        from mjlab_tasks.antagonist.point_teacher import PointTeacher
        a.checkpoint = [lambda env: PointTeacher(env, *a.teacher), *a.checkpoint]
    if a.zs and len(a.zs) > 1:
        res = combine_heights({z: evaluate(a.checkpoint, a.k, a.seconds, a.threads, z=z, stage=a.stage) for z in a.zs})
    else:
        res = evaluate(a.checkpoint, a.k, a.seconds, a.threads, z=(a.zs or [a.z])[0], stage=a.stage)
    for r in res:
        print(json.dumps({x: y for x, y in r.items() if x != "cases"}))
        for c, v in r["cases"].items():
            print(f"  {c:12}", v)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res[0] if len(res) == 1 else res, fh, indent=1)
