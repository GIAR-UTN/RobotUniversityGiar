"""Settling time against hand-to-target distance, stage point_volume (José, 2026-12-09).

Every parallel env gets the same scene, so all the orders take about as long: the robot stands
still 1 s, then EACH hand gets its own target at exactly the same distance d, the hands' segment
moved by one displacement (so the targets' segment is parallel to the hands' and at d from
both), in a random direction, the targets' height drawn in 0..--top m. Each target is a ball of
its own size (magnitude 0.4-1 x OBJECT_RADIUS), the fingertips' ring should match it and its
normal look at it. Fixed in the world, as the training's "spot" points.

Per env, the transient ends when the three hand signals (worst hand) stay within a band of
their final value (mean of the last 1.5 s) until the end:
  position  aim_error (fingertips' circle to its point)     band --band_m (3 cm)
  size      |ring radius - ball radius|                     band --band_ring (1 cm)
  facing    angle between the ring's normal and the point   band --band_deg (10 deg)
settle_s = the latest of the three. A fall gives none (counted apart).

Output: per distance n, falls, settle mean / median / p90, final position error, and the fit
settle = a + b d (least squares over the medians), the order duration to train with.

usage: SIMULATOR=mjlab python legged_gym/scripts/settle_calib.py --checkpoint X.pt
         [--ds 0.2 0.4 0.6 0.9 1.2 1.6] [--k 24] [--top 0.4] [--seconds 12] --out res.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(REPO)
os.environ.setdefault("SIMULATOR", "mjlab")

import torch  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--ds", type=float, nargs="+", default=[0.2, 0.4, 0.6, 0.9, 1.2, 1.6])
    ap.add_argument("--k", type=int, default=24, help="envs per distance")
    ap.add_argument("--top", type=float, default=0.4, help="targets' height drawn in 0..top m")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--band_m", type=float, default=0.03)
    ap.add_argument("--band_ring", type=float, default=0.01)
    ap.add_argument("--band_deg", type=float, default=10.0)
    ap.add_argument("--push", action="store_true", help="keep the training pushes (default: off, a clean transient)")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from dataclasses import asdict

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg

    import mjlab_tasks  # noqa: F401
    from mjlab_tasks.antagonist import mdp
    from mjlab_tasks.antagonist.g1_edu_antagonist_env_cfg import OBJECT_RADIUS, rugiar_g1_edu_antagonist_env_cfg
    from mjlab_tasks.native_physics import enable_native_physics

    task = "Rugiar-G1Edu-Antagonist"
    cfg = rugiar_g1_edu_antagonist_env_cfg(stage="point_volume")
    if not a.push:
        cfg.events.pop("push_robot", None)
    cfg.episode_length_s = a.seconds + 5.0  # no time-out inside the scene
    ds = a.ds
    n = a.k * len(ds)
    cfg.scene.num_envs = n
    rl = load_rl_cfg(task)
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    enable_native_physics(env, a.threads)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=rl.clip_actions)
    runner = MjlabOnPolicyRunner(wrapped, asdict(rl), None, "cpu")
    sd = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    runner.alg.actor.load_state_dict(sd["actor_state_dict"])
    act = runner.alg.actor.mlp
    cmd, rob = env.command_manager.get_term(mdp.COMMAND), env.scene["robot"]

    torch.manual_seed(a.seed)
    env.reset()
    every = torch.arange(n)

    def stand():
        cmd.magnitude[:] = 0.0
        cmd.target_w[:, :, :2] = rob.data.root_link_pos_w[:, :2].unsqueeze(1)
        cmd.target_w[:, :, 2] = 0.0
        cmd.carried[:], cmd.face[:], cmd.turn[:] = False, False, 0.0
        cmd.time_left[:] = float("inf")
        cmd.heading_yaw0[:] = cmd.yaw()

    stand()
    env.command_manager.compute(0.0)
    obs = wrapped.get_observations()
    fell = torch.zeros(n, dtype=torch.bool)

    def step():
        nonlocal obs, fell
        with torch.no_grad():
            obs, _, dones, ex = wrapped.step(act(obs["actor"]))
        fell |= dones.bool() & ~ex.get("time_outs", torch.zeros_like(dones)).bool()

    for _ in range(int(1.0 / env.step_dt)):  # stand still first
        step()

    # The scene: both hands' segment moved by the same displacement of length d.
    d = torch.tensor(ds).repeat_interleave(a.k)
    hands = cmd.reach_pos_w().clone()                            # [n, 2, 3]
    yaw = cmd.yaw()
    th = yaw + torch.empty(n).uniform_(-math.pi, math.pi)
    zt = torch.empty(n).uniform_(0.0, a.top)
    dz = (zt - hands[..., 2].mean(1)).clamp(-0.9 * d, 0.9 * d)
    h = (d.square() - dz.square()).clamp(min=0).sqrt()
    disp = torch.stack([h * th.cos(), h * th.sin(), dz], -1)
    target = hands + disp.unsqueeze(1)
    target[..., 2] = target[..., 2].clamp(min=0.0)
    mag = torch.empty(n, 2).uniform_(0.4, 1.0)
    # give_far sets the order's state (face the point, fixed in the world); then the exact points.
    rel = target - rob.data.root_link_pos_w.unsqueeze(1)
    c, s = yaw.cos().unsqueeze(1), yaw.sin().unsqueeze(1)
    x, y = c * rel[..., 0] + s * rel[..., 1], -s * rel[..., 0] + c * rel[..., 1]
    cmd.give_far(every, torch.atan2(y, x), cmd.figure.level(x, y), mag, torch.zeros(n, dtype=torch.bool))
    cmd.target_w[:] = target
    cmd.time_left[:] = float("inf")
    d_real = (target - hands).norm(dim=-1).max(-1).values

    steps = int(a.seconds / env.step_dt)
    pos, ring, ang = (torch.zeros(n, steps) for _ in range(3))
    for t in range(steps):
        step()
        pos[:, t] = cmd.aim_error().max(-1).values
        ring[:, t] = (cmd.circle_radius() - cmd.object_size()).abs().max(-1).values
        ang[:, t] = torch.rad2deg(mdp.point_cos(env).clamp(-1, 1).acos()).max(-1).values

    tail = int(1.5 / env.step_dt)
    dt = env.step_dt

    def settle(sig, band):
        final = sig[:, -tail:].mean(1, keepdim=True)
        out = (sig - final).abs() > band                      # [n, steps]
        last = torch.where(out.any(1), steps - 1 - out.flip(1).float().argmax(1), torch.full((n,), -1))
        return (last + 1).float() * dt, final.squeeze(1)

    t_pos, f_pos = settle(pos, a.band_m)
    t_ring, f_ring = settle(ring, a.band_ring)
    t_ang, f_ang = settle(ang, a.band_deg)
    t_all = torch.stack([t_pos, t_ring, t_ang], -1).max(-1).values
    # Settled only if it did before the last 1.5 s (else it was still moving at the end).
    ok = ~fell & (t_all < a.seconds - 1.5)

    rows, per = [], {}
    for i in range(n):
        rows.append({"d": ds[i // a.k], "d_real": round(float(d_real[i]), 3), "z": round(float(zt[i]), 3),
                     "size": [round(float(m) * OBJECT_RADIUS, 3) for m in mag[i]], "fell": bool(fell[i]),
                     "settle_s": round(float(t_all[i]), 2) if ok[i] else None,
                     "settle_pos_s": round(float(t_pos[i]), 2), "settle_ring_s": round(float(t_ring[i]), 2),
                     "settle_ang_s": round(float(t_ang[i]), 2),
                     "final_pos_m": round(float(f_pos[i]), 3), "final_ring_m": round(float(f_ring[i]), 3),
                     "final_ang_deg": round(float(f_ang[i]), 1)})
    for j, dv in enumerate(ds):
        sl = rows[j * a.k:(j + 1) * a.k]
        st = sorted(r["settle_s"] for r in sl if r["settle_s"] is not None)
        live = [r for r in sl if not r["fell"]]
        per[str(dv)] = {"n": len(sl), "falls": sum(r["fell"] for r in sl), "settled": len(st),
                        "settle_mean_s": round(statistics.mean(st), 2) if st else None,
                        "settle_median_s": round(statistics.median(st), 2) if st else None,
                        "settle_p90_s": round(st[int(0.9 * (len(st) - 1))], 2) if st else None,
                        "final_pos_m": round(statistics.mean(r["final_pos_m"] for r in live), 3) if live else None,
                        "final_ang_deg": round(statistics.mean(r["final_ang_deg"] for r in live), 1) if live else None,
                        "which_last": {k: sum(1 for r in live if r["settle_s"] is not None and r[f"settle_{k}_s"] == r["settle_s"])
                                       for k in ("pos", "ring", "ang")}}
    pts = [(float(k), v["settle_median_s"]) for k, v in per.items() if v["settle_median_s"] is not None]
    fit = None
    if len(pts) >= 2:
        mx, my = statistics.mean(p[0] for p in pts), statistics.mean(p[1] for p in pts)
        b = sum((p[0] - mx) * (p[1] - my) for p in pts) / max(sum((p[0] - mx) ** 2 for p in pts), 1e-9)
        fit = {"a_s": round(my - b * mx, 2), "b_s_per_m": round(b, 2), "speed_m_s": round(1 / b, 2) if b > 0 else None}
    out = {"checkpoint": a.checkpoint, "top": a.top, "push": a.push, "seconds": a.seconds,
           "bands": [a.band_m, a.band_ring, a.band_deg], "by_d": per, "fit_median": fit, "envs": rows}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({"by_d": per, "fit_median": fit}, indent=1))


if __name__ == "__main__":
    main()
