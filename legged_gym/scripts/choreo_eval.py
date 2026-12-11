"""Play the choreographies on candidate policies and compare them, case by case.

José (2026-12-04): every policy is tested against fixed command sequences
(mjlab_tasks/velocity/choreographies.json), like QA cases. The validation
split is never trained on, so it is the install gate. One env per case, all
cases at once, in the play config (no noise or pushes).

Per step of each case, after a 1.5 s transition window (see the JSON's
_comment for the timing):
  xy   mean |v_xy - cmd| m/s      wz   mean |wz - cmd| rad/s
  h    mean |z - cmd| m           t    time-to-command: seconds until the
                                       channel that changed most reaches its
                                       new value (0.8 s mean, within 25 %)
  tq   peak torque, % of the motor's limit
  tilt mean sole tilt while on the ground, degrees
  slip mean horizontal speed of a foot while it is on the ground, m/s
  land mean ground force when a foot lands, N (the robot weighs ~35 kg:
       standing still each foot carries ~170 N)
A case that falls is marked FELL and scored no further.

usage:
  SIMULATOR=mjlab python legged_gym/scripts/choreo_eval.py \\
      [--split validation|train|all] [--steps] [--json out.json] \\
      name=path/to/policy.onnx [name=path ...]
The first policy is the baseline. Any case another policy does worse on is
flagged (xy/wz error up >20 % and >0.03, a new fall, t up >0.5 s,
sole tilt up >3 deg, slip up >25 % and >0.02 m/s, landing force up >20 %).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(REPO)  # append: the repo's own rsl_rl/ must not shadow the pip one

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402

import mjlab_tasks  # noqa: F401,E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.managers.scene_entity_config import SceneEntityCfg  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402
from mjlab.utils.lab_api.math import quat_apply_inverse  # noqa: E402
from mjlab_tasks.assets.g1_revo2 import ACTUATED_HAND_JOINTS  # noqa: E402
from mjlab_tasks.velocity import mdp  # noqa: E402
from mjlab_tasks.velocity.choreography import DEFAULT_STEP_S, load_cases  # noqa: E402

TASK = "Rugiar-G1Edu-Hands"
TRANSITION_S = 1.5
SCALE = np.array([1.0, 1.0, 1.0, 0.27])  # vx vy wz h: how much a change "counts"


def run_policy(onnx_path: str, split: str, dur_scale: float = 1.0, reps: int = 3):
    cases = load_cases(split)
    cfg = load_env_cfg(TASK, play=True)
    cfg.scene.num_envs = len(cases) * reps   # env i plays case i % n_cases
    tw = cfg.commands["twist"]
    tw.choreo_eval, tw.choreo_split = True, split
    tw.choreo_dur_scale = (dur_scale, dur_scale)
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    term = env.command_manager.get_term("twist")
    rob = env.scene["robot"]
    hc = SceneEntityCfg("robot", joint_names=ACTUATED_HAND_JOINTS, preserve_order=True)
    hc.resolve(env.scene)
    lim = env.sim.mj_model.actuator_forcerange[rob.indexing.ctrl_ids.cpu().numpy(), 1]
    feet, _ = rob.find_bodies(mdp.FOOT_BODIES, preserve_order=True)
    contact = env.scene["feet_ground_contact"]

    sess = ort.InferenceSession(onnx_path)
    iname = sess.get_inputs()[0].name
    n = len(cases) * reps
    total = [sum(max(s.get("dur", DEFAULT_STEP_S) * dur_scale, tw.choreo_min_step_s) for s in c["steps"])
             for c in cases]
    n_steps = int(max(total) / env.step_dt) + 2
    obs, _ = env.reset()
    fell = np.zeros(n, dtype=bool)
    log = []  # per sim step: [n, 18]
    was_on = torch.ones(n, 2, dtype=torch.bool)   # standing at reset: not a landing
    for k in range(n_steps):
        o = obs["actor"].numpy().astype(np.float32)
        a = np.concatenate([sess.run(None, {iname: o[i:i + 1]})[0] for i in range(n)])
        obs, _, term_, _, _ = env.step(torch.as_tensor(a))
        fell |= term_.numpy().astype(bool)
        v = rob.data.root_link_lin_vel_b
        w = rob.data.root_link_ang_vel_b[:, 2]
        z = rob.data.root_link_pos_w[:, 2]
        q = rob.data.body_link_quat_w[:, feet]
        g = quat_apply_inverse(q.reshape(-1, 4), torch.tensor([0.0, 0.0, -1.0]).expand(q.shape[0] * 2, 3))
        tilt = torch.rad2deg(torch.asin(g[:, :2].norm(dim=-1).clamp(max=1.0))).view(n, 2)
        on = (contact.data.found > 0).float()
        tilt_on = (tilt * on).sum(-1) / on.sum(-1).clamp(min=1)
        fv = rob.data.body_link_lin_vel_w[:, feet, :2].norm(dim=-1)            # [n, 2]
        slip = torch.where(on.sum(-1) > 0, (fv * on).sum(-1) / on.sum(-1).clamp(min=1), torch.nan)
        fz = contact.data.force.norm(dim=-1)                                    # [n, 2]
        new = (on > 0) & ~was_on
        land = (fz * new).sum(-1)
        land = torch.where(land > 0, land, torch.nan)
        was_on = on > 0
        tqf = rob.data.actuator_force.abs().numpy() / lim
        tq = tqf.max(-1)
        tq_mean = tqf.mean(-1)
        acc = rob.data.joint_acc.square().mean(-1).sqrt().numpy()   # RMS joint acceleration
        cmd = term.command
        log.append(np.column_stack([
            term.case_id.numpy(), term.step_id.numpy(), term.step_time.numpy(),
            v[:, 0].numpy(), v[:, 1].numpy(), w.numpy(), z.numpy(),
            cmd[:, 0].numpy(), cmd[:, 1].numpy(), cmd[:, 2].numpy(), cmd[:, 3].numpy(),
            tq, tilt_on.numpy(), fell.copy(), acc, tq_mean, slip.numpy(), land.numpy()]))
        if fell.all():
            break
    env.close()
    return cases, np.stack(log)  # [T, n, 18]


def score(cases, L, dur_scale=1.0):
    """Score every env, then average each case over its repetitions (the
    play config still randomises the initial state, so one run is noisy:
    v5's peak torque on one case read 72 % and 92 % in two runs)."""
    runs = {}
    for i in range(L.shape[1]):
        c = cases[i % len(cases)]
        runs.setdefault(c["name"], []).append(_score_env(c, L[:, i], dur_scale))
    out = {}
    for name, rs in runs.items():
        agg = {}
        for k in ("xy", "wz", "h", "t", "tq", "tilt", "acc", "tqm", "eff", "radius", "slip", "land"):
            v = [r[k] for r in rs if r[k] is not None and r[k] != float("inf")]
            agg[k] = float(np.mean(v)) if v else None
        agg["fell"] = any(r["fell"] for r in rs)
        agg["fell_rate"] = float(np.mean([r["fell"] for r in rs]))
        agg["tags"], agg["steps"] = rs[0]["tags"], rs[0]["steps"]
        out[name] = agg
    return out


def _score_env(c, rec, dur_scale):
    if True:
        fell_at = np.argmax(rec[:, 13] > 0) if (rec[:, 13] > 0).any() else None
        steps = []
        prev = np.array([0, 0, 0, 0.72])
        for j, s in enumerate(c["steps"]):
            idx = np.where((rec[:, 1] == j) & (rec[:, 13] == 0))[0]
            if fell_at is not None:
                idx = idx[idx < fell_at]
            target = np.array(s["cmd"], dtype=float)
            if len(idx) < 10:
                steps.append(None)
                prev = target
                continue
            r = rec[idx]
            win = min(TRANSITION_S, 0.4 * s.get("dur", DEFAULT_STEP_S) * dur_scale)
            settled = r[r[:, 2] >= win]
            trans = r[r[:, 2] < win]
            ch = int(np.argmax(np.abs(target - prev) / SCALE))
            change = target[ch] - prev[ch]
            t_cmd = None
            if abs(change) > 1e-6:
                y = r[:, 3 + ch]
                m = np.array([y[max(0, k - 39):k + 1].mean() for k in range(len(y))])
                ok = np.abs(m - target[ch]) <= 0.25 * abs(change)
                t_cmd = float(r[np.argmax(ok), 2]) if ok.any() else float("inf")
            # José: in a turn or gait change, the best is the largest change
            # reached with the softest joint accelerations and the least
            # torque. reached = share of the commanded change done by the end
            # of the transition window; eff = reached / mean torque share.
            reached = None
            if abs(change) > 1e-6 and len(trans):
                k0 = max(0, len(trans) - 10)
                reached = float(np.clip((trans[k0:, 3 + ch].mean() - prev[ch]) / change, 0, 1.5))
            acc_t = float(trans[:, 14].mean()) if len(trans) else None
            tqm_t = float(trans[:, 15].mean()) if len(trans) else None
            # José: the smaller the turning circle the better. Pure turns
            # only: radius = planar speed / yaw rate (in place = 0).
            radius = None
            if target[0] == 0 and target[1] == 0 and abs(target[2]) > 0.1 and len(settled):
                radius = float(np.hypot(settled[:, 3], settled[:, 4]).mean() / max(abs(settled[:, 5]).mean(), 1e-3))
            steps.append(dict(reached=reached, acc=acc_t, tqm=tqm_t, radius=radius,
                eff=(reached / tqm_t) if (reached is not None and tqm_t) else None,
                xy=float(np.hypot(settled[:, 3] - settled[:, 7], settled[:, 4] - settled[:, 8]).mean()) if len(settled) else None,
                wz=float(np.abs(settled[:, 5] - settled[:, 9]).mean()) if len(settled) else None,
                h=float(np.abs(settled[:, 6] - settled[:, 10]).mean()) if len(settled) else None,
                t=t_cmd, tq=float(r[:, 11].max()), tilt=float(r[:, 12].mean()),
                # José (2026-12-05): feet that do not slip and do not stamp.
                slip=_nanmean(r[:, 16]), land=_nanmean(r[:, 17])))
            prev = target
        good = [s for s in steps if s and s["xy"] is not None]
        mean = lambda key: float(np.mean([s[key] for s in good])) if good else None  # noqa: E731
        ts = [s["t"] for s in steps if s and s["t"] is not None]
        anym = lambda key: (lambda v: float(np.mean(v)) if v else None)(  # noqa: E731
            [s[key] for s in steps if s and s[key] is not None])
        return dict(fell=fell_at is not None, xy=mean("xy"), wz=mean("wz"), h=mean("h"),
                              acc=anym("acc"), tqm=anym("tqm"), eff=anym("eff"), radius=anym("radius"),
                              t=float(np.mean(ts)) if ts else None,
                              tq=max((s["tq"] for s in steps if s), default=None), tilt=mean("tilt"),
                              slip=anym("slip"), land=anym("land"),
                              tags=c.get("tags", []), steps=steps)


def _nanmean(x):
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else None


def worse(base, cand):
    why = []
    if cand["fell"] and not base["fell"]:
        why.append("FELL")
    for k in ("xy", "wz"):
        b, c = base[k], cand[k]
        if b is not None and c is not None and c > b * 1.2 and c - b > 0.03:
            why.append(f"{k} {b:.2f}->{c:.2f}")
    if base["t"] is not None and cand["t"] is not None and cand["t"] - base["t"] > 0.5:
        why.append(f"t {base['t']:.1f}->{cand['t']:.1f}s")
    # José: always protect the torque. Faster is only better if it is not
    # bought with harder motors.
    if base["tq"] is not None and cand["tq"] is not None and cand["tq"] - base["tq"] > 0.10:
        why.append(f"peak tq {100 * base['tq']:.0f}->{100 * cand['tq']:.0f}%")
    if base["tqm"] and cand["tqm"] and cand["tqm"] > base["tqm"] * 1.15:
        why.append(f"transition tq {100 * base['tqm']:.0f}->{100 * cand['tqm']:.0f}%")
    if base["acc"] and cand["acc"] and cand["acc"] > base["acc"] * 1.25:
        why.append(f"joint acc {base['acc']:.0f}->{cand['acc']:.0f}")
    if base["eff"] and cand["eff"] and cand["eff"] < base["eff"] * 0.85:
        why.append(f"eff {base['eff']:.1f}->{cand['eff']:.1f}")
    if base["radius"] is not None and cand["radius"] is not None and cand["radius"] - base["radius"] > 0.05:
        why.append(f"turn radius {base['radius']:.2f}->{cand['radius']:.2f}m")
    if base["tilt"] is not None and cand["tilt"] is not None and cand["tilt"] - base["tilt"] > 3.0:
        why.append(f"tilt {base['tilt']:.0f}->{cand['tilt']:.0f}deg")
    if base.get("slip") is not None and cand.get("slip") is not None \
            and cand["slip"] > base["slip"] * 1.25 and cand["slip"] - base["slip"] > 0.02:
        why.append(f"slip {base['slip']:.2f}->{cand['slip']:.2f}m/s")
    if base.get("land") and cand.get("land") and cand["land"] > base["land"] * 1.2:
        why.append(f"landing {base['land']:.0f}->{cand['land']:.0f}N")
    return why


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policies", nargs="+", help="name=path/to/policy.onnx (first = baseline)")
    ap.add_argument("--split", default="validation", choices=("validation", "train", "all"))
    ap.add_argument("--dur_scale", type=float, default=1.0,
                    help="play every step this many times its duration (e.g. 0.6 = 40 %% faster)")
    ap.add_argument("--reps", type=int, default=4, help="runs per case, averaged")
    ap.add_argument("--engine", default="native", choices=("native", "mjlab"),
                    help="native: plain MuJoCo, threaded (default, ~20x faster on a Mac); mjlab: the original")
    ap.add_argument("--threads", type=int, default=8, help="native engine physics threads")
    ap.add_argument("--workers", type=int, default=6, help="parallel processes (M1 Pro: 8 performance cores)")
    ap.add_argument("--steps", action="store_true", help="also print every step")
    ap.add_argument("--json", help="write all scores here")
    a = ap.parse_args()
    # mjlab runs on the CPU here (mujoco_warp needs CUDA; nothing runs our
    # MJCF on the Mac's Metal GPU, and the policy is only 1-2 % of the time),
    # so the speed-up is parallel processes: one per (policy, repetition).
    # Measured on the M1 Pro: 6 processes ~1.8x one process's best batch.
    if a.engine == "native":
        # choreo_native.py: plain MuJoCo on 8 threads, checked against mjlab
        # step by step (check_parity: 1e-5 after 50 steps). ~20x physics.
        # One sim for all policies: identical friction, COM and start poses.
        from choreo_native import make_sim, run_policy_native
        sim = make_sim(a.split, a.dur_scale, a.reps, a.threads)
        res = {}
        for spec in a.policies:
            name, path = spec.split("=", 1)
            cases, L = run_policy_native(path, sim)
            res[name] = score(cases, L, a.dur_scale)
        sim.close()
        return report(a, res)
    import concurrent.futures as cf
    import multiprocessing as mp
    jobs = [(spec.split("=", 1), r) for spec in a.policies for r in range(a.reps)]
    workers = max(1, min(a.workers, len(jobs)))
    parts = {}
    with cf.ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(run_policy, path, a.split, a.dur_scale, 1): name for (name, path), _ in jobs}
        for fu in cf.as_completed(futs):
            cases, L = fu.result()
            parts.setdefault(futs[fu], []).append(L)
    res = {}
    for spec in a.policies:
        name = spec.split("=", 1)[0]
        Ls = parts[name]
        T = max(x.shape[0] for x in Ls)   # pad runs that stopped early (all fell) with their last row
        Ls = [np.concatenate([x, np.repeat(x[-1:], T - x.shape[0], 0)]) for x in Ls]
        res[name] = score(cases, np.concatenate(Ls, axis=1), a.dur_scale)
    return report(a, res)


def report(a, res):
    names = list(res)
    f = lambda x, p=2: "  -  " if x is None else (f"{x:.{p}f}" if x != float("inf") else " nunca")  # noqa: E731
    print(f"\nsplit: {a.split}  steps x{a.dur_scale}   (xy m/s, wz rad/s, h m: mean error after the"
          f" transition window; t: s to reach the command; eff: share of the change reached in the"
          f" window per mean torque share (higher = more change for less motor); acc: RMS joint"
          f" acceleration in the window; tq: peak % of motor limit; r: turning radius m on pure"
          f" turns (0 = in place); tilt: sole deg; slip: stance-foot speed m/s; land: landing force N)")
    for case in res[names[0]]:
        print(f"\n{case}  [{', '.join(res[names[0]][case]['tags'])}]")
        for nm in names:
            r = res[nm][case]
            flag = "" if nm == names[0] else ("  <-- " + "; ".join(worse(res[names[0]][case], r)) if worse(res[names[0]][case], r) else "")
            print(f"  {nm:22s} {('FELL%d/%d ' % (round(r['fell_rate'] * a.reps), a.reps)) if r['fell'] else '         '}xy {f(r['xy'])}  wz {f(r['wz'])}  h {f(r['h'], 3)}"
                  f"  t {f(r['t'], 1)}  eff {f(r['eff'], 1)}  acc {f(r['acc'], 0)}  tq {f(r['tq'] and 100 * r['tq'], 0)}%"
                  f"  r {f(r['radius'])}  tilt {f(r['tilt'], 1)}  slip {f(r.get('slip'))}  land {f(r.get('land'), 0)}{flag}")
            if a.steps:
                for j, s in enumerate(r["steps"]):
                    if s:
                        print(f"      step {j}: xy {f(s['xy'])} wz {f(s['wz'])} h {f(s['h'], 3)} t {f(s['t'], 1)}"
                              f" reached {f(s['reached'])} eff {f(s['eff'], 1)} acc {f(s['acc'], 0)}"
                              f" tq {100 * s['tq']:.0f}% r {f(s['radius'])} tilt {s['tilt']:.1f}"
                              f" slip {f(s.get('slip'))} land {f(s.get('land'), 0)}")
    for nm in names[1:]:
        bad = [c for c in res[nm] if worse(res[names[0]][c], res[nm][c])]
        print(f"\n{nm} vs {names[0]}: {len(bad)} case(s) worse" + (": " + ", ".join(bad) if bad else ""))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
