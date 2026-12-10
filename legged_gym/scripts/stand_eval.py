"""Headless gate for the curriculum's first stage
(Rugiar-G1Edu-Antagonist, stage stand, José 2026-12-06): stand on the spot and
take pushes cleanly.

N envs, 10 s, the stand stage's training env (its pushes at full strength, friction
and mass randomisation), deterministic policy, fixed seed so every
checkpoint compared gets the same pushes. Per env (QualityMeter samples
every physics substep):

  falls            fell over (also scores the rest as failed)
  drift_m          distance from where it stood at the end
  foot_slip_m      feet sliding on the ground (push corrections must step, not skate)
  t_over_80_s      time with any motor above 80 % of its torque limit
  leg_dev_rad      mean |q - home| over legs and waist (no big recovery motions)
  finger_dev       mean |finger angle| from mid-range, in half-ranges
  peak_torque      worst |tau| / limit

score (lower is better) =
  2 x fall rate + drift_m + foot_slip_m + 0.5 x t_over_80_s + leg_dev_rad + 0.3 x finger_dev

usage:
  python legged_gym/scripts/stand_eval.py --checkpoint policies/X/train_checkpoint.pt [--out res.json]
      [--stage stand|stand_tiles]   # stand_tiles: same gate on the moving-tile floor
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

TASK = "Rugiar-G1Edu-Antagonist"


def evaluate(checkpoint: str, n: int = 48, seconds: float = 10.0, threads: int = 4, seed: int = 0,
             stage: str = "stand") -> dict:
    from quality_metrics import QualityMeter

    from mjlab_tasks.antagonist import mdp
    from mjlab_tasks.antagonist.graft_policy import build

    torch.manual_seed(seed)
    env, wrapped, runner = build(n, "cpu", threads, TASK, stage=stage)
    push = env.event_manager.get_term_cfg("push_robot")
    if "ramp_steps" in push.params:
        push.params["ramp_steps"] = 0  # the gate always pushes at full strength
    torch.manual_seed(seed)
    sd = torch.load(checkpoint, map_location="cpu", weights_only=False)
    runner.alg.actor.load_state_dict(sd["actor_state_dict"])
    mlp = runner.alg.actor.mlp
    rob = env.scene["robot"]
    term = env.action_manager.get_term(mdp.ACTION_TERM)
    legs = term.joint_ids[mdp._joint_cols(env, mdp.LEG_WAIST_KEYS)]
    fingers = mdp._joint_cols(env, mdp.FINGER_KEYS)
    qm = QualityMeter(env)
    env.reset()
    obs = wrapped.get_observations()
    start = rob.data.root_link_pos_w[:, :2].clone()
    fell = torch.zeros(n, dtype=torch.bool)
    leg_dev = torch.zeros(n)
    fin_dev = torch.zeros(n)
    qm.set_active(torch.ones(n, dtype=torch.bool))
    steps = int(seconds / env.step_dt)
    for _ in range(steps):
        with torch.no_grad():
            obs, _, dones, ex = wrapped.step(mlp(obs["actor"]))
        to = ex.get("time_outs", torch.zeros_like(dones))
        fell |= dones.bool() & ~to.bool()
        qm.set_active(~fell)
        d = rob.data.joint_pos[:, legs] - rob.data.default_joint_pos[:, legs]
        leg_dev += d.abs().mean(-1) / steps
        fin_dev += mdp.joint_pos_normalized(env)[:, fingers].abs().mean(-1) / steps
    drift = (rob.data.root_link_pos_w[:, :2] - start).norm(dim=-1)
    ok = ~fell
    q = [qm.results(i, 1.0) for i in range(n)]

    def mean_ok(v):
        v = torch.as_tensor(v, dtype=torch.float32)
        return float(v[ok].mean()) if ok.any() else float("nan")

    m = {
        "fall_rate": round(float(fell.float().mean()), 3),
        "drift_m": round(mean_ok(drift), 3),
        "foot_slip_m": round(mean_ok([x["foot_slip_m"] for x in q]), 3),
        "t_over_80_s": round(mean_ok([x["time_above_80pct_s"] for x in q]), 3),
        "peak_torque": round(mean_ok([x["peak_torque_ratio"] for x in q]), 3),
        "leg_dev_rad": round(mean_ok(leg_dev), 4),
        "finger_dev": round(mean_ok(fin_dev), 3),
        "impact_Ns": round(mean_ok([x["impact_excess_Ns"] for x in q]), 2),
    }
    vals = {k: (v if v == v else 1.0) for k, v in m.items()}  # nan (all fell) -> 1
    score = (2 * vals["fall_rate"] + vals["drift_m"] + vals["foot_slip_m"] + 0.5 * vals["t_over_80_s"]
             + vals["leg_dev_rad"] + 0.3 * vals["finger_dev"])
    return {"checkpoint": checkpoint, "score": round(score, 4), **m}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=None)
    ap.add_argument("--stage", default="stand",
                    help="training env to gate on: stand (flat floor) or stand_tiles (moving tiles)")
    a = ap.parse_args()
    os.chdir(REPO)
    r = evaluate(a.checkpoint, a.n, threads=a.threads, stage=a.stage)
    print(json.dumps(r, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(r, f, indent=1)
