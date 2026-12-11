"""Short trial of the antagonist policies and their weight merges on the
walk (translation) gate (José, 2026-12-07: "elegir la mejor stand, y buscar las de
walk como hicimos antes"). Same recipe as stand_tiles_trial.py: singles,
50/50 merges of every walk policy with every other candidate, and a few
weighted ones; each is scored by walk_eval.py.

usage:
  python legged_gym/scripts/walk_trial.py [--k 8] [--out logs/walk_trial.json]
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = "policies/g1edu_antagonist_"
SINGLES = ["walk_v1", "walk_v0", "stand_v5", "stand_v4", "stand_v3"]
WALK = ["walk_v1", "walk_v0"]
MERGES = ([((a, 0.5), (b, 0.5)) for a, b in itertools.combinations(SINGLES, 2) if a in WALK]
          + [(("walk_v1", 0.7), ("stand_v5", 0.3)), (("walk_v1", 0.3), ("stand_v5", 0.7)),
             (("walk_v1", 1 / 3), ("walk_v0", 1 / 3), ("stand_v5", 1 / 3))])


def merge(parts, out):
    sds = [(torch.load(f"{P}{n}/train_checkpoint.pt", map_location="cpu", weights_only=False), w) for n, w in parts]
    base = sds[0][0]
    base["actor_state_dict"] = {k: sum(sd["actor_state_dict"][k].float() * w for sd, w in sds)
                                for k in base["actor_state_dict"]}
    torch.save(base, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="logs/walk_trial.json")
    a = ap.parse_args()
    os.chdir(REPO)
    work = "logs/walk_trial"
    os.makedirs(work, exist_ok=True)
    cands = [(n, f"{P}{n}/train_checkpoint.pt") for n in SINGLES]
    for m in MERGES:
        name = "+".join(f"{n}" if abs(w - 1 / len(m)) < 1e-6 else f"{n}*{w:.1f}" for n, w in m)
        path = f"{work}/{name}.pt"
        merge(m, path)
        cands.append((name, path))
    results = []
    for name, ck in cands:
        out = f"{work}/{name}.json"
        subprocess.run([sys.executable, "legged_gym/scripts/walk_eval.py", "--checkpoint", ck, "--k", str(a.k),
                        "--threads", str(a.threads), "--out", out],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        r = json.load(open(out))
        r["name"] = name
        results.append(r)
        print(f"{name:36s} score {r['score']:.3f}  arrive {r['arrive_rate']:.2f}  final {r['final_m']:.2f}  "
              f"t {r['t_arrive_s']:.1f}  turn {r['turn_deg']:.0f}  falls {r['fall_rate']:.2f}  "
              f"slip {r['foot_slip_m']:.2f}  t80 {r['t_over_80_s']:.2f}  peak {r['peak_torque']:.2f}  "
              f"fing {r['finger_dev']:.2f}", flush=True)
        json.dump(sorted(results, key=lambda x: x["score"]), open(a.out, "w"), indent=1)
    best = min(results, key=lambda x: x["score"])
    print(f"WINNER {best['name']} score {best['score']}", flush=True)


if __name__ == "__main__":
    main()
