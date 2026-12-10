"""Short trial of the antagonist policies, and weight merges of them, on the
moving-tile floor (José, 2026-12-06: "probar en un ensayo corto las policies
actuales, y cruzadas, combinándolas con el merge; de esa mezcla hacemos la
ganadora de estabilidad").

Every candidate goes through stand_eval.py's gate with --stage stand_tiles
(the stand stage's pushes on tiles that change twice per iteration). A
merge is the weighted average of the actors' weights -- the same thing
`rugiar fuse --method weighted_average` writes -- kept in a scratch folder
until one wins; only then is it installed with `rugiar fuse`.

usage:
  python legged_gym/scripts/stand_tiles_trial.py [--n 32] [--out logs/stand_tiles_trial.json]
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
SINGLES = ["stand_v3", "stand_v2", "stand_v1", "walk_v1", "walk_v0", "v0"]
STAND = ["stand_v3", "stand_v2", "stand_v1"]
# Merges: every stand policy with every other policy 50/50, and the three stands together.
MERGES = ([(a, b) for a, b in itertools.combinations(SINGLES, 2) if a in STAND]
          + [tuple(STAND)])


def merge(names, out):
    sds = [torch.load(f"{P}{n}/train_checkpoint.pt", map_location="cpu", weights_only=False) for n in names]
    base = sds[0]
    for key in ("actor_state_dict",):
        base[key] = {k: sum(sd[key][k].float() for sd in sds) / len(sds) for k in base[key]}
    torch.save(base, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", default="logs/stand_tiles_trial.json")
    a = ap.parse_args()
    os.chdir(REPO)
    work = "logs/stand_tiles_trial"
    os.makedirs(work, exist_ok=True)
    cands = [(n, f"{P}{n}/train_checkpoint.pt") for n in SINGLES]
    for m in MERGES:
        name = "+".join(m)
        path = f"{work}/{name}.pt"
        merge(m, path)
        cands.append((name, path))
    results = []
    for name, ck in cands:
        out = f"{work}/{name}.json"
        subprocess.run([sys.executable, "legged_gym/scripts/stand_eval.py", "--checkpoint", ck, "--n", str(a.n),
                        "--threads", str(a.threads), "--stage", "stand_tiles", "--out", out],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        r = json.load(open(out))
        r["name"] = name
        results.append(r)
        print(f"{name:32s} score {r['score']:.3f}  falls {r['fall_rate']:.2f}  drift {r['drift_m']:.2f}  "
              f"slip {r['foot_slip_m']:.2f}  t80 {r['t_over_80_s']:.2f}  leg {r['leg_dev_rad']:.2f}  "
              f"fing {r['finger_dev']:.2f}  impact {r['impact_Ns']:.1f}", flush=True)
        json.dump(sorted(results, key=lambda x: x["score"]), open(a.out, "w"), indent=1)
    best = min(results, key=lambda x: x["score"])
    print(f"WINNER {best['name']} score {best['score']}", flush=True)


if __name__ == "__main__":
    main()
