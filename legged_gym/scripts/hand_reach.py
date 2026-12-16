"""How far do the G1-EDU's palms reach? Statistics behind the banded ellipse
of the two-stick control (mjlab_tasks/antagonist/reach_zones.py).

Samples joint angles uniformly within their limits, discards self-collisions
and records both palm centres in the pelvis heading frame (x ahead, y left,
z up from the pelvis). Purely kinematic: no balance, no torque limits, and the
uniform joint distribution is a choice, so the sigmas depend on it.

    SIMULATOR=mjlab python legged_gym/scripts/hand_reach.py [--n 60000] [--out logs/hand_reach.json]

Pose sets:
  arms    only the 14 arm joints move, waist at zero
  waist   arms + waist (yaw limited to +-WAIST_YAW: turning the torso right
          round is turning, not reaching)
  stoop   arms + waist + pelvis pitched forward 0..0.5 rad (crouched, leaning)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))  # append: the repo has its own rsl_rl
os.environ.setdefault("SIMULATOR", "mjlab")

from mjlab_tasks.antagonist.sensors import get_spec  # noqa: E402
from mjlab_tasks.antagonist.target_command import PALM_BODIES, PALM_OFFSET  # noqa: E402

WAIST_YAW = 0.6


def sample(model, mode: str, n: int, rng) -> np.ndarray:
    """Collision-free palm positions [n, 2, 3] (left, right)."""
    d = mujoco.MjData(model)
    names = [model.joint(j).name for j in range(model.njnt)]
    arm = [j for j, s in enumerate(names) if any(k in s for k in ("shoulder", "elbow", "wrist"))]
    waist = [j for j, s in enumerate(names) if s.startswith("waist")]
    assert len(arm) == 14 and len(waist) == 3, (arm, waist)
    moved = arm + (waist if mode != "arms" else [])
    lo, hi = model.jnt_range[moved].T.copy()
    for k, j in enumerate(moved):
        if names[j] == "waist_yaw_joint":
            lo[k], hi[k] = -WAIST_YAW, WAIST_YAW
    adr = model.jnt_qposadr[moved]
    palms = [model.body(b).id for b in PALM_BODIES]
    off = np.array(PALM_OFFSET)

    def contacts():
        return {tuple(sorted((int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2]))))
                for c in d.contact[:d.ncon] if c.dist < -0.002}

    def pose(q, pitch):
        d.qpos[:] = model.qpos0
        d.qpos[:3] = (0, 0, 5)
        d.qpos[3:7] = (np.cos(pitch / 2), 0, np.sin(pitch / 2), 0)
        d.qpos[adr] = q
        mujoco.mj_kinematics(model, d)
        mujoco.mj_comPos(model, d)
        mujoco.mj_collision(model, d)

    pose(np.zeros(len(moved)), 0.0)
    ignore = contacts()  # bodies that overlap in the neutral pose already
    out, tried = [], 0
    while len(out) < n:
        tried += 1
        pose(rng.uniform(lo, hi), rng.uniform(0, 0.5) if mode == "stoop" else 0.0)
        if contacts() - ignore:
            continue
        out.append([d.xpos[b] + d.xmat[b].reshape(3, 3) @ off - d.qpos[:3] for b in palms])
    print(f"{mode}: kept {n}/{tried} poses ({100 * n / tried:.0f} % collision-free)")
    return np.array(out)


def describe(p: np.ndarray) -> dict:
    """Statistics of the floor projection; hands pooled, mirrored, symmetric."""
    r: dict = {}
    for h, side in enumerate(("left", "right")):
        r[side] = {"mean": p[:, h].mean(0).round(3).tolist(), "std": p[:, h].std(0).round(3).tolist()}
    xy = p[..., :2].reshape(-1, 2)
    for name, ang in (("ahead", 0), ("left", 90), ("behind", 180), ("right", -90)):
        a = np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))
        sel = np.abs((a - ang + 180) % 360 - 180) < 10
        rad = np.linalg.norm(xy[sel], axis=1)
        r[f"radius_{name}"] = {"share": round(float(sel.mean()), 3),
                               **{f"p{q}": round(float(np.percentile(rad, q)), 3) for q in (1, 5, 50, 95, 99, 100)}}
    s = np.sqrt((xy ** 2).mean(0))  # symmetric: second moment about the pelvis
    rho = np.linalg.norm(xy / s, axis=1)
    r["axis_ratio_x_over_y"] = round(float(s[0] / s[1]), 3)
    r["rms_xy"] = s.round(3).tolist()
    r["rho_mean_std"] = [round(float(rho.mean()), 3), round(float(rho.std()), 3)]
    r["ellipses"] = {}
    for k in (-2, -1.5, -1, 0, 1, 1.5, 2, 3):
        e = max(rho.mean() + k * rho.std(), 0)
        r["ellipses"][f"{k:+g}sd"] = {"semi_x": round(float(e * s[0]), 3), "semi_y": round(float(e * s[1]), 3),
                                      "inside": round(float((rho <= e).mean()), 4)}
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="logs/hand_reach.json")
    ap.add_argument("--points", help="also save the raw palm positions (.npz)")
    a = ap.parse_args()
    model = get_spec().compile()
    rng = np.random.default_rng(a.seed)
    pts = {m: sample(model, m, a.n, rng) for m in ("arms", "waist", "stoop")}
    res = {m: describe(p) for m, p in pts.items()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    if a.points:
        np.savez_compressed(a.points, **{m: p.astype(np.float32) for m, p in pts.items()})
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
