"""Overnight training chain for the antagonist family's curriculum stages
(--stage stand: stand still and take pushes; --stage walk: translation to a point)
(José, 2026-12-06: "avanza ... los entrenamientos llevan tiempo").

Short RL blocks on the Mac (native MuJoCo on the CPU, policy on the Apple
GPU), each continuing the current head, each gated by the stage's gate script (STAGES):

  * a block whose score beats the head's becomes policies/g1edu_antagonist_walk_v<k>/
    (checkpoint.onnx, train_checkpoint.pt, meta.json with the gate report and
    the training curves) and the new head;
  * a rejected block is retried from the head with another seed.

The first block starts from the graft (fresh critic): it gets a critic
warm-up with the actor frozen. Learning rate 1e-4 (1e-3 on fresh Adam
wrecked a converged policy before).

State: policies/g1edu_antagonist_walk_chain/chain.json. Stop: create a file
named STOP in that folder (the current block finishes first).

usage:
  python legged_gym/scripts/walk_chain.py --base policies/g1edu_antagonist_walk_v0b [--minutes 20]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PY = sys.executable
# Curriculum stages of the ONE antagonist task: gate script, policy name prefix.
TASK = "Rugiar-G1Edu-Antagonist"
STAGES = {
    # Walk = TRANSLATION to a point 2-3 m away, no turning (José, 2026-12-07).
    "walk": ("legged_gym/scripts/walk_eval.py", "g1edu_antagonist_walk"),
    # The far (blue) band: turn to face the point and go there (José, 2026-12-07).
    "walk_far": ("legged_gym/scripts/walk_far_eval.py", "g1edu_antagonist_walk_far"),
    # Walk and point: on into the green zone, each hand to its own point (José, 2026-12-08).
    "walk_point": ("legged_gym/scripts/walk_point_eval.py", "g1edu_antagonist_walk_point"),
    # Points anywhere in the cylinder over the ellipse, 0-1 m high (José, 2026-12-09).
    "point_volume": ("legged_gym/scripts/walk_point_eval.py", "g1edu_antagonist_point_volume"),
    "stand": ("legged_gym/scripts/stand_eval.py", "g1edu_antagonist_stand"),
    # Stand on the moving-tile floor (mjlab_tasks/moving_tiles.py). Same
    # policy line as "stand" (accepts continue the stand_v<k> names), its
    # own chain folder, gated on the tiles AND guarded on the flat floor.
    "stand_tiles": ("legged_gym/scripts/stand_eval.py", "g1edu_antagonist_stand"),
}
# Extra gate arguments per stage.
# n=128: at the default 48 the gate's noise (~0.05) was as large as the
# gains it accepted -- v6/v7 "beat" v5 at n=48 and lost to it at n=128
# (tiles 1.443 v5, 1.486 v6, 1.521 v7; 2026-12-07).
GATE_ARGS = {"stand_tiles": ["--stage", "stand_tiles", "--n", "128", "--threads", "8"],
             "walk": ["--k", "16", "--threads", "8"], "walk_far": ["--k", "16", "--threads", "8"],
             "walk_point": ["--k", "64", "--threads", "8"],
             "point_volume": ["--stage", "point_volume", "--k", "32", "--threads", "8", "--seconds", "10",
                              "--zs", "0.1", "0.5", "0.9"]}
# Guards (José, 2026-12-06: "sin descuidar nada ... no nos olvidemos del
# torque, del resbalón, del pisotón"): a block that beats the head's score
# is still rejected if one of these got worse than the head's by more than
# GUARD_TOL, on the stage's own floor or, for stand_tiles, on the flat one.
GUARDS = {"stand_tiles": ("fall_rate", "foot_slip_m", "t_over_80_s", "impact_Ns", "peak_torque", "leg_dev_rad"),
          "walk": ("fall_rate", "slip_per_m", "jerk_per_m", "impact_per_m", "t_over_80_s", "peak_torque", "turn_deg"),
          # Per-metre terms are in the score only: a robot that starts to run and turn moves them all.
          "walk_far": ("fall_rate", "t_over_80_s", "peak_torque", "hands_dz_m"),
          # What walk_far already did must stay: it is in the score, falls and torque are guarded.
          "walk_point": ("fall_rate", "t_over_80_s", "peak_torque"),
          "point_volume": ("fall_rate", "t_over_80_s", "peak_torque")}
GUARD_FLAT = {"stand_tiles": ["--stage", "stand", "--n", "128", "--threads", "8"]}
GUARD_TOL = 0.10
# Absolute slack on top of GUARD_TOL for metrics that sit near zero: 2 ms
# -> 6 ms over 80% torque in a 32-episode gate is noise, not a regression
# (b10/b11 were rejected for exactly that, 2026-12-07).
GUARD_ABS = {"t_over_80_s": 0.02, "fall_rate": 0.01, "hands_dz_m": 0.02}
CHAIN = GATE = PREFIX = STAGE = None
VIEWER_REPO = REPO.parent / "RobotUniversityGiar-hands"  # the live viewer runs from there


def env():
    return dict(os.environ, SIMULATOR="mjlab", PYTHONPATH="")


def free_pct():
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=30).stdout
        for line in out.splitlines():
            if "free percentage" in line:
                return int(line.rsplit(":", 1)[1].strip().rstrip("%"))
    except Exception:
        pass
    return 100


def evaluate(ckpt: Path, out: Path, extra: list | None = None) -> dict:
    args = GATE_ARGS.get(STAGE, []) if extra is None else extra
    subprocess.run([PY, GATE, "--checkpoint", str(ckpt), "--out", str(out), *args],
                   cwd=REPO, env=env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return json.loads(out.read_text())


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="policies/g1edu_antagonist_walk_v0b")
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--num_envs", type=int, default=512)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--blocks", type=int, default=0, help="0 = until STOP")
    ap.add_argument("--stage", default="walk", choices=sorted(STAGES))
    ap.add_argument("--version0", type=int, default=0,
                    help="a NEW chain's version counter starts here (the next accept is version0+1), "
                         "so a restarted stage line doesn't overwrite an older policy name")
    ap.add_argument("--entropy_coef", type=float, default=None,
                    help="PPO entropy bonus for every block (default: the task's own); 0 stops PPO from pushing the exploration std back up")
    ap.add_argument("--min_gain", type=float, default=0.0, help="score a block must gain over the head to be accepted (gate noise)")
    ap.add_argument("--trained_critic", action="store_true", help="the base checkpoint comes from RL: no critic warm-up")
    ap.add_argument("--anchor_coef", type=float, default=0.0, help="mjlab_train.py --anchor_coef: KL to the block's starting actor")
    ap.add_argument("--std_max", type=float, default=0.0,
                    help="clamp the head's exploration std (per action) to at most this before each block "
                         "(0 = off). A cap, not a factor: accepted heads keep their reduced std, so a factor "
                         "would shrink it again every block. PPO trains the "
                         "NOISY policy and the gate scores the deterministic one; at the antagonist's "
                         "std ~0.28 per muscle, stand_tiles blocks lost what the gate measures within "
                         "~40 iterations, at 0.4x they kept the recovery motions and 0.2x (~0.06) gave the "
                         "first non-degrading block (2026-12-07)")
    ap.add_argument("--kaggle_sync", action="store_true",
                    help="on each accept, write kaggle/<stage>_chain_base.txt, commit the new policy and "
                         "push the branch, so a queued Kaggle kernel starts from the chain head")
    a = ap.parse_args()
    global CHAIN, GATE, PREFIX, STAGE
    STAGE = a.stage
    GATE, PREFIX = STAGES[a.stage]
    CHAIN = REPO / "policies" / {"stand_tiles": f"{PREFIX}_tiles_chain"}.get(a.stage, f"{PREFIX}_chain")
    os.chdir(REPO)
    CHAIN.mkdir(parents=True, exist_ok=True)
    work = CHAIN / "work"
    work.mkdir(exist_ok=True)
    sf = CHAIN / "chain.json"
    if sf.exists():
        st = json.loads(sf.read_text())
    else:
        base = REPO / a.base
        log(f"evaluating the base {base.name}")
        st = {"head": str(base / "train_checkpoint.pt"), "head_name": base.name, "version": a.version0, "seed": 200,
              "blocks": [], "fresh_critic": not a.trained_critic}
        st["head_eval"] = evaluate(base / "train_checkpoint.pt", work / "base_eval.json")
        sf.write_text(json.dumps(st, indent=1))
    log(f"head {st['head_name']} score {st['head_eval']['score']}")

    n = 0
    while not (CHAIN / "STOP").exists() and (a.blocks == 0 or n < a.blocks):
        n += 1
        while free_pct() < 15:
            log("waiting for memory")
            time.sleep(60)
        st["seed"] += 1
        name = f"{a.stage}_b{len(st['blocks']) + 1}"
        res, prog, blog = work / f"{name}_result.json", work / f"{name}_progress.json", work / f"{name}.log"
        start = st["head"]
        if a.std_max > 0:
            import torch
            sd = torch.load(st["head"], map_location="cpu", weights_only=False)
            key = "distribution.std_param"
            if key in sd.get("actor_state_dict", {}):
                sd["actor_state_dict"][key] = sd["actor_state_dict"][key].clamp(max=a.std_max)
            start = str(work / f"{name}_start.pt")
            torch.save(sd, start)
        cmd = [PY, "legged_gym/scripts/mjlab_train.py", "--task", TASK, "--stage", a.stage, "--name", name,
               "--num_envs", str(a.num_envs), "--native_physics", "--native_threads", str(a.threads),
               "--policy_device", "mps", "--max_minutes", str(a.minutes), "--seed", str(st["seed"]),
               "--from_checkpoint", start, "--learning_rate", str(a.lr),
               "--result_path", str(res), "--progress_path", str(prog)]
        if a.entropy_coef is not None:
            cmd += ["--entropy_coef", str(a.entropy_coef)]
        if a.anchor_coef > 0:
            cmd += ["--anchor_coef", str(a.anchor_coef)]
        if st.get("fresh_critic"):
            cmd += ["--critic_warmup", "60"]
        log(f"{name}: training {a.minutes} min from {st['head_name']} (seed {st['seed']})")
        with open(blog, "w") as f:
            p = subprocess.Popen(cmd, cwd=REPO, env=env(), stdout=f, stderr=subprocess.STDOUT)
            while p.poll() is None:
                time.sleep(15)
                if free_pct() < 8:
                    p.kill()
                    p.wait()
            rc = p.returncode
        if rc != 0 or not res.exists():
            log(f"{name}: training failed (rc {rc}), see {blog}")
            st["blocks"].append({"name": name, "ok": False, "why": f"rc {rc}"})
            sf.write_text(json.dumps(st, indent=1))
            time.sleep(30)
            continue
        r = json.loads(res.read_text())
        ev = evaluate(Path(r["train_checkpoint_path"]), work / f"{name}_eval.json")
        # The gate is noisy (pushes, DR): re-score the head now, same seed,
        # so both are judged on the same draws.
        st["head_eval"] = evaluate(Path(st["head"]), work / f"{name}_head_eval.json")
        better = ev["score"] < st["head_eval"]["score"] - a.min_gain
        worse = []
        if better and a.stage in GUARDS:
            def regress(new, old, tag):
                for k in GUARDS[a.stage]:
                    if new[k] > old[k] * (1 + GUARD_TOL) + GUARD_ABS.get(k, 1e-3):
                        worse.append(f"{tag}{k} {old[k]}->{new[k]}")
            regress(ev, st["head_eval"], "")
            if a.stage in GUARD_FLAT:
                fe = evaluate(Path(r["train_checkpoint_path"]), work / f"{name}_flat_eval.json", GUARD_FLAT[a.stage])
                fh = evaluate(Path(st["head"]), work / f"{name}_head_flat_eval.json", GUARD_FLAT[a.stage])
                if fe["score"] > fh["score"] * (1 + GUARD_TOL):
                    worse.append(f"flat score {fh['score']}->{fe['score']}")
                regress(fe, fh, "flat ")
                ev["flat"] = fe
            if worse:
                better = False
                log(f"{name}: guard: " + "; ".join(worse))
        detail = ", ".join(f"{k} {ev[k]}" for k in ("hand_m", "hand_10cm", "aim_deg", "step_rate", "rest_joint", "face_deg", "run_m_s", "speed", "spot_left_m", "hands_dz_m", "arrive_rate", "final_m", "t_arrive_s", "turn_deg", "slip_per_m", "jerk_per_m", "impact_per_m", "peak_torque", "mean_error_m", "fall_rate", "mean_yaw_deg", "drift_m",
                                                     "foot_slip_m", "leg_dev_rad", "finger_dev", "t_over_80_s") if k in ev)
        log(f"{name}: score {ev['score']} ({detail}) vs head {st['head_eval']['score']} -> {'ACCEPT' if better else 'reject'}")
        rec = {"name": name, "ok": better, "eval": ev, "train_checkpoint": r["train_checkpoint_path"],
               "iterations": r.get("iterations_done")}
        st["blocks"].append(rec)
        if better:
            st["version"] += 1
            dst = REPO / "policies" / f"{PREFIX}_v{st['version']}"
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy(r["policy_path"], dst / "checkpoint.onnx")
            shutil.copy(r["train_checkpoint_path"], dst / "train_checkpoint.pt")
            meta = {"task": TASK, "stage": a.stage, "simulator": "mjlab", "category": "g1edu-mjlab-antagonist",
                    "base_policy": st["head_name"], "trained_via": f"walk_chain.py --stage {a.stage} (RL block, {os.path.basename(GATE)} gate)",
                    "gate": ev, "previous_score": st["head_eval"]["score"], "block": name}
            (dst / "meta.json").write_text(json.dumps(meta, indent=1))
            # training curves for the viewer's policy dock (hands worktree's helper)
            subprocess.run([PY, "-c", "import sys; sys.path.append(sys.argv[1]); "
                            "from legged_gym.control.training import attach_training_log as f; f(sys.argv[2], sys.argv[3])",
                            str(VIEWER_REPO), str(dst), str(blog)], cwd="/", env=env())
            link = VIEWER_REPO / "policies" / dst.name
            if not link.exists():
                link.symlink_to(dst)
            st.update(head=str(dst / "train_checkpoint.pt"), head_name=dst.name, head_eval=ev, fresh_critic=False)
            log(f"installed {dst.name}")
            if a.kaggle_sync:
                txt = REPO / "kaggle" / f"{a.stage}_chain_base.txt"
                txt.write_text(f"policies/{dst.name}/train_checkpoint.pt\n")
                for cmd in (["git", "add", str(dst), str(txt)],
                            ["git", "commit", "-q", "-m", f"Chain head {dst.name} (score {ev['score']})"],
                            ["git", "push", "-q", "giar", "HEAD"]):
                    rc = subprocess.run(cmd, cwd=REPO).returncode
                    if rc:
                        log(f"kaggle sync: {' '.join(cmd[:2])} failed (rc {rc})")
                        break
                else:
                    log(f"kaggle sync: pushed {dst.name} as the Kaggle base")
        sf.write_text(json.dumps(st, indent=1))
    log("chain stopped")


if __name__ == "__main__":
    main()
