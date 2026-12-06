"""Overnight training chain for the antagonist family's curriculum stages
(--stage stand: stand still and take pushes; --stage walk: the cursor)
(José, 2026-12-06: "avanza ... los entrenamientos llevan tiempo").

Short RL blocks on the Mac (native MuJoCo on the CPU, policy on the Apple
GPU), each continuing the current head, each gated by walk_cursor_eval.py
(does the robot go where the cursor says, without falling or turning):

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
    "walk": ("legged_gym/scripts/walk_cursor_eval.py", "g1edu_antagonist_walk"),
    "stand": ("legged_gym/scripts/stand_eval.py", "g1edu_antagonist_stand"),
}
CHAIN = GATE = PREFIX = None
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


def evaluate(ckpt: Path, out: Path) -> dict:
    subprocess.run([PY, GATE, "--checkpoint", str(ckpt), "--out", str(out)],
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
    ap.add_argument("--kaggle_sync", action="store_true",
                    help="on each accept, write kaggle/<stage>_chain_base.txt, commit the new policy and "
                         "push the branch, so a queued Kaggle kernel starts from the chain head")
    a = ap.parse_args()
    global CHAIN, GATE, PREFIX
    GATE, PREFIX = STAGES[a.stage]
    CHAIN = REPO / "policies" / f"{PREFIX}_chain"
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
              "blocks": [], "fresh_critic": True}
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
        cmd = [PY, "legged_gym/scripts/mjlab_train.py", "--task", TASK, "--stage", a.stage, "--name", name,
               "--num_envs", str(a.num_envs), "--native_physics", "--native_threads", str(a.threads),
               "--policy_device", "mps", "--max_minutes", str(a.minutes), "--seed", str(st["seed"]),
               "--from_checkpoint", st["head"], "--learning_rate", str(a.lr),
               "--result_path", str(res), "--progress_path", str(prog)]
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
        better = ev["score"] < st["head_eval"]["score"]
        detail = ", ".join(f"{k} {ev[k]}" for k in ("mean_error_m", "fall_rate", "mean_yaw_deg", "drift_m",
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
