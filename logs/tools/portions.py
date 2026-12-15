"""Stage point_volume a portion at a time (José, 2026-12-09: "de a porciones, de abajo, donde
está, hacia arriba; así busca suavemente las soluciones").

usage: python3 logs/tools/portions.py --base policies/<start> [--tops 0.4 0.6 0.8 1.0] [--minutes 100]

For each top height: ONE run of --minutes (never cut early) with the points from the floor up
to that top, from the best policy so far; then the exam at the floor, half the top and the
top, of the run's last checkpoint, two earlier ones and the policy it started from; the best
is installed with its curves as g1edu_antagonist_point_volume_v<k> and the next portion starts
from it. 40 % of each run's points are in the new slice, from the last top to this one. A portion whose run beats nothing is run once more with another seed before going up.
Every run's saw teeth go to logs/point_volume/<run>_teeth.txt. State: logs/point_volume/portions.json.
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(REPO)
PY = "../RobotUniversityGiar/.venv-mjlab/bin/python"
OUT = "logs/point_volume"
ENV = {**os.environ, "SIMULATOR": "mjlab", "PYTHONPATH": ""}
PREFIX = "g1edu_antagonist_point_volume"

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--tops", type=float, nargs="+", default=[0.4, 0.6, 0.8, 1.0])
ap.add_argument("--minutes", type=float, default=100)
ap.add_argument("--lr", default="2e-5")
ap.add_argument("--anchor", default="0.0005")
ap.add_argument("--k", default="32")
ap.add_argument("--iterations", type=int, default=None, help="train this many iterations instead of --minutes")
ap.add_argument("--order_fit", type=float, nargs=3, default=None, help="a b hold: orders last the settling time")
ap.add_argument("--prefix", default="pv", help="run names <prefix>_<top>cm_s<seed>")
ap.add_argument("--state", default="portions.json")
ap.add_argument("--extra", default="", help="more mjlab_train.py arguments, one string")
ap.add_argument("--resume", default=None, help="first portion: train on from this checkpoint (a stopped run's "
                "model_N.pt: actor, critic and Adam kept) instead of --base; the exam still compares with --base")
ap.add_argument("--resume_warmup", default="20", help="critic warm-up when resuming (the critic learned the old rules)")
ap.add_argument("--resume_log", default=None, help="the stopped run's log: its curves go before the new ones on install")
ap.add_argument("--top_first", type=float, default=None, help="skip the tops below this one (resuming mid-ladder)")
ap.add_argument("--z_min", type=float, default=0.0, help="lowest point (m): no floor points when > 0; the exam starts there")
ap.add_argument("--no_snapshots", action="store_true", help="no live cuts in the web (live_snapshot.py)")
a = ap.parse_args()
if not a.no_snapshots:
    # live cuts of each run in the web; the card's monitor switch turns them off and on
    subprocess.Popen([PY, "logs/tools/live_snapshot.py", "--prefix", a.prefix, "--ladder_pid", str(os.getpid())],
                     stdout=open(f"logs/point_volume/live_snapshot_{a.prefix}.log", "a"), stderr=subprocess.STDOUT,
                     start_new_session=True)
sys.path.insert(0, os.path.join(REPO, "logs/tools"))
from live_run import update as live  # noqa: E402  the web's External runs panel


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def exam(ckpts, top, out):
    low = max(0.1, a.z_min)
    zs = sorted({low, round((low + top) / 2, 2), top})
    subprocess.run(["nice", PY, "legged_gym/scripts/walk_point_eval.py", "--checkpoint", *ckpts, "--stage", "point_volume",
                    "--k", a.k, "--seconds", "10", "--threads", "8", "--zs", *map(str, zs), "--out", out],
                   env=ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    r = json.load(open(out))
    return r if isinstance(r, list) else [r]


def joined_log(old_log, new_log, out):
    """A resumed run's curves: the stopped run's log, then the new one with its iterations
    shifted to follow on, so the web draws one history (José, 2026-12-10)."""
    it = re.compile(r"Learning iteration (\d+)/(\d+)")
    old = open(old_log).read()
    last = max([int(m.group(1)) for m in it.finditer(old)] or [-1])
    new = it.sub(lambda m: f"Learning iteration {int(m.group(1)) + last + 1}/{int(m.group(2)) + last + 1}", open(new_log).read())
    open(out, "w").write(old + "\n[resumed here]\n" + new)
    return out


def install(ckpt, run_log, base_name, top, ev):
    k = 1 + max([int(x) for q in os.listdir("policies") for x in re.findall(rf"^{PREFIX}_v(\d+)$", q)] or [0])
    name = f"{PREFIX}_v{k}"
    p = f"policies/{name}"
    os.makedirs(p)
    shutil.copy(ckpt, f"{p}/train_checkpoint.pt")
    subprocess.run([PY, "logs/tools/export.py", p, "point_volume"], env=ENV, check=True, stdout=subprocess.DEVNULL)
    json.dump({"task": "Rugiar-G1Edu-Antagonist", "stage": "point_volume", "simulator": "mjlab",
               "category": "g1edu-mjlab-antagonist", "base_policy": base_name,
               "trained_via": f"local RL, stage point_volume, points 0-{top} m, from {base_name} ({ckpt})",
               "reward_scales": dict(re.findall(r"--reward_scale (\S+) (\S+)", a.extra)),  # weights other than the stage's
               "gate": {x: y for x, y in ev.items() if x != "cases"}}, open(f"{p}/meta.json", "w"), indent=1)
    subprocess.run([PY, "logs/tools/curves.py", p, run_log], env=ENV, check=False)
    hands = os.path.abspath("../RobotUniversityGiar-hands/policies/" + name)
    if not os.path.lexists(hands):
        os.symlink(os.path.abspath(p), hands)
    subprocess.run([PY, "logs/tools/rf.py"], env=ENV, check=False)
    return p


state_path = f"{OUT}/{a.state}"
state = json.load(open(state_path)) if os.path.exists(state_path) else {"done": []}
base = a.base
seed = 500
prev = 0.2  # where the start policy already is: walk_point trained 0-0.2 m
resumed = False
if a.top_first is not None:
    prev = max([t for t in a.tops if t < a.top_first] or [prev])
for top in [t for t in a.tops if a.top_first is None or t >= a.top_first]:
    for attempt in (1, 2):
        seed += 1
        while os.path.exists(f"{OUT}/{a.prefix}_{int(round(top * 100))}cm_s{seed}.log"):
            seed += 1  # an earlier launch's run: its log, cuts and place in the family tree stay its own
        run = f"{a.prefix}_{int(round(top * 100))}cm_s{seed}"
        start = f"{base}/train_checkpoint.pt"
        train_from, warmup = start, "60"
        if a.resume and not resumed:
            train_from, warmup, resumed = os.path.abspath(a.resume), a.resume_warmup, True
            log(f"{run}: resuming from {a.resume} (critic warm-up {warmup})")
            live(run, note=f"resumed from {a.resume}")
        budget = ["--max_iterations", str(a.iterations)] if a.iterations else ["--max_minutes", str(a.minutes)]
        fit = ["--order_fit", *map(str, a.order_fit)] if a.order_fit else []
        log(f"{run}: {budget}, order_fit {a.order_fit}, extra '{a.extra}', points {a.z_min}-{top} m, from {base}")
        live(run, policy_name=run, task="Rugiar-G1Edu-Antagonist", log_path=os.path.abspath(f"{OUT}/{run}.log"),
             base_policy=os.path.basename(base), phase="train", status="running", pid=os.getpid(),
             max_iterations=a.iterations, max_minutes=None if a.iterations else a.minutes,
             note=f"point_volume {a.z_min}-{top} m" + (f", orders a+b*d0+hold = {a.order_fit}" if a.order_fit else ""))
        rlog = f"{OUT}/{run}.log"
        with open(rlog, "w") as fh:
            subprocess.run(["nice", PY, "legged_gym/scripts/mjlab_train.py", "--task", "Rugiar-G1Edu-Antagonist",
                            "--stage", "point_volume", "--point_z_max", str(top), "--point_z_new", str(prev),
                            *(["--point_z_min", str(a.z_min)] if a.z_min > 0 else []), "--name", run, "--num_envs", "512",
                            "--native_physics", "--native_threads", "5", "--policy_device", "mps",
                            *budget, *fit, *a.extra.split(), "--seed", str(seed), "--from_checkpoint", os.path.abspath(train_from),
                            "--entropy_coef", "0", "--critic_warmup", warmup, "--learning_rate", a.lr, "--anchor_coef", a.anchor,
                            "--result_path", os.path.abspath(f"{OUT}/{run}.json")], env=ENV, stdout=fh, stderr=subprocess.STDOUT)
        teeth = subprocess.run(["python3", "logs/tools/sawtooth.py", rlog, "--skip", "60", "--w", "25"],
                               capture_output=True, text=True).stdout
        open(f"{OUT}/{run}_teeth.txt", "w").write(teeth)
        log(f"{run}: trained; saw teeth in {OUT}/{run}_teeth.txt")
        try:
            last = json.load(open(f"{OUT}/{run}.json"))["train_checkpoint_path"]
        except (OSError, KeyError, ValueError):
            log(f"{run}: training failed, see {rlog}")
            continue
        models = sorted(glob.glob(os.path.join(os.path.dirname(last), "model_*.pt")), key=lambda q: int(re.findall(r"\d+", os.path.basename(q))[0]))
        models = [m for m in models if int(re.findall(r"\d+", os.path.basename(m))[0]) > 60] or models
        picks = list(dict.fromkeys([models[len(models) // 2], models[(3 * len(models)) // 4], last]))
        live(run, phase="exam")
        ev = exam([start, *picks], top, f"{OUT}/{run}_exam.json")
        for e, c in zip(ev, ["start", *picks]):
            log(f"   {os.path.basename(c):22} score {e['score']:.3f}  hand {e['hand_m']:.3f} m  falls {e['fall_rate']:.3f}  "
                + "  ".join(f"z{z}:{v['score']:.2f}/{v['hand_m']:.2f}" for z, v in e["by_z"].items()))
        best = min(range(len(ev)), key=lambda i: ev[i]["score"])
        live(run, phase="done", status="done", finished_at=time.time(),
             note=f"exam: start {ev[0]['score']:.3f}, best {ev[best]['score']:.3f}" + (" (no gain)" if best == 0 else ""))
        if best == 0:
            log(f"{run}: nothing beat its start at 0-{top} m" + ("; once more, another seed" if attempt == 1 else "; going up anyway from the start"))
            if attempt == 1:
                continue
            break
        curves_log = joined_log(a.resume_log, rlog, f"{OUT}/{run}_joined.log") if (a.resume_log and train_from != start) else rlog
        base = install(picks[best - 1], curves_log, os.path.basename(base), top, ev[best])
        log(f"{run}: installed {base} (score {ev[best]['score']:.3f} vs start {ev[0]['score']:.3f})")
        state["done"].append({"top": top, "run": run, "policy": base, "score": ev[best]["score"], "start_score": ev[0]["score"]})
        json.dump(state, open(state_path, "w"), indent=1)
        break
    prev = top
log("portions done")
