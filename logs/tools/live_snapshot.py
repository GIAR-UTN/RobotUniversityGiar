"""Watch a policy being made (José, 2026-12-10: "que parcialmente se haga una policy checkpoint de
lo que se está fabricando, y vemos en la pantalla como va mejorando").

Every --every iterations of the newest run whose name starts with --prefix, the latest model_N.pt
becomes a policy in the control web, `<run>_it<N>` (exported to ONNX, with the curves so far),
and the web is refreshed; the run's live_run file names the newest cut ("snapshot"), so its card in
the web can show it (👁 ver en vivo: the web itself follows each new cut, through request_switch).
--follow does the same from here, for when no browser is watching.

It must never slow the training down (José, 2026-12-11): the cuts run at the lowest CPU priority,
and they are spaced so the time spent cutting stays under --budget of the wall clock (a cut costs
~9 s of one core: export to ONNX + curves; with a checkpoint every ~2.5 min that is ~6%, so the
default budget spaces them to every ~3 min). The card's monitor switch writes "monitor": false in
the live_run file: then no cuts at all, the training goes on; switched on again, the next cut is
the newest checkpoint.
Only the last --keep snapshots stay (never the active one or a pending switch); older ones are
deleted through ControlService.delete_policy, then their folders here.

  python3 logs/tools/live_snapshot.py --prefix pvt2 [--every 25] [--keep 3] [--follow]

Runs until the ladder (portions.py) is gone and no model is newer than the last snapshot.
"""
import argparse
import asyncio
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
sys.path.insert(0, os.path.join(REPO, "logs/tools"))
from live_run import update as live  # noqa: E402

PY = "../RobotUniversityGiar/.venv-mjlab/bin/python"
ENV = {**os.environ, "SIMULATOR": "mjlab", "PYTHONPATH": ""}
RUNS = "logs/rsl_rl/rugiar_g1_edu_antagonist"
HANDS = os.path.abspath("../RobotUniversityGiar-hands/policies")
WS = "ws://localhost:9017/ws"

ap = argparse.ArgumentParser()
ap.add_argument("--prefix", required=True, help="runs named <prefix>_... (portions.py --prefix)")
ap.add_argument("--every", type=int, default=25, help="iterations between snapshots")
ap.add_argument("--keep", type=int, default=3)
ap.add_argument("--follow", action="store_true", help="switch to each new snapshot while the previous one runs")
ap.add_argument("--poll", type=float, default=20.0)
ap.add_argument("--stage", default="point_volume")
ap.add_argument("--ladder_pid", type=int, default=None, help="the portions.py to outlive (else any portions.py)")
ap.add_argument("--budget", type=float, default=0.05, help="most of the wall clock spent cutting")
a = ap.parse_args()


START = time.time()  # runs of an earlier ladder with the same prefix are not ours
os.nice(19)  # the training always comes first; export/curves inherit this


def monitor_on(run):
    try:
        return bool(json.load(open(os.path.expanduser(f"~/.rugiar/live_runs/{run}.json"))).get("monitor", True))
    except (OSError, ValueError):
        return True


def ladder_alive():
    if a.ladder_pid:
        try:
            os.kill(a.ladder_pid, 0)
            return True
        except OSError:
            return False
    # -a: macOS pgrep leaves out its own ancestors, and the ladder may be ours
    return subprocess.run(["pgrep", "-af", "portions.py"], capture_output=True).returncode == 0


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


async def _calls(*calls):
    import websockets
    out = []
    async with websockets.connect(WS, max_size=None) as w:
        for i, (m, p) in enumerate(calls, 1):
            await w.send(json.dumps({"id": i, "method": m, "params": p}))
            while True:
                r = json.loads(await w.recv())
                if r.get("id") == i:
                    out.append(r)
                    break
    return out


def call(*calls):
    try:
        return asyncio.run(_calls(*calls))
    except Exception as e:  # noqa: BLE001 - the web may be restarting: try again next round
        log(f"web not reachable ({e})")
        return None


def newest_run():
    dirs = [d for d in glob.glob(f"{RUNS}/*_{a.prefix}_*") if os.path.isdir(d) and os.path.getmtime(d) > START - 600]
    return max(dirs, key=os.path.getmtime) if dirs else None


def latest_model(d):
    """The newest model_N.pt that is no longer being written."""
    ms = []
    for f in glob.glob(f"{d}/model_*.pt"):
        n = int(re.findall(r"model_(\d+)\.pt$", f)[0])
        if time.time() - os.path.getmtime(f) > 5:
            ms.append((n, f))
    return max(ms) if ms else (None, None)


def snapshot(run, n, ckpt):
    name = f"{run}_it{n}"
    p = f"policies/{name}"
    os.makedirs(p, exist_ok=True)
    shutil.copy(ckpt, f"{p}/train_checkpoint.pt")
    subprocess.run([PY, "logs/tools/export.py", p, a.stage], env=ENV, check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    json.dump({"task": "Rugiar-G1Edu-Antagonist", "stage": a.stage, "simulator": "mjlab",
               "category": "g1edu-mjlab-antagonist", "base_policy": run,
               "trained_via": f"SNAPSHOT of the running {run} at iteration {n} ({ckpt}); "
                              f"not examined -- logs/tools/live_snapshot.py"}, open(f"{p}/meta.json", "w"), indent=1)
    rlog = f"logs/point_volume/{run}.log"
    if os.path.exists(rlog):
        subprocess.run([PY, "logs/tools/curves.py", p, rlog], env=ENV, check=False, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    link = os.path.join(HANDS, name)
    if not os.path.lexists(link):
        os.symlink(os.path.abspath(p), link)
    return name


def drop(name):
    """Out of the web (ControlService.delete_policy), then its folder and link here."""
    r = call(("delete_policy", {"name": name}))
    if r is None or "error" in r[0]:
        return False
    link = os.path.join(HANDS, name)
    if os.path.islink(link):
        os.unlink(link)
    shutil.rmtree(f"policies/{name}", ignore_errors=True)
    return True


snaps, last_n, run_dir = [], None, None
cost_s, last_cut, was_on = 9.0, 0.0, True
while True:
    d = newest_run()
    if d and d != run_dir:
        run_dir, last_n = d, None
        log(f"watching {d}")
    n, ckpt = latest_model(run_dir) if run_dir else (None, None)
    run = re.sub(r"^\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d_", "", os.path.basename(run_dir)) if run_dir else None
    on = monitor_on(run) if run else True
    if on != was_on:
        log(f"monitor {'on' if on else 'off'} for {run}")
        if run:
            live(run, note="monitor on: next cut soon" if on else "monitor off: training goes on, no cuts")
        if on:
            last_n = None  # back on: cut the newest checkpoint right away
        was_on = on
    spaced = time.time() - last_cut >= cost_s / a.budget
    if on and n is not None and (last_n is None or (n >= last_n + a.every and spaced)):
        t0 = time.time()
        try:
            name = snapshot(run, n, ckpt)
        except subprocess.CalledProcessError as e:
            log(f"export failed for {ckpt}: {e}")
            time.sleep(a.poll)
            continue
        last_n, last_cut = n, time.time()
        cost_s = 0.5 * cost_s + 0.5 * (last_cut - t0)
        st = call(("refresh_local_policies", {}), ("status", {}))
        active = st[1]["result"].get("active") if st else None
        pending = st[1]["result"].get("pending") if st else None
        log(f"snapshot {name} in the web ({last_cut - t0:.1f} s; active: {active})")
        live(run, snapshot=name, snapshot_iter=n, snapshot_at=last_cut, snapshot_cost_s=round(cost_s, 1),
             note=f"latest cut: {name}")
        if a.follow and snaps and active == snaps[-1]:
            r = call(("request_switch", {"name": name}))
            log(f"follow: switch {snaps[-1]} -> {name}: {r[0].get('result', r[0].get('error')) if r else 'no web'}")
            active = name
        snaps.append(name)
        for old in snaps[:-a.keep]:
            if old in (active, pending):
                continue
            if drop(old):
                snaps.remove(old)
                log(f"dropped {old}")
    ladder = ladder_alive()
    if not ladder:
        if not on or n is None or n < (last_n or 0) + a.every:
            log("ladder gone, nothing newer: done")
            break
        last_cut = 0.0  # the run ended: cut its last checkpoint without waiting for the spacing
    time.sleep(a.poll)
