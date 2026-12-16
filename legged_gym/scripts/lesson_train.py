"""The default way to teach a lesson: take a policy, train it some more on one stage, and leave the
result in the family tree as its child (the Training tab's TRAIN, for the lessons without a recipe
of their own such as portions.py).

One mjlab_train.py run on this machine (native MuJoCo on the CPU, the network on the Apple GPU),
announced to the web while it runs. There is NO exam: the child is local, says so in its note, and
replaces nothing. Only a run that ends falling much more than it began is not installed.

  python legged_gym/scripts/lesson_train.py \
      --task Rugiar-G1Edu-Antagonist --stage walk_far --lesson walk_far --prefix g1edu_antagonist \
      --base policies/<start> --iterations 200 [--reward_scale foot_slip -2 ...any mjlab_train flag]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO))
os.environ.setdefault("SIMULATOR", "mjlab")  # legged_gym will not import without it

MAC = ["--native_physics", "--native_threads", "5", "--policy_device", "mps"] if sys.platform == "darwin" else []
"""On a Mac: native MuJoCo on the CPU and the network on the Apple GPU. Elsewhere mjlab_train.py's own defaults."""

FALLS_MORE = 0.7
"""Not installed if its episodes end up shorter than this share of the length they started with."""


def live(run: str, **kv) -> None:
    """Tell the web about the run (same files as logs/tools/live_run.py)."""
    from legged_gym.control.training import LIVE_RUNS_DIR
    LIVE_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = LIVE_RUNS_DIR / f"{run}.json"
    d = json.loads(path.read_text()) if path.is_file() else {"id": run, "started_at": time.time()}
    d.update(kv)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1))
    tmp.replace(path)


def falls_more(series: list) -> str:
    """Why the run should not be installed, or "" (mean episode length, its end against its start)."""
    n = [p["episode_length"] for p in series if p.get("episode_length") is not None]
    k = max(1, len(n) // 10)
    if len(n) < 4:
        return ""
    a, b = sum(n[:k]) / k, sum(n[-k:]) / k
    return f"episodes went from {a:.0f} to {b:.0f} steps: it falls more than when it began" if b < FALLS_MORE * a else ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument("--trainer", default=".", help="another checkout to train in, whose mjlab_train.py knows the stage")
    ap.add_argument("--task", required=True)
    ap.add_argument("--stage", default="")
    ap.add_argument("--lesson", required=True, help="names the run and the child")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--base", required=True, help="folder of the policy it starts from")
    ap.add_argument("--iterations", type=int, default=200)
    ap.add_argument("--num_envs", type=int, default=512)
    a, extra = ap.parse_known_args()
    from legged_gym.control.training import attach_training_log

    trainer, base = (REPO / a.trainer).resolve(), Path(a.base).resolve()
    base_name, out = Path(a.base).name, trainer / "logs" / "lessons"
    out.mkdir(parents=True, exist_ok=True)
    seed = 700
    while (out / f"{a.lesson}_s{seed}.log").exists():
        seed += 1
    run = f"{a.lesson}_s{seed}"
    log, res = out / f"{run}.log", out / f"{run}.json"
    cmd = [sys.executable, "legged_gym/scripts/mjlab_train.py", "--task", a.task, *(["--stage", a.stage] if a.stage else []),
           "--name", run, "--num_envs", str(a.num_envs), *MAC,
           "--max_iterations", str(a.iterations), "--seed", str(seed), "--from_checkpoint", str(base / "train_checkpoint.pt"),
           "--result_path", str(res), *extra]
    print(time.strftime("%H:%M:%S"), "+", " ".join(cmd), flush=True)
    live(run, policy_name=run, task=a.task, log_path=str(log), base_policy=base_name, phase="train", status="running",
         pid=os.getpid(), max_iterations=a.iterations, note=f"lesson {a.lesson} from {base_name} {' '.join(extra)}".strip())
    env = {**os.environ, "SIMULATOR": "mjlab", "PYTHONPATH": "", "LEGGED_GYM_ROOT_DIR": str(trainer)}
    with open(log, "w") as fh:
        rc = subprocess.run(cmd, cwd=trainer, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    r = json.loads(res.read_text()) if rc == 0 and res.is_file() else {}
    if not r.get("train_checkpoint_path"):
        live(run, status="failed", phase="failed", finished_at=time.time(), error=f"exit {rc}, see {log}")
        print(f"{run}: training failed (exit {rc}), see {log}")
        return 1

    folder = out / f"{run}_policy"
    folder.mkdir()
    shutil.copy(r["train_checkpoint_path"], folder / "train_checkpoint.pt")
    shutil.copy(r["policy_path"], folder / "checkpoint.onnx")
    base_meta = json.loads((base / "meta.json").read_text())
    scales = dict(re.findall(r"--reward_scale (\S+) (\S+)", " ".join(extra)))
    (folder / "meta.json").write_text(json.dumps({
        "task": a.task, **({"stage": a.stage} if a.stage else {}), "simulator": "mjlab", "category": base_meta.get("category"),
        "created_at": time.time(), "base_policy": base_name, "iterations_done": r["iterations_done"], "reward_scales": scales,
        "trained_via": f"lesson_train.py, {a.lesson} from {base_name} ({r['train_checkpoint_path']})",
        "note": "Default training, no exam: compare it with the policy it came from before trusting it."}, indent=1))
    metrics = attach_training_log(folder, log) or {}
    why = falls_more(metrics.get("series") or [])
    if why:
        live(run, status="done", phase="done", finished_at=time.time(), note=f"not installed: {why}")
        print(f"{run}: not installed: {why}. It stays in {folder}")
        return 0
    k = 1 + max([int(m[1]) for p in (trainer / "policies").iterdir()
                 if (m := re.fullmatch(rf"{re.escape(a.prefix)}_{re.escape(a.lesson)}_t(\d+)", p.name))] or [0])
    name = f"{a.prefix}_{a.lesson}_t{k}"
    dest = trainer / "policies" / name
    folder.rename(dest)
    attach_training_log(dest, dest / "train.log")  # its log_path, now that it has moved
    here = REPO / "policies" / name
    if not os.path.lexists(here):
        here.symlink_to(dest)
    live(run, status="done", phase="done", finished_at=time.time(), note=f"installed {name}, without an exam")
    print(f"{run}: installed {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
