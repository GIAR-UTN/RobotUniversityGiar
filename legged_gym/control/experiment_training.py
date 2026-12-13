"""Background training launched from a training experiment (the Training tab's TRAIN button).

A training experiment (``experiments/<id>/experiment.json``, kind "training") may carry a
``train`` block: the exact command that trains that chapter, so the web, an agent over the MCP
and a person at a terminal all launch the same thing::

    "train": {
      "cwd": "../RobotUniversityGiar-antagonist",       # relative to the repo root
      "argv": ["python", "logs/tools/portions.py", "--base", "...", ...],
      "log": "logs/point_volume/grasp.log",             # relative to cwd
      "note": "what this run tries, one line"
    }

``argv[0] == "python"`` is replaced by the mjlab interpreter (the trainer needs it); ``argv[1]``
must be a script inside ``cwd``. The process is detached (its own session, nice 10), so it
outlives the web server, including a stage relaunch. Which experiment started which process is
kept in ``~/.rugiar/experiment_trainings.json`` for the same reason. How the run evolves (curves,
live cuts to watch) is the External runs card, fed by the trainer's own live_run file.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[2]
STATE_FILE = Path(os.environ.get("RUGIAR_EXPERIMENT_TRAININGS",
                                 os.path.expanduser("~/.rugiar/experiment_trainings.json")))
MJLAB_PYTHON = REPO.parent / "RobotUniversityGiar" / ".venv-mjlab" / "bin" / "python"


def _load() -> dict:
    try:
        return json.loads(STATE_FILE.read_text())
    except (OSError, ValueError):
        return {}


def _save(state: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=1))


def _alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    try:  # our own child (launched by this server) that ended: reap it, or it stays a zombie
        if os.waitpid(int(pid), os.WNOHANG)[0] == int(pid):
            return False
    except ChildProcessError:
        pass
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    return True


EXPERIMENTS_DIR = REPO / "experiments"


def experiment(experiment_id: str) -> dict:
    """One experiment's definition (experiments/<id>/experiment.json)."""
    p = EXPERIMENTS_DIR / experiment_id / "experiment.json"
    if not p.is_file():
        raise ValueError(f"no experiment '{experiment_id}'")
    return json.loads(p.read_text())


def trainings() -> list:
    """(id, title, has a train recipe) of every training experiment, in curriculum order."""
    out = []
    for p in sorted(EXPERIMENTS_DIR.glob("*/experiment.json")):
        try:
            d = json.loads(p.read_text())
        except ValueError:
            continue
        if d.get("kind") == "training":
            out.append((d.get("order", 99), d["id"], d.get("title", ""), bool(d.get("train"))))
    return [o[1:] for o in sorted(out)]


def resolve_command(spec: dict, python: Optional[str] = None) -> tuple:
    """(argv, cwd, log path) of a ``train`` block, checked: a python script inside cwd."""
    if not isinstance(spec, dict) or not spec.get("argv"):
        raise ValueError("this experiment has no training recipe yet (no train.argv)")
    cwd = (REPO / spec.get("cwd", ".")).resolve()
    if not cwd.is_dir():
        raise ValueError(f"train.cwd {cwd} does not exist")
    argv = [str(a) for a in spec["argv"]]
    if argv[0] != "python" or len(argv) < 2:
        raise ValueError("train.argv must be ['python', '<script inside cwd>', ...]")
    script = (cwd / argv[1]).resolve()
    if cwd not in script.parents or not script.is_file():
        raise ValueError(f"train script {argv[1]} is not a file inside {cwd}")
    argv[0] = python or str(MJLAB_PYTHON if MJLAB_PYTHON.is_file() else "python3")
    log = (cwd / spec.get("log", f"logs/experiment_train_{int(time.time())}.log")).resolve()
    return argv, cwd, log


def status(experiment_id: Optional[str] = None) -> dict:
    """{experiment id: {pid, running, started, log, argv}} (or just one experiment's entry)."""
    state = _load()
    for e in state.values():
        e["running"] = _alive(e.get("pid"))
    if experiment_id is not None:
        return state.get(experiment_id) or {}
    return state


def start(experiment_id: str, spec: dict, python: Optional[str] = None) -> dict:
    """Launch the experiment's training in the background; one at a time per experiment."""
    cur = status(experiment_id)
    if cur.get("running"):
        raise ValueError(f"'{experiment_id}' is already training (pid {cur['pid']})")
    argv, cwd, log = resolve_command(spec, python)
    log.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "SIMULATOR": "mjlab", "PYTHONPATH": "", "LEGGED_GYM_ROOT_DIR": str(cwd)}
    with open(log, "ab") as fh:
        proc = subprocess.Popen(["nice", "-n", "10", *argv], cwd=cwd, env=env, stdout=fh,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    entry = {"pid": proc.pid, "started": time.time(), "log": str(log), "argv": argv,
             "note": spec.get("note", "")}
    state = _load()
    state[experiment_id] = entry
    _save(state)
    return {**entry, "running": True}


def stop(experiment_id: str) -> dict:
    """Stop the experiment's training: its whole process group (the ladder and its runs)."""
    cur = status(experiment_id)
    if cur.get("running"):
        try:
            os.killpg(os.getpgid(int(cur["pid"])), signal.SIGTERM)
        except OSError:
            pass
    return {"ok": True, "was_running": bool(cur.get("running"))}


def tail(experiment_id: str, lines: int = 20) -> list:
    """The last lines of the experiment's training log."""
    log = status(experiment_id).get("log")
    if not log or not os.path.isfile(log):
        return []
    with open(log, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 16384))
        text = f.read().decode("utf-8", "replace")
    return [ln for ln in text.splitlines() if ln.strip()][-lines:]
