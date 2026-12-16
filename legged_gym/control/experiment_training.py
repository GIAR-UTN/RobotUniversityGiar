"""Background training launched from a training experiment (the Training tab's TRAIN button).

A training experiment (``experiments/<id>/experiment.json``, kind "training") may carry a
``train`` block: the exact command that trains that chapter, so the web, an agent over the MCP
and a person at a terminal all launch the same thing::

    "train": {
      "cwd": ".",                                       # relative to the repo root (the default)
      "argv": ["python", "logs/tools/portions.py", "--base", "...", ...],
      "log": "logs/point_volume/grasp.log",             # relative to cwd
      "note": "what this run tries, one line"
    }

A training is applied TO a policy, the one selected in the web: "{base}" in argv is that
policy's folder and "{base_name}" its name (``start(..., base=NAME)``).

A recipe that trains on rewards marks where the changed weights go with "{rewards}" in argv:
``start(..., rewards={"foot_slip": -2.0, "run_bonus": 0})`` puts "--reward_scale NAME VALUE"
there for each one (nothing without changes: the stage's own weights; 0 takes the term out).
A recipe without that mark, such as one that copies a tutor, refuses changed weights.

``argv[0] == "python"`` is replaced by the mjlab interpreter (the trainer needs it); ``argv[1]``
must be a script inside ``cwd``. The process is detached (its own session, nice 10), so it
outlives the web server, including a stage relaunch. Which experiment started which process is
kept in ``~/.rugiar/experiment_trainings.json`` for the same reason. How the run evolves (curves,
live cuts to watch) is the External runs card, fed by the trainer's own live_run file.
"""
from __future__ import annotations

import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[2]
STATE_FILE = Path(os.environ.get("RUGIAR_EXPERIMENT_TRAININGS",
                                 os.path.expanduser("~/.rugiar/experiment_trainings.json")))
MJLAB_PYTHON = next((p for p in (REPO / ".venv-mjlab/bin/python",  # a clone's own, or the main checkout's
                                 REPO.parent / "RobotUniversityGiar/.venv-mjlab/bin/python") if p.is_file()),
                    Path(sys.executable))


def _load() -> dict:
    try:
        return json.loads(STATE_FILE.read_text())
    except (OSError, ValueError):
        return {}


def _save(state: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=1))


def _alive(pid: Optional[int], started: Optional[float] = None) -> bool:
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
    return _ours(int(pid), started)


_SEEN: set = set()  # (pid, started) already checked


def _ours(pid: int, started: Optional[float]) -> bool:
    """Is it still the process we launched, and not another that got its number later (a reboot)?
    It leads its own group, and it was born when we launched it."""
    if started is None or (pid, started) in _SEEN:
        return True
    try:
        out = subprocess.run(["ps", "-o", "pgid=,lstart=", "-p", str(pid)], capture_output=True, text=True,
                             env={**os.environ, "LC_ALL": "C"}).stdout.split(None, 1)
        born = time.mktime(time.strptime(" ".join(out[1].split()), "%a %b %d %H:%M:%S %Y"))
    except (OSError, ValueError, IndexError):
        return False
    if int(out[0]) != pid or abs(born - started) > 10:
        return False
    _SEEN.add((pid, started))
    return True


EXPERIMENTS_DIR = REPO / "experiments"
KILL_AFTER_S = 5.0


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


def check_base(name: Optional[str], family: Optional[str] = None) -> Path:
    """The folder of the policy a training starts from, checked: it can be trained further and
    (given the experiment's family) it is a network of the same robot task."""
    from legged_gym.control import policy_catalog
    folder = policy_catalog.POLICIES_DIR / (name or "")
    if not name or Path(name).name != name or name.startswith(".") or not folder.is_dir():
        raise ValueError(f"no policy '{name}' to train from: select one first")
    if not (folder / "train_checkpoint.pt").is_file():
        raise ValueError(f"'{name}' has no train_checkpoint.pt, it cannot be trained further")
    task = policy_catalog._meta(name).get("task")
    if family and task != family:
        raise ValueError(f"'{name}' is a policy of {task}, this training is for {family}")
    return folder


def reward_args(rewards: Optional[dict]) -> str:
    """"--reward_scale NAME VALUE ..." of the changed weights, checked. Plain decimals: argparse
    takes "-2.5e-07" for an option."""
    out = []
    for name, value in (rewards or {}).items():
        v = float(value)
        if not re.fullmatch(r"\w+", str(name)) or not math.isfinite(v):
            raise ValueError(f"bad reward weight {name!r} = {value!r}")
        text = f"{v:.12f}".rstrip("0").rstrip(".")
        out.append(f"--reward_scale {name} {'0' if text in ('-0', '') else text}")
    return " ".join(out)


def resolve_command(spec: dict, python: Optional[str] = None, base: Optional[str] = None,
                    family: Optional[str] = None, rewards: Optional[dict] = None) -> tuple:
    """(argv, cwd, log path) of a ``train`` block, checked: a python script inside cwd, and
    the policy it starts from filled in."""
    if not isinstance(spec, dict) or not spec.get("argv"):
        raise ValueError("this experiment has no training recipe yet (no train.argv)")
    cwd = (REPO / spec.get("cwd", ".")).resolve()
    if not cwd.is_dir():
        raise ValueError(f"train.cwd {cwd} does not exist")
    argv = [str(a) for a in spec["argv"]]
    if any("{base}" in a or "{base_name}" in a for a in argv):
        folder = str(check_base(base, family))
        argv = [a.replace("{base}", folder).replace("{base_name}", str(base)) for a in argv]
    if rewards and not any("{rewards}" in a for a in argv):
        raise ValueError("this training does not use reward weights")
    text = reward_args(rewards)  # on its own it becomes arguments; inside a longer one it stays text
    argv = [x for a in argv for x in (text.split() if a == "{rewards}" else [a.replace("{rewards}", text)])]
    if argv[0] != "python" or len(argv) < 2:
        raise ValueError("train.argv must be ['python', '<script inside cwd>', ...]")
    script = (cwd / argv[1]).resolve()
    if cwd not in script.parents or not script.is_file():
        raise ValueError(f"train script {argv[1]} is not a file inside {cwd}")
    argv[0] = python or str(MJLAB_PYTHON)
    log = (cwd / spec.get("log", f"logs/experiment_train_{int(time.time())}.log")).resolve()
    return argv, cwd, log


def status(experiment_id: Optional[str] = None) -> dict:
    """{experiment id: {pid, running, started, log, argv}} (or just one experiment's entry)."""
    state = _load()
    for e in state.values():
        e["running"] = _alive(e.get("pid"), e.get("started"))
    if experiment_id is not None:
        return state.get(experiment_id) or {}
    return state


def start(experiment_id: str, spec: dict, python: Optional[str] = None, base: Optional[str] = None,
          family: Optional[str] = None, rewards: Optional[dict] = None) -> dict:
    """Launch the experiment's training on the policy ``base``, in the background; one at a time
    per experiment."""
    cur = status(experiment_id)
    if cur.get("running"):
        raise ValueError(f"'{experiment_id}' is already training (pid {cur['pid']})")
    argv, cwd, log = resolve_command(spec, python, base, family, rewards)
    log.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "SIMULATOR": "mjlab", "PYTHONPATH": "", "LEGGED_GYM_ROOT_DIR": str(cwd)}
    with open(log, "ab") as fh:
        proc = subprocess.Popen(["nice", "-n", "10", *argv], cwd=cwd, env=env, stdout=fh,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    entry = {"pid": proc.pid, "started": time.time(), "log": str(log), "argv": argv,
             "note": spec.get("note", ""), "base": base, "rewards": rewards or {}}
    state = _load()
    state[experiment_id] = entry
    _save(state)
    return {**entry, "running": True}


def stop(experiment_id: str, wait: bool = False) -> dict:
    """Stop the experiment's training: its whole process group (the ladder and its runs), by force
    if anything in it is still alive some seconds later. ``wait``: stay until then (a caller that
    ends right after, like the CLI, would take the forced stop with it)."""
    cur = status(experiment_id)
    if cur.get("running"):
        try:
            group = os.getpgid(int(cur["pid"]))
            os.killpg(group, signal.SIGTERM)
        except OSError:
            return {"ok": True, "was_running": True}

        def finish() -> None:
            _alive(cur["pid"])  # reap it
            try:
                os.killpg(group, signal.SIGKILL)
            except OSError:
                pass  # all gone
        timer = threading.Timer(KILL_AFTER_S, finish)
        timer.daemon = True
        timer.start()
        if wait:
            timer.join()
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
