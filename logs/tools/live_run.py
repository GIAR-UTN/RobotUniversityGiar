"""Announce a training run launched outside the web, so the control web shows its progress
(TrainingManager's LIVE_RUNS_DIR, ~/.rugiar/live_runs/<id>.json; José, 2026-12-09).

  python3 logs/tools/live_run.py ID key=value [key=value ...]   merge into the run's file
  python3 logs/tools/live_run.py ID --done | --failed            mark it finished

From Python: from live_run import update; update(ID, phase="exam", note="...").
Keys: policy_name, task, command, log_path, pid, started_at, max_minutes, max_iterations,
num_envs, base_policy, phase, note, status, finished_at, error."""
import json
import os
import sys
import time

DIR = os.environ.get("RUGIAR_LIVE_RUNS", os.path.expanduser("~/.rugiar/live_runs"))


def update(run_id: str, **kv) -> dict:
    os.makedirs(DIR, exist_ok=True)
    path = os.path.join(DIR, f"{run_id}.json")
    d = {}
    if os.path.exists(path):
        try:
            d = json.load(open(path))
        except json.JSONDecodeError:
            d = {}
    d.setdefault("id", run_id)
    d.setdefault("started_at", time.time())
    d.update({k: v for k, v in kv.items() if v is not None})
    tmp = path + ".tmp"
    json.dump(d, open(tmp, "w"), indent=1)
    os.replace(tmp, path)
    return d


def finish(run_id: str, ok: bool = True, error: str | None = None) -> dict:
    return update(run_id, status="done" if ok else "failed", finished_at=time.time(), error=error)


if __name__ == "__main__":
    rid, rest = sys.argv[1], sys.argv[2:]
    if rest in (["--done"], ["--failed"]):
        print(finish(rid, rest == ["--done"]))
    else:
        kv = {}
        for a in rest:
            k, v = a.split("=", 1)
            try:
                v = json.loads(v)
            except json.JSONDecodeError:
                pass
            kv[k] = v
        print(update(rid, **kv))
