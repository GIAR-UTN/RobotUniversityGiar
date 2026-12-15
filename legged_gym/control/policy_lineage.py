"""Where every policy comes from: the family tree of the Training tab (José, 2026-12-15).

A policy is a neural network; a training is a lesson applied to it, and its result is a child.
Two policies mixed, or distilled from two teachers, give a child with two parents. ``lineage()``
answers that graph, oldest first, from what the files already say:

  1. ``meta.json`` "parents": [{"name", "weight"?}]  (new tools should write this);
  2. ``policies/LINEAGE.json``: the same, for old merges whose meta tells it only in prose, plus
     networks that are not a policy folder (a Kaggle run that was only ever merged) and renames;
  3. ``fusion.sources`` / ``distillation.teacher`` / ``base_policy``.

Live cuts (``<run>_it<N>``) are not children of their own: they are stops inside one lesson. They
hang from the policy that lesson installed ("cuts"); a lesson that installed nothing, or that is
running now, is a node of kind "run". No torch or simulator imports here.
"""
from __future__ import annotations

import json
import os
import re
from typing import Optional

from legged_gym.control import policy_catalog

LINEAGE_FILE = "LINEAGE.json"
_CUT = re.compile(r"^(?P<run>.+)_it(?P<it>\d+)$")


def _recorded() -> dict:
    try:
        return json.loads((policy_catalog.POLICIES_DIR / LINEAGE_FILE).read_text())
    except (OSError, ValueError):
        return {}


def _live_runs() -> dict:
    """{run name: its live_run file}: which policy each run started from, and if it still runs."""
    from legged_gym.control.training import LIVE_RUNS_DIR
    out = {}
    for p in sorted(LIVE_RUNS_DIR.glob("*.json")):
        try:
            d = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        out[d.get("policy_name") or p.stem] = d
    return out


def _alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def _parents(name: str, meta: dict, recorded: dict) -> list:
    old = (recorded.get("policies") or {}).get(name) or {}
    for given in (meta.get("parents"), old.get("parents"), (meta.get("fusion") or {}).get("sources")):
        if given:
            return [{k: p[k] for k in ("name", "weight") if p.get(k) is not None} for p in given]
    one = (meta.get("distillation") or {}).get("teacher") or meta.get("base_policy")
    return [{"name": one}] if one else []


def _kind(name: str, meta: dict, parents: list, recorded: dict) -> str:
    """origin | train | merge (weights mixed) | distill (copied from teachers)"""
    k = ((recorded.get("policies") or {}).get(name) or {}).get("kind")
    if k:
        return k
    if meta.get("distillation") or meta.get("graft"):
        return "distill"
    return "merge" if len(parents) > 1 else ("train" if parents else "origin")


def lineage(task: Optional[str] = None) -> list:
    """The nodes of one task's tree (every task without one), oldest first:
    {name, kind, stage, created, parents: [{name, weight?}], via, policy: bool (can drive the
    robot), tier, fitness, cuts: [{name, it}], note}. Parents always are nodes of the answer."""
    recorded = _recorded()
    alias = recorded.get("renamed") or {}
    rows = {r["name"]: r for r in policy_catalog.table()}
    metas = {n: policy_catalog._meta(n) for n in rows}
    live = _live_runs()
    nodes, cuts = {}, {}
    for n, r in rows.items():
        if task and r["task"] != task:
            continue
        m = _CUT.match(n)
        if m and "SNAPSHOT" in (metas[n].get("trained_via") or ""):
            cuts.setdefault(m["run"], []).append({"name": n, "it": int(m["it"]), "created": r["created"],
                                                  "stage": r["stage"]})
            continue
        parents = _parents(n, metas[n], recorded)
        nodes[n] = {"name": n, "kind": _kind(n, metas[n], parents, recorded), "stage": r["stage"],
                    "created": r["created"], "parents": parents, "via": metas[n].get("trained_via") or "",
                    "policy": True, "tier": r["tier"], "fitness": r["fitness"], "cuts": [],
                    "note": metas[n].get("note") or ""}

    # Lessons: the cuts of a run go to the policy it installed, or to a node of the run itself.
    running = {n for n, d in live.items() if (d.get("status") or "running") == "running" and _alive(d.get("pid"))
               and (not task or d.get("task") == task)}
    for run in sorted(set(cuts) | running):
        stops = sorted(cuts.get(run, []), key=lambda c: c["it"])
        pub = [{"name": c["name"], "it": c["it"]} for c in stops]
        result = next((n for n, nd in nodes.items() if f"_{run}/" in nd["via"]), None)
        if result and run not in running:
            nodes[result]["cuts"] = pub
            continue
        d = live.get(run) or {}
        base = d.get("base_policy")
        nodes[run] = {"name": run, "kind": "run", "running": run in running, "policy": False,
                      "stage": (stops[-1]["stage"] if stops else (rows.get(base) or {}).get("stage", "")),
                      "created": stops[-1]["created"] if stops else float(d.get("started_at") or 0),
                      "parents": [{"name": base}] if base else [], "via": d.get("note") or "",
                      "tier": "local", "fitness": None, "cuts": pub, "note": ""}

    # Close the graph: parents that are not nodes yet (another task's policy, a recorded network).
    todo = list(nodes)
    while todo:
        nd = nodes[todo.pop()]
        for p in nd["parents"]:
            p["name"] = alias.get(p["name"], p["name"])
            plain = re.sub(r"\s*\(.*\)$", "", p["name"])   # "v7 (expanded with ...)" is v7
            if plain in nodes or plain in rows:
                p["name"] = plain
            if p["name"] in nodes:
                continue
            rec, r = (recorded.get("networks") or {}).get(p["name"]), rows.get(p["name"])
            nodes[p["name"]] = {
                "name": p["name"], "kind": "external" if rec else "origin",
                "stage": (rec or {}).get("stage", ""), "created": r["created"] if r else 0,
                "parents": [dict(q) for q in (rec or {}).get("parents", [])], "via": (rec or {}).get("via", ""),
                # another task's policy has other inputs: it is where this family starts, not one of it
                "policy": False, "tier": r["tier"] if r else "", "fitness": None, "cuts": [],
                "note": (f"policy of {r['task']}" if r else "its files are not among the policies")}
            todo.append(p["name"])
    return sorted(nodes.values(), key=lambda nd: (nd["created"], nd["name"]))
