"""Policies: local or published, and one line of fitness each (José, 2026-12-13).

Training is local work: every run, cut and Kaggle result lands in ``policies/<name>/`` as a
LOCAL policy. When one is the conclusion of a stage of tests, it is PUBLISHED: listed in
``policies/PUBLISHED.json`` (tracked) and its folder staged in git, so the next commit carries
it to the repository. Unpublishing takes it out of the list and out of the git index (the files
stay on disk). Commit and push stay explicit steps. Later, Hugging Face is another target of a
published policy, never of a local one.

The web's Training tab (``ControlService.policy_lineage`` / ``publish_policy``) and the CLI
(``rugiar policies``, ``rugiar publish``) both call this module, so they cannot disagree.
No torch or simulator imports here.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Iterable, Optional

REPO = Path(__file__).resolve().parents[2]
POLICIES_DIR = REPO / "policies"
MANIFEST = "PUBLISHED.json"


def _manifest_path() -> Path:
    return POLICIES_DIR / MANIFEST


def _git(*args: str, check: bool = True) -> str:
    r = subprocess.run(["git", *args], cwd=POLICIES_DIR.parent, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def _tracked_folders() -> list:
    """Policy folders git already tracks (what was published before the manifest existed)."""
    try:
        out = _git("ls-files", "--", POLICIES_DIR.name, check=False)
    except OSError:
        return []
    names = {p.split("/")[1] for p in out.splitlines() if p.count("/") >= 2}
    return sorted(n for n in names if (POLICIES_DIR / n).is_dir())


def published() -> list:
    """Names of the published policies. Without a manifest yet: the folders git tracks."""
    p = _manifest_path()
    if p.is_file():
        try:
            return sorted(json.loads(p.read_text()).get("published", []))
        except ValueError:
            pass
    return _tracked_folders()


def _write(names: Iterable[str]) -> None:
    doc = {"_doc": "Published policies: go to the repository. Every other folder here is local work. "
                   "Edit with `rugiar publish NAME` / `rugiar publish --undo NAME` or the web's Training tab.",
           "published": sorted(set(names))}
    _manifest_path().write_text(json.dumps(doc, indent=1) + "\n")


_META_CACHE: dict = {}  # path -> (mtime, meta): the web asks every few seconds, metas carry whole curves


def _meta(name: str) -> dict:
    """The policy's meta.json (read only: the answer is shared)."""
    p = POLICIES_DIR / name / "meta.json"
    try:
        at = p.stat().st_mtime
        if _META_CACHE.get(str(p), (None,))[0] != at:
            _META_CACHE[str(p)] = (at, json.loads(p.read_text()))
        return _META_CACHE[str(p)][1]
    except (OSError, ValueError):
        return {}


def fitness(meta: dict) -> Optional[dict]:
    """The minimum to compare policies: the exam's score, hand distance and fall rate (the
    point_volume gate, walk_point_eval.py), or None when the policy was never examined."""
    g = meta.get("gate") or {}
    if "score" not in g:
        return None
    out = {"score": round(float(g["score"]), 3)}
    if "hand_m" in g:
        out["hand_m"] = round(float(g["hand_m"]), 3)
    if "fall_rate" in g:
        out["fall_rate"] = round(float(g["fall_rate"]), 3)
    return out


def table(task: Optional[str] = None, stages: Optional[Iterable[str]] = None) -> list:
    """One row per policy folder (optionally of one task / some stages), newest first:
    {name, task, stage, created, tier, fitness}."""
    pub, stages = set(published()), set(stages) if stages else None
    rows = []
    if not POLICIES_DIR.is_dir():
        return rows
    for d in POLICIES_DIR.iterdir():
        if not d.is_dir() or not (d / "meta.json").is_file():
            continue
        m = _meta(d.name)
        if task and m.get("task") != task:
            continue
        if stages is not None and (m.get("stage") or "") not in stages:
            continue
        rows.append({"name": d.name, "task": m.get("task"), "stage": m.get("stage") or "",
                     "created": float(m.get("created_at") or os.path.getmtime(d / "meta.json")),
                     "tier": "published" if d.name in pub else "local", "fitness": fitness(m)})
    rows.sort(key=lambda r: -r["created"])
    return rows


def forget(name: str) -> None:
    """A deleted policy leaves the published list."""
    names = set(published())
    if _manifest_path().is_file() and name in names:
        _write(names - {name})


def renamed(old: str, new: str) -> None:
    """A renamed policy keeps its tier and its children: the list and their meta.json follow."""
    names = set(published())
    if _manifest_path().is_file() and old in names:
        _write((names - {old}) | {new})
    for p in POLICIES_DIR.glob("*/meta.json"):
        try:
            m = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        parents = [q for q in m.get("parents") or [] if isinstance(q, dict) and q.get("name") == old]
        if m.get("base_policy") != old and not parents:
            continue
        if m.get("base_policy") == old:
            m["base_policy"] = new
        for q in parents:
            q["name"] = new
        p.write_text(json.dumps(m, indent=1))


def publish(name: str, on: bool = True, stage_in_git: bool = True) -> dict:
    """Publish (or unpublish, on=False) one policy: the manifest, and its folder in the git index."""
    path = POLICIES_DIR / str(name or "")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", str(name or "")) or str(name).startswith(".") or not path.is_dir():
        raise ValueError(f"no policy folder '{name}'")
    if on and path.is_symlink():  # git would keep the link, not the network
        real = path.resolve()
        path.unlink()
        shutil.copytree(real, path)
    names = set(published())
    if on:
        names.add(name)
    else:
        names.discard(name)
    if stage_in_git:
        folder = f"{POLICIES_DIR.name}/{name}"
        if on:
            _git("add", "--", folder)
        else:
            _git("rm", "-r", "-q", "--cached", "--ignore-unmatch", "--", folder)
    _write(names)  # after git took the folder: the list never names what git refused
    if stage_in_git:
        _git("add", "--", f"{POLICIES_DIR.name}/{MANIFEST}")
    return {"name": name, "tier": "published" if on else "local"}
