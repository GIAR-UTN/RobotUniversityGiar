"""The family tree of the policies (policy_lineage.py): parents, merges, lessons and their cuts."""
import json
import os

import pytest

from legged_gym.control import policy_catalog as pc
from legged_gym.control import policy_lineage as pl
from legged_gym.control import training


@pytest.fixture
def tree(tmp_path, monkeypatch):
    pol, live = tmp_path / "policies", tmp_path / "live"
    live.mkdir()

    def add(name, **meta):
        (pol / name).mkdir(parents=True)
        (pol / name / "meta.json").write_text(json.dumps({"task": "T", "stage": "walk", **meta}))
    add("hands", task="OTHER")
    add("v1", base_policy="hands")
    add("v2", base_policy="v1", trained_via="RL (logs/x_runA/model_9.pt)")
    add("mix", base_policy="v2")
    add("v3", base_policy="v2 (chain head at start)")
    add("both", parents=[{"name": "v1", "weight": 1}, {"name": "v2", "weight": 2}])
    for run, its in (("runA", (5, 20)), ("runB", (7,))):
        for it in its:
            add(f"{run}_it{it}", base_policy=run, trained_via=f"SNAPSHOT of the running {run}")
    (pol / "LINEAGE.json").write_text(json.dumps({
        "renamed": {"old_v1": "v1"},
        "policies": {"mix": {"parents": [{"name": "v2"}, {"name": "cloud"}]}},
        "networks": {"cloud": {"stage": "walk", "parents": [{"name": "old_v1"}], "via": "Kaggle"}}}))
    (live / "runB.json").write_text(json.dumps({"policy_name": "runB", "task": "T", "base_policy": "v2", "status": "done"}))
    monkeypatch.setattr(pc, "POLICIES_DIR", pol)
    monkeypatch.setattr(training, "LIVE_RUNS_DIR", live)
    return live


def _nodes():
    return {n["name"]: n for n in pl.lineage("T")}


def test_every_parent_is_a_node(tree):
    n = _nodes()
    assert all(p["name"] in n for nd in n.values() for p in nd["parents"])
    assert n["hands"]["kind"] == "origin" and not n["hands"]["policy"]  # another task: cannot drive this robot


def test_a_parent_named_with_a_remark_is_that_policy(tree):
    assert _nodes()["v3"]["parents"] == [{"name": "v2"}]


def test_merges_have_two_parents(tree):
    n = _nodes()
    assert n["both"]["kind"] == "merge" and n["both"]["parents"][1] == {"name": "v2", "weight": 2}
    assert [p["name"] for p in n["mix"]["parents"]] == ["v2", "cloud"]
    assert n["cloud"]["kind"] == "external" and n["cloud"]["parents"] == [{"name": "v1"}]  # renamed


def test_cuts_belong_to_their_lesson(tree):
    n = _nodes()
    assert [c["it"] for c in n["v2"]["cuts"]] == [5, 20] and "runA" not in n
    assert n["runB"]["kind"] == "run" and not n["runB"]["running"] and n["runB"]["parents"] == [{"name": "v2"}]
    assert not any("_it" in name for name in n)


def test_a_running_lesson_is_a_node_before_its_first_cut(tree):
    (tree / "now.json").write_text(json.dumps({"policy_name": "now", "task": "T", "base_policy": "v2",
                                               "status": "running", "pid": os.getpid()}))
    assert _nodes()["now"]["running"]
