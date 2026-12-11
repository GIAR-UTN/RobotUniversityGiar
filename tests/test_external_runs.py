"""Runs launched outside the web show up in TrainingManager.status() (training.ExternalRuns)."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from legged_gym.control.training import ExternalRuns  # noqa: E402


def _write(folder, name, **d):
    (folder / f"{name}.json").write_text(json.dumps(d))


def test_running_run_reads_iterations_from_log(tmp_path):
    log = tmp_path / "run.log"
    log.write_text("Learning iteration 10/60\n...\nLearning iteration 41/60\nmore\n")
    _write(tmp_path, "r1", id="r1", policy_name="p", pid=os.getpid(), log_path=str(log),
           started_at=time.time() - 60, max_minutes=100, phase="training", note="n")
    out = ExternalRuns(tmp_path).status()
    assert len(out) == 1
    j = out[0]
    assert j["id"] == "ext:r1" and j["external"] and j["status"] == "running"
    assert j["iterations_done"] == 42 and j["max_minutes"] == 100 and j["phase"] == "training"
    assert 55 < j["elapsed_s"] < 70


def test_dead_pid_is_stopped_and_old_finished_runs_drop(tmp_path):
    _write(tmp_path, "gone", pid=999999, started_at=time.time() - 100)
    _write(tmp_path, "old", status="done", started_at=time.time() - 9000, finished_at=time.time() - 7200)
    _write(tmp_path, "bad", pid="x")
    (tmp_path / "broken.json").write_text("{not json")
    out = {j["id"]: j for j in ExternalRuns(tmp_path).status()}
    assert out["ext:gone"]["status"] == "stopped"
    assert "ext:old" not in out and "ext:broken" not in out


def test_cached_between_refreshes_and_missing_folder(tmp_path):
    ext = ExternalRuns(tmp_path / "nope")
    assert ext.status(now=1000.0) == []
    (tmp_path / "nope").mkdir()
    _write(tmp_path / "nope", "r", pid=os.getpid())
    assert ext.status(now=1001.0) == []          # within REFRESH_S: cached
    assert len(ext.status(now=1003.0)) == 1


def test_manager_status_merges_external(tmp_path):
    from legged_gym.control.training import TrainingManager
    _write(tmp_path, "r", pid=os.getpid(), policy_name="ext policy")
    tm = TrainingManager(external_dir=tmp_path)
    assert [j["policy_name"] for j in tm.status()] == ["ext policy"]


def test_policy_created_dates_the_folder_and_caches(tmp_path, monkeypatch):
    """status()['policy_created'] (newest-first list in the web): policies/<name>/'s date."""
    from legged_gym.control import service as svc
    monkeypatch.setattr(svc, "REPO_ROOT", tmp_path)
    (tmp_path / "policies" / "a").mkdir(parents=True)
    s = svc.ControlService.__new__(svc.ControlService)
    t = s._policy_created("a")
    assert isinstance(t, float) and abs(t - time.time()) < 60
    assert s._policy_created("missing") is None
    (tmp_path / "policies" / "missing").mkdir()
    assert s._policy_created("missing") is None     # cached until the server restarts


def test_monitor_switch_and_live_cut_fields(tmp_path):
    """The card's 👁 row: newest cut passed through, monitor on by default, set_monitor writes
    only that key, refuses unknown ids, path tricks and Kaggle runs (no live cuts there)."""
    import pytest
    from legged_gym.control.service import ControlService
    from legged_gym.control.training import TrainingManager
    _write(tmp_path, "r", pid=os.getpid(), snapshot="r_it50", snapshot_iter=50, note="keep me")
    tm = TrainingManager(external_dir=tmp_path)
    j = tm.status()[0]
    assert (j["snapshot"], j["snapshot_iter"], j["monitor"], j["backend"]) == ("r_it50", 50, True, "local")
    s = ControlService.__new__(ControlService)
    s.training = tm
    assert s.set_run_monitor("ext:r", False) == {"id": "ext:r", "monitor": False}
    d = json.loads((tmp_path / "r.json").read_text())
    assert d["monitor"] is False and d["note"] == "keep me"
    assert tm.status()[0]["monitor"] is False       # re-read at once, not after REFRESH_S
    for bad in ("ext:nope", "ext:../r", ""):
        with pytest.raises(ValueError):
            tm.set_run_monitor(bad, True)
    _write(tmp_path, "k", pid=os.getpid(), backend="kaggle")
    with pytest.raises(ValueError):
        tm.set_run_monitor("ext:k", False)
