"""Local vs published policies (policy_catalog.py): the manifest, the git index and the fitness
line agree, for the web's Training tab and `rugiar policies/publish` alike."""
import json
import subprocess

import pytest

from legged_gym.control import experiment_training as et
from legged_gym.control import policy_catalog as pc


@pytest.fixture
def repo(tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    pol = tmp_path / "policies"
    for name, stage, gate in (("old", "walk", None), ("v6", "point_volume", {"score": 6.01, "hand_m": 0.42, "fall_rate": 0.009}),
                              ("cut_it3", "point_volume", None)):
        (pol / name).mkdir(parents=True)
        meta = {"task": "T", "stage": stage}
        if gate:
            meta["gate"] = gate
        (pol / name / "meta.json").write_text(json.dumps(meta))
    subprocess.run(["git", "add", "policies/old"], cwd=tmp_path, check=True)
    monkeypatch.setattr(pc, "POLICIES_DIR", pol)
    return tmp_path


def _git_files(repo):
    return subprocess.run(["git", "ls-files"], cwd=repo, capture_output=True, text=True).stdout


def test_tracked_folders_are_the_published_ones_before_a_manifest(repo):
    assert pc.published() == ["old"]


def test_table_has_tier_and_fitness(repo):
    rows = {r["name"]: r for r in pc.table(task="T", stages=["point_volume"])}
    assert set(rows) == {"v6", "cut_it3"}
    assert rows["v6"]["fitness"] == {"score": 6.01, "hand_m": 0.42, "fall_rate": 0.009}
    assert rows["cut_it3"]["fitness"] is None and rows["v6"]["tier"] == "local"


def test_publish_and_undo(repo):
    pc.publish("v6")
    assert "v6" in pc.published() and "old" in pc.published()
    assert "policies/v6/meta.json" in _git_files(repo) and "policies/PUBLISHED.json" in _git_files(repo)
    pc.publish("v6", on=False)
    assert "v6" not in pc.published()
    assert "policies/v6/meta.json" not in _git_files(repo)
    assert (repo / "policies" / "v6" / "meta.json").is_file()  # files are kept


def test_publish_unknown_policy_fails(repo):
    with pytest.raises(ValueError):
        pc.publish("nope")


def test_train_recipe_is_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(et, "REPO", tmp_path)
    (tmp_path / "t.py").write_text("print('hi')")
    with pytest.raises(ValueError):
        et.resolve_command({})
    with pytest.raises(ValueError):
        et.resolve_command({"argv": ["bash", "-c", "rm -rf /"]})
    with pytest.raises(ValueError):
        et.resolve_command({"argv": ["python", "../outside.py"]})
    argv, cwd, log = et.resolve_command({"argv": ["python", "t.py", "--x", "1"], "log": "l.log"}, python="py3")
    assert argv == ["py3", "t.py", "--x", "1"] and log == (tmp_path / "l.log").resolve()


def test_train_starts_once_and_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(et, "REPO", tmp_path)
    monkeypatch.setattr(et, "STATE_FILE", tmp_path / "state.json")
    (tmp_path / "s.py").write_text("import time\nprint('started', flush=True)\ntime.sleep(30)\n")
    import sys
    r = et.start("x", {"argv": ["python", "s.py"], "log": "s.log"}, python=sys.executable)
    assert r["running"] and et.status("x")["running"]
    with pytest.raises(ValueError):
        et.start("x", {"argv": ["python", "s.py"]}, python=sys.executable)
    assert et.stop("x")["was_running"]
    import time
    for _ in range(50):
        if not et.status("x")["running"]:
            break
        time.sleep(0.1)
    assert not et.status("x")["running"]


def test_training_starts_from_the_selected_policy(repo, monkeypatch):
    monkeypatch.setattr(et, "REPO", repo)
    (repo / "t.py").write_text("")
    spec = {"argv": ["python", "t.py", "--start", "{base}/train_checkpoint.pt", "--out", "{base_name}_x{n}"]}
    for bad in (None, "nope", "../old", "v6"):  # v6 is there but has no train_checkpoint.pt yet
        with pytest.raises(ValueError):
            et.resolve_command(spec, python="py", base=bad, family="T")
    (repo / "policies" / "v6" / "train_checkpoint.pt").write_text("")
    with pytest.raises(ValueError):
        et.resolve_command(spec, python="py", base="v6", family="another robot task")
    argv, _, _ = et.resolve_command(spec, python="py", base="v6", family="T")
    assert argv[3] == f"{repo}/policies/v6/train_checkpoint.pt" and argv[5] == "v6_x{n}"


def test_changed_reward_weights_go_into_the_recipe(tmp_path, monkeypatch):
    monkeypatch.setattr(et, "REPO", tmp_path)
    (tmp_path / "t.py").write_text("")
    spec = {"argv": ["python", "t.py", "--extra", "--noise_std 0.2 {rewards}"]}
    assert et.resolve_command(spec)[0][-1] == "--noise_std 0.2 "
    argv = et.resolve_command(spec, rewards={"foot_slip": -2, "run_bonus": 0, "acc": -2.5e-7})[0]
    assert argv[-1] == ("--noise_std 0.2 --reward_scale foot_slip -2 --reward_scale run_bonus 0 "
                        "--reward_scale acc -0.00000025")
    with pytest.raises(ValueError):
        et.resolve_command(spec, rewards={"x; rm": 1})
    with pytest.raises(ValueError):
        et.resolve_command({"argv": ["python", "t.py"]}, rewards={"foot_slip": -2})


def test_every_training_declares_what_the_tab_needs():
    for cid, title, _ in et.trainings():
        exp = et.experiment(cid)
        assert title and exp.get("family") and exp.get("stages") is not None, cid
        assert exp.get("question") or (et.EXPERIMENTS_DIR / cid / "card.html").is_file(), cid


def test_stop_ends_a_training_that_ignores_the_first_signal(tmp_path, monkeypatch):
    import os, sys, time
    monkeypatch.setattr(et, "STATE_FILE", tmp_path / "s.json")
    monkeypatch.setattr(et, "REPO", tmp_path)
    monkeypatch.setattr(et, "KILL_AFTER_S", 0.3)
    (tmp_path / "t.py").write_text("import signal,subprocess,sys,time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                                   "c=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'])\n"
                                   "open('child','w').write(str(c.pid))\ntime.sleep(60)\n")
    e = et.start("x", {"argv": ["python", "t.py"], "log": "l.log"}, python=sys.executable)
    for _ in range(50):
        if (tmp_path / "child").exists() and (tmp_path / "child").read_text():
            break
        time.sleep(0.1)
    child = int((tmp_path / "child").read_text())
    et.stop("x")
    time.sleep(1.0)
    assert not et.status("x")["running"]
    with pytest.raises(OSError):
        os.kill(child, 0)
    assert e["pid"]
