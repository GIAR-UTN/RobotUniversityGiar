"""Nothing holds on to the robot, to a process or to a path it should not (review of 2026-12-16)."""
import subprocess
import time

import pytest

pytest.importorskip("torch")

from legged_gym.control import experiment_training as et  # noqa: E402
from legged_gym.control import neuro_lab, policy_catalog  # noqa: E402
from legged_gym.control.service import ControlService  # noqa: E402


class Adapter:
    def __init__(self):
        self.on, self.fit = [], {"a": 1.0, "b": 2.0, "hold": 0.5}
        self.order_fit = dict(self.fit)

    def get_state(self):
        return None

    def set_random_points(self, on, *a):
        self.on = ["points"] if on else []

    def set_order_fit(self, a=None, b=None, hold=None):
        self.order_fit = {"a": a, "b": b, "hold": hold}

    def set_tutor_view(self, on, period_s=0, hold_s=0):
        raise RuntimeError("no tutor here")

    def release_stimuli(self):
        self.on = []

    def record(self, *a):
        pass


class Lab:
    experiment = None

    def stop_experiment(self):
        pass

    stop_all = stop_experiment

    def on_tick(self, *a):
        pass


class Safety:
    tripped = False

    def tick(self, state):
        return state


def scene(*steps, family="F"):
    return {"id": "x", "kind": "training", "family": family,
            "watch": {"start": [{"method": m, "params": p} for m, p in steps]}}


@pytest.fixture
def svc(monkeypatch):
    s = object.__new__(ControlService)
    s.adapter, s.lab, s.safety, s._scene, s.paused, s.task_name = Adapter(), Lab(), Safety(), None, True, "F"
    s.selector, s._let_go = None, False
    s.exps = [scene(("set_random_points", {"on": True}), ("set_order_fit", {"a": 9, "b": 9, "hold": 9}))]
    monkeypatch.setattr(ControlService, "lab_experiments", lambda self: self.exps)
    return s


def test_estop_takes_everything_off_the_robot(svc, monkeypatch):
    svc.start_scene("x")
    assert svc.adapter.on == ["points"]
    svc.safety.tripped = True
    monkeypatch.setattr(ControlService, "_update_odometry", lambda *a: (_ for _ in ()).throw(StopIteration))
    svc.adapter.set_policy_stage = lambda *_: None
    svc.supervisor = type("S", (), {"active": type("P", (), {"stage": ""})})()
    with pytest.raises(StopIteration):  # the rest of the tick is not this test's
        svc.tick(None)
    assert svc.adapter.on == [] and svc.scene_status() is None


def test_half_a_scene_is_no_scene_and_a_stopped_robot_stays_stopped(svc):
    svc.exps = [scene(("set_random_points", {"on": True}), ("set_tutor_view", {"on": True}))]
    with pytest.raises(RuntimeError):
        svc.start_scene("x")
    assert svc.adapter.on == [] and svc.paused and svc.scene_status() is None


def test_another_family_is_refused_before_waking_the_robot(svc):
    svc.exps = [scene(("set_random_points", {"on": True}), family="G")]
    with pytest.raises(ValueError, match="for G"):
        svc.start_scene("x")
    assert svc.paused and svc.adapter.on == []


def test_the_lesson_order_lengths_do_not_stay(svc):
    svc.start_scene("x")
    assert svc.adapter.order_fit["a"] == 9
    svc.stop_scene()
    assert svc.adapter.order_fit == svc.adapter.fit


def test_a_reused_pid_is_not_our_training():
    p = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        assert et._alive(p.pid, time.time())
        assert not et._alive(p.pid, time.time() - 86400)  # launched yesterday: somebody else's number
    finally:
        p.kill()
        p.wait()


@pytest.mark.parametrize("name", ["", ".", "..", "../legged_gym", "a/b", None])
def test_names_are_not_paths(name):
    with pytest.raises(ValueError):
        policy_catalog.publish(name)
    with pytest.raises(ValueError):
        neuro_lab.load_definition(name)


def test_publishing_a_link_publishes_the_network(tmp_path, monkeypatch):
    real = tmp_path / "other" / "p"
    real.mkdir(parents=True)
    (real / "meta.json").write_text("{}")
    pol = tmp_path / "policies"
    pol.mkdir()
    (pol / "p").symlink_to(real)
    (pol / "child").mkdir()
    (pol / "child" / "meta.json").write_text('{"base_policy": "p"}')
    monkeypatch.setattr(policy_catalog, "POLICIES_DIR", pol)
    policy_catalog.publish("p", stage_in_git=False)
    assert not (pol / "p").is_symlink() and (pol / "p" / "meta.json").is_file() and real.is_dir()
    policy_catalog.renamed("p", "q")
    assert policy_catalog.published() == ["q"]
    assert '"q"' in (pol / "child" / "meta.json").read_text()


def test_nan_frames_are_still_json():
    import json

    import numpy as np
    assert "NaN" not in json.dumps(neuro_lab._q16(np.array([1.0, float("nan")])))


def test_a_scene_on_a_robot_stopped_since_it_started_knows_its_policy(svc):
    told = []
    svc.adapter.set_policy_stage = told.append
    svc.supervisor = type("S", (), {"active": type("P", (), {"stage": "point_volume"})})()
    svc.start_scene("x")
    assert told == ["point_volume"]
