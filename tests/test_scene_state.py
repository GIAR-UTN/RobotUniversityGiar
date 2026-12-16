"""The scene the Training tab plays is the server's (docs/web_architecture_review.md 6.1): WATCH
starts it, any page (or a reload) sees it in status.scene, the server starts idle, and a scene may
only call stimulus setters."""
import pytest

pytest.importorskip("torch")

from legged_gym.control.service import ControlService  # noqa: E402

EXPERIMENTS = [
    {"id": "point-volume", "kind": "training", "title": "Point volume",
     "watch": {"start": [{"method": "set_random_points", "params": {"on": True, "z_max": 1.0}}],
               "stop": [{"method": "set_random_points", "params": {"on": False}}]}},
    {"id": "no-scene", "kind": "training", "title": "No scene yet"},
    {"id": "evil", "kind": "training", "title": "Evil",
     "watch": {"start": [{"method": "request_switch", "params": {"name": "x"}}]}},
    {"id": "limb-shaking", "kind": "investigation", "title": "Limb shaking"},
]


class FakeAdapter:
    def __init__(self):
        self.random = None

    def set_random_points(self, on, z_max=None, near_hands=False, z_min=None, reach_only=False, far_only=False):
        self.random = {"z_max": z_max} if on else None


class FakeLab:
    def __init__(self):
        self.experiment = None

    def start_experiment(self, experiment_id=None):
        self.experiment = {"id": experiment_id, "title": "Limb shaking", "state": "running"}

    def stop_experiment(self):
        if self.experiment:
            self.experiment["state"] = "stopped"


@pytest.fixture
def svc(monkeypatch):
    s = object.__new__(ControlService)
    s.adapter, s.lab, s._scene = FakeAdapter(), FakeLab(), None
    monkeypatch.setattr(ControlService, "lab_experiments", lambda self: EXPERIMENTS)
    return s


def test_starts_idle(svc):
    assert svc.scene_status() is None
    assert svc.adapter.random is None


def test_training_scene_runs_its_watch_steps_and_stops(svc):
    sc = svc.start_scene("point-volume")
    assert sc["id"] == "point-volume" and sc["kind"] == "training"
    assert svc.adapter.random == {"z_max": 1.0}
    assert svc.scene_status()["id"] == "point-volume"  # what a reloaded page reads
    svc.stop_scene()
    assert svc.scene_status() is None and svc.adapter.random is None


def test_switching_scene_stops_the_previous_one(svc):
    svc.start_scene("point-volume")
    svc.start_scene("limb-shaking")
    assert svc.adapter.random is None
    assert svc.scene_status()["id"] == "limb-shaking"


def test_taking_the_stimulus_away_ends_the_scene(svc):
    svc.start_scene("point-volume")
    svc.set_random_points(False)
    assert svc.scene_status() is None


def test_investigation_scene_follows_its_experiment(svc):
    svc.start_scene("limb-shaking")
    assert svc.scene_status()["kind"] == "investigation"
    svc.lab.experiment["state"] = "done"  # the protocol ended on its own
    assert svc.scene_status() is None


def test_an_experiment_started_elsewhere_is_the_scene(svc):
    svc.lab.start_experiment("limb-shaking")  # e.g. by the MCP
    assert svc.scene_status()["id"] == "limb-shaking"


def test_a_scene_may_only_set_stimuli(svc):
    with pytest.raises(ValueError):
        svc.start_scene("evil")
    with pytest.raises(ValueError):
        svc.start_scene("no-scene")
    with pytest.raises(ValueError):
        svc.start_scene("nope")
    assert svc.scene_status() is None


def test_stop_leaves_the_robot_idle_whoever_started_it(svc):
    svc.adapter.set_random_points(True)  # by hand, no scene
    svc.stop_scene()
    assert svc.adapter.random is None


def test_watch_plays_on_a_stopped_robot(svc):
    svc.paused = True
    svc.start_scene("point-volume")
    assert svc.paused is False
