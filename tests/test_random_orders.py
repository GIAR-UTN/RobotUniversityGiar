"""Walking lessons: the orders a training draws move the live robot's controls (WATCH), and a
person taking the controls ends them. Also the default trainer's command line."""
import math
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")

from legged_gym.control import experiment_training as et  # noqa: E402
from legged_gym.control.mjlab_adapter import MjlabWalkTargetAdapter  # noqa: E402
from legged_gym.control.service import ControlService  # noqa: E402


def _adapter():
    a = MjlabWalkTargetAdapter.__new__(MjlabWalkTargetAdapter)
    a.env, a.num_envs, a._mode = NS(step_dt=0.02), 1, "stick"
    a._stick, a._sticks, a._stick_zone, a._order = (0.0, 0.0), ((0.0, 0.0), (0.0, 0.0)), "reach", None
    a._pin_command = lambda: None
    return a


def _cfg(**kw):
    return NS(**{"resampling_time_range": (1.0, 2.0), "rel_stand": 0.0, "rel_edge": 0.3, "walk_two": False,
                 "rel_one_hand": 0.2, "rel_different": 0.45, **kw})


def test_orders_follow_one_another_and_stop_released():
    a = _adapter()
    a.set_random_orders(_cfg(), "walk_far")
    seen = set()
    for _ in range(1000):  # 20 s
        a._orders_tick()
        left, right = a._sticks
        assert left == right and 0.19 < math.hypot(*left) < 1.0001
        seen.add(left)
    assert 10 <= len(seen) <= 20 and a.controls["orders"]["n"] == len(seen) and a._stick_zone == "far"
    a.set_random_orders(None)
    assert a.controls["orders"] is None and a.controls["sticks"] == [[0.0, 0.0], [0.0, 0.0]]


def test_stand_asks_for_nothing_and_two_sticks_may_differ():
    a = _adapter()
    a.set_random_orders(_cfg(rel_stand=1.0), "stand")
    a._orders_tick()
    assert a._sticks == ((0.0, 0.0), (0.0, 0.0))
    a.set_random_orders(_cfg(walk_two=True), "walk_two")
    different = 0
    for _ in range(3000):
        a._orders_tick()
        different += a._sticks[0] != a._sticks[1]
    assert different


def test_a_person_on_the_controls_ends_the_orders():
    svc = ControlService.__new__(ControlService)
    svc.adapter = _adapter()
    svc._scene = {"id": "antagonist-walk", "kind": "training"}
    svc.adapter.set_random_orders(_cfg(), "walk")
    svc.set_sticks([0, 0], [0, 0])  # an idle page says nothing
    assert svc.adapter._orders and svc._scene
    svc.set_sticks([1, 0], [0, 0])
    assert svc.adapter._orders is None and svc._scene is None and svc.adapter._sticks[0] == (1.0, 0.0)


def test_weights_alone_become_arguments(tmp_path, monkeypatch):
    for cid, _, has in et.trainings():
        spec = et.experiment(cid).get("train")
        assert has and spec, f"{cid} has no TRAIN"
        if "{rewards}" in spec["argv"]:
            argv = [x for x in spec["argv"] if "{base" not in x]
            out, _, _ = et.resolve_command({**spec, "argv": argv}, python="python", rewards={"foot_slip": -2.0, "x": 0})
            assert out[-6:] == ["--reward_scale", "foot_slip", "-2", "--reward_scale", "x", "0"]
            assert "" not in et.resolve_command({**spec, "argv": argv}, python="python")[0]
