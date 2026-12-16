"""The web's sim env is the active policy's training stage (docs/web_architecture_review.md F1):
the driver builds it for that stage, and picking a policy of another stage relaunches it."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("mjlab")

from legged_gym.control.service import ControlService  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def driver():
    spec = importlib.util.spec_from_file_location(
        "rugiar_driver_mjlab_stage", REPO / "legged_gym" / "scripts" / "rugiar_driver_mjlab.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _policy(tmp_path, name, stage):
    d = tmp_path / name
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"task": "Rugiar-G1Edu-Antagonist", "stage": stage}))
    return str(d / "policy.onnx")


def _cli(**kw):
    base = dict(task="Rugiar-G1Edu-Antagonist", stage=None, active=None, viser_port=9021, ramp_ticks=15,
                control_port=9017, token=None, scenario="default", scenario_option=None,
                motion_file="clip.npz")
    base.update(kw)
    return argparse.Namespace(**base)


def test_env_stage_is_the_active_policys(driver, tmp_path):
    paths = {"a": _policy(tmp_path, "a", "walk_far"), "b": _policy(tmp_path, "b", "point_volume")}
    assert driver._stage_for_active_policy(_cli(active="b"), paths) == "point_volume"
    assert driver._stage_for_active_policy(_cli(), paths) == "walk_far"  # first = default active
    assert driver._stage_for_active_policy(_cli(stage="walk", active="b"), paths) == "walk"  # flag wins
    assert driver._stage_for_active_policy(_cli(task="Rugiar-G1-Mimic", active="b"), paths) is None


def test_stage_env_has_the_stage_rewards(driver):
    cfg = driver._stage_cfg_builder("Rugiar-G1Edu-Antagonist")(play=True, stage="point_volume")
    assert "touch_bonus" in cfg.rewards and cfg.episode_length_s == 10.0


def test_stage_relaunch_keeps_ports_clip_and_names_the_policy(driver):
    argv = driver._argv_for_stage_switch(_cli(), "point_volume", "v6")
    s = " ".join(argv)
    assert "--control_port 9017" in s and "--viser_port 9021" in s and "--motion_file clip.npz" in s
    assert argv[-4:] == ["--stage", "point_volume", "--active", "v6"]


class _P:
    def __init__(self, stage):
        self.stage = stage


class _Sup:
    def __init__(self):
        self.policies = {"v6": _P("point_volume"), "far": _P("walk_far"), "old": _P("")}
        self.switched = None

    def request_switch(self, name):
        self.switched = name
        return True


class _Safety:
    tripped = False


def _svc():
    s = object.__new__(ControlService)
    s.supervisor, s.safety, s.env_stage, s.stage_switch_requested = _Sup(), _Safety(), "point_volume", None
    return s


def test_same_stage_switches_in_place():
    s = _svc()
    assert s.request_switch("v6") and s.supervisor.switched == "v6" and s.stage_switch_requested is None


def test_other_stage_asks_for_a_relaunch():
    s, asked = _svc(), []
    s._stage_cfg = lambda task, stage: asked.append(stage)
    assert s.request_switch("far")
    assert asked == ["walk_far"]  # a stage this code does not know raises here, with the server still up
    assert s.stage_switch_requested == ("walk_far", "far") and s.supervisor.switched is None


def test_no_relaunch_without_a_stage_or_while_tripped():
    s = _svc()
    s.request_switch("old")
    assert s.supervisor.switched == "old" and s.stage_switch_requested is None
    s = _svc()
    s.safety.tripped = True
    s.request_switch("far")
    assert s.stage_switch_requested is None and s.supervisor.switched == "far"


def test_no_relaunch_while_a_create_policy_job_would_be_lost():
    from types import SimpleNamespace as N
    s = _svc()
    s._stage_cfg = lambda task, stage: None
    s.training = N(jobs={"1": N(policy_name="mine", status="running")})
    with pytest.raises(ValueError, match="mine"):
        s.request_switch("far")
    assert s.stage_switch_requested is None
