"""Two sticks, one point per hand (antagonist family): the banded ellipse's
geometry, the adapter's stick -> command mapping and the service surface.

    SIMULATOR=mjlab .venv-mjlab/bin/python -m pytest tests/test_two_sticks.py -q
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("SIMULATOR", "mjlab")

import pytest

pytest.importorskip("mjlab")

import torch  # noqa: E402

import mjlab_tasks  # noqa: E402,F401 - registers the Rugiar-* tasks
from legged_gym.control.mjlab_adapter import MjlabWalkTargetAdapter, adapter_for_env  # noqa: E402
from legged_gym.control.service import ControlService  # noqa: E402
from mjlab_tasks.antagonist.reach_zones import FIGURE  # noqa: E402


def test_figure_geometry():
    fig = FIGURE
    assert 0 < fig.inner < 1 < fig.outer
    assert fig.from_stick(0.0, 0.0) is None
    for s in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1)):
        x, y = fig.from_stick(*s)
        assert fig.level(x, y) == pytest.approx(fig.outer)  # full deflection = the edge, diagonals too
        assert fig.zone(x, y) == "far"
        assert x * s[1] == pytest.approx(y * s[0])           # same direction as the stick
    x, y = fig.from_stick(0.1, 0.0)
    assert fig.zone(x, y) == "reach"                         # never inside the torso
    assert fig.level(*fig.clamp(9.0, 2.0)) == pytest.approx(fig.outer)
    assert fig.clamp(0.1, 0.1) == (0.1, 0.1)


@pytest.fixture(scope="module")
def adapter():
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks import registry

    cfg = registry.load_env_cfg("Rugiar-G1Edu-Antagonist", play=True)
    cfg.scene.num_envs = 1
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    env.reset()
    a = adapter_for_env(env)
    assert isinstance(a, MjlabWalkTargetAdapter)
    assert a.walk_target["stick_zone"] == "far"
    a.set_stick_zone("all")  # what most tests here use: one stick goes over the whole figure
    yield a
    env.close()


def _command(a):
    term = a._term()
    term._update_command(None)
    return term.command[0].view(2, 4)


def _points(a):
    return a._term().hand_points()[0]


def test_each_stick_places_its_own_hand(adapter):
    fig = adapter._term().figure
    adapter.set_sticks([1, 0], [0, -1])
    c = _points(adapter)
    assert c[0, :2].tolist() == pytest.approx([fig.reach[0] * fig.outer, 0.0], abs=1e-4)
    assert c[1, :2].tolist() == pytest.approx([0.0, -fig.reach[1] * fig.outer], abs=1e-4)
    v = adapter._term().walk_velocity()[0]
    assert v[0] > 0 and v[1] < 0  # walks between the two


def test_raw_points_reach_the_policy_without_the_bridge(adapter, monkeypatch):
    monkeypatch.setattr(MjlabWalkTargetAdapter, "BRIDGE_M", None)
    adapter.set_sticks([1, 0], [0, 0])
    c = _command(adapter)
    assert c[0, :2].tolist() == pytest.approx(_points(adapter)[0].tolist(), abs=1e-4)
    assert c[0, 3] == 1.0 and c[1].abs().sum() == 0


def test_bridge_sends_the_order_todays_policies_know(adapter):
    adapter.set_sticks([1, 0], [0, 0])  # one hand only
    c = _command(adapter)
    assert torch.equal(c[0], c[1])
    assert c[0, :2].tolist() == pytest.approx([1.0, 0.0], abs=1e-4)
    assert c[0, 2] < -0.5 and c[0, 3] == 1.0
    adapter.set_sticks([0, 1], [0, -1])  # the points cancel out: stay
    assert _command(adapter).abs().sum() == 0
    adapter.set_walk_target(0.5, 0.0)    # a fixed point is sent as it is
    assert _command(adapter)[0, 0].item() == pytest.approx(0.5, abs=1e-4)


def test_a_released_stick_does_not_pull_the_goal(adapter):
    fig = adapter._term().figure
    adapter.set_sticks([1, 0], [0, 0])
    assert adapter._term().walk_vector()[0].tolist() == pytest.approx([fig.reach[0] * fig.outer, 0.0], abs=1e-4)
    assert adapter.walk_target["hands"][1] is None
    assert adapter.walk_target["magnitude"] == 1.0


def test_within_reach_is_shown_but_does_not_walk(adapter):
    adapter.set_sticks([0.2, 0], [0.2, 0])
    assert _command(adapter).abs().sum() == 0
    assert adapter._term().walk_velocity().abs().sum() == 0
    assert [h["zone"] for h in adapter.walk_target["hands"]] == ["reach", "reach"]


def test_velocity_clients_still_drive_both_hands_together(adapter):
    adapter.set_sticks([1, 0], [0, 1])
    adapter.set_command(0.3, 0.0, 0.0)
    c = _command(adapter)
    assert torch.equal(c[0], c[1])
    assert c[0, 3].item() == pytest.approx(0.3)
    adapter.set_command(0.0, 0.0, 0.0)
    assert _command(adapter).abs().sum() == 0


def _turn_robot(a, deg):
    """Yaw the robot in place."""
    import math
    rob, q = a.env.scene["robot"], math.radians(deg) / 2
    from mjlab.utils.lab_api.math import quat_mul
    pose = torch.cat([rob.data.root_link_pos_w, quat_mul(torch.tensor([[math.cos(q), 0.0, 0.0, math.sin(q)]]),
                                                         rob.data.root_link_quat_w)], -1)
    rob.write_root_link_pose_to_sim(pose)
    a.env.sim.forward()


def test_two_point_policy_turns_the_angle_between_the_sticks(adapter):
    import math
    ang = lambda p: round(math.degrees(math.atan2(p[1], p[0])))  # noqa: E731
    adapter.set_policy_stage("walk_two")
    try:
        adapter.set_sticks([0, 1], [1, 0])  # L left, R ahead
        c = _command(adapter)
        assert (ang(c[0]), ang(c[1])) == (90, 0) and adapter.walk_target["turn_deg"] == 90
        _turn_robot(adapter, 60)
        adapter.before_step()               # every tick: must not start the turn again
        adapter.set_sticks([0.02, 0.97], [0.98, 0])
        c = _command(adapter)
        assert (ang(c[0]), ang(c[1])) == (30, 0) and adapter.walk_target["turn_deg"] == 30
        _turn_robot(adapter, 30)
        c = _command(adapter)
        assert abs(ang(c[0])) <= 1 and adapter.walk_target["turn_deg"] == 0
        assert adapter._term().walk_velocity()[0, 0] > 0.8  # done: walks ahead
        adapter.set_sticks([1, 0], [0, -1])  # new order, from here
        assert adapter.walk_target["turn_deg"] == -90
        adapter.set_sticks([1, 0], [0, 0])   # one hand: no turn, that point alone
        c = _command(adapter)
        assert adapter.walk_target["turn_deg"] == 0 and c[0, 3] == 1.0 and c[1].abs().sum() == 0
        adapter.set_sticks([0, 0], [0, 0])
        assert _command(adapter).abs().sum() == 0
    finally:
        adapter.set_policy_stage("walk")
    assert adapter.walk_target["turn_deg"] is None


def test_far_policy_each_stick_places_its_own_point(adapter):
    import math
    ang = lambda p: round(math.degrees(math.atan2(p[1], p[0])))  # noqa: E731
    adapter.set_policy_stage("walk_far")
    try:
        adapter.set_sticks([0, 0], [0, -1])    # one hand: the other has no point
        c = _command(adapter)
        assert ang(c[1]) == -90 and c[0].abs().sum() == 0 and adapter.walk_target["hands"][0] is None
        adapter.set_sticks([0, 0], [0, 0])
        adapter.set_sticks([1, 0], [0, -1])    # each its own, in the command and on the map
        c, h = _command(adapter), adapter.walk_target["hands"]
        assert (ang(c[0]), ang(c[1])) == (0, -90) and c[:, 3].tolist() == [1.0, 1.0]
        assert h[0]["x"] > 0.9 and h[1]["y"] < -1.2
        _turn_robot(adapter, -30)
        adapter.set_sticks([0, 1], [0, -1])    # the left stick moves, the right point stays where it was
        c = _command(adapter)
        assert (ang(c[0]), ang(c[1])) == (90, -60)
        adapter.set_sticks([0, 0], [0, 0])
        adapter.set_sticks([0, -1], [0, -1])   # both the same: what it was trained on
        c = _command(adapter)
        assert torch.equal(c[0], c[1]) and ang(c[0]) == -90 and adapter.walk_target["turn_deg"] == -90
        _turn_robot(adapter, -70)
        adapter.before_step()                # held: must not start the turn again
        assert ang(_command(adapter)[0]) == -20 and adapter.walk_target["turn_deg"] == -20
        _turn_robot(adapter, -20)
        fast = adapter._term().walk_velocity()[0, 0].item()
        adapter.set_sticks([0, -0.7], [0, -0.7])  # same way, pushed less: slower, no new turn
        _command(adapter)
        assert adapter.walk_target["turn_deg"] == 0 and 0 < adapter._term().walk_velocity()[0, 0].item() < fast
        adapter.set_sticks([0, -0.2], [0, -0.2])  # within reach: shown, not sent
        assert _command(adapter).abs().sum() == 0
        adapter.set_command(0.0, 0.4, 0.0)     # a velocity client
        assert ang(_command(adapter)[0]) == 90
        _turn_robot(adapter, 60)
        adapter.before_step()
        assert ang(_command(adapter)[0]) == 30
        adapter.set_walk_target(-0.8, 0.0)     # a fixed spot behind
        assert abs(ang(_command(adapter)[0])) == 180 and abs(adapter.walk_target["turn_deg"]) == 180
        adapter.set_sticks([0, 0], [0, 0])
        assert _command(adapter).abs().sum() == 0
    finally:
        adapter.set_policy_stage("walk")


def test_point_policy_gets_the_green_points_too(adapter):
    term = adapter._term()
    adapter.set_policy_stage("walk_point")
    try:
        adapter.set_sticks([0.2, 0], [0.2, 0])           # within reach: sent, and fixed in the world
        c = _command(adapter)
        assert c[:, 3].tolist() == [1.0, 1.0] and not term.carried.any()
        assert term.target_w[0, 0, 2].item() == pytest.approx(adapter.POINT_Z)
        w = term.target_w.clone()
        _turn_robot(adapter, 20)
        adapter.before_step()
        assert torch.allclose(term.target_w, w)
        adapter.set_sticks([1, 0], [1, 0])               # far: held, as in walk_far
        assert term.carried.all() and term.walk_velocity()[0].norm() > 1.0
        adapter.set_sticks([0, 0], [0, 0])
        assert _command(adapter).abs().sum() == 0
        adapter.set_hand_point("both", 0.5, 0.0)         # a click: 20 cm between the hands
        p = _points(adapter)
        assert p[0].tolist() == pytest.approx([0.5, 0.1], abs=1e-3) and p[1].tolist() == pytest.approx([0.5, -0.1], abs=1e-3)
        adapter.set_hand_point("right", 0.4, -0.3, 0.2)  # the left one stays
        p = _points(adapter)
        assert p[0].tolist() == pytest.approx([0.5, 0.1], abs=1e-3) and p[1].tolist() == pytest.approx([0.4, -0.3], abs=1e-3)
        assert term.target_w[0, :, 2].tolist() == pytest.approx([0.1, 0.2])
        adapter.set_sticks([0, 0], [0, 0])               # idle sticks leave them there
        adapter.before_step()
        assert _command(adapter)[:, 3].tolist() == [1.0, 1.0] and adapter.walk_target["hands"][0]["palm_m"] > 0
        adapter.set_hand_point("left")
        assert _command(adapter)[:, 3].tolist() == [0.0, 1.0]
        adapter.set_hand_point("both")
        assert _command(adapter).abs().sum() == 0
        with pytest.raises(ValueError):
            adapter.set_hand_point("both", float("nan"))
        adapter.set_sticks([0.2, 0], [0.2, 0])           # L/R on the gamepad: the height of the points
        adapter.set_point_height(0.3)
        assert term.target_w[0, :, 2].tolist() == pytest.approx([0.3, 0.3]) and adapter.walk_target["point_z"] == 0.3
        adapter.set_sticks([0.2, 0.1], [0.2, -0.1])      # a new order keeps the height asked
        assert term.target_w[0, :, 2].tolist() == pytest.approx([0.3, 0.3])
        adapter.set_hand_point("left", 0.5, 0.1)         # and so does a point given with no z
        assert term.target_w[0, 0, 2].item() == pytest.approx(0.3)
        adapter.set_point_height(-1.0)
        assert adapter.walk_target["point_z"] == adapter.POINT_Z_RANGE[0]
        with pytest.raises(ValueError):
            adapter.set_point_height(float("nan"))
        adapter.set_point_height(adapter.POINT_Z)
        adapter.set_sticks([0, 0], [0, 0])
        adapter.set_hand_point("both")
    finally:
        adapter.set_policy_stage("walk")
    assert term.cfg.stop_level == 1.0 and not term.cfg.walk_point
    with pytest.raises(ValueError):
        adapter.set_hand_point("both", 0.5)


def test_random_points_in_the_cylinder(adapter):
    term, fig = adapter._term(), FIGURE
    with pytest.raises(ValueError):
        adapter.set_random_points(True)                  # walk: no hand points
    adapter.set_policy_stage("point_volume")
    try:
        for _ in range(40):
            adapter.set_random_points(True, z_max=0.8)
            r = adapter.walk_target["random"]
            x, y, z = r["point"]
            assert fig.inner * 0.98 <= fig.level(x, y) <= fig.outer * 1.01 and 0.0 <= z <= 0.8
            assert term.target_w[0, :, 2].tolist() == pytest.approx([z, z], abs=1e-3)
            mags = _command(adapter)[:, 3].tolist()           # each hand a ball of its own size
            assert all(adapter.RANDOM_SIZES[0] - 1e-6 <= m <= 1.0 for m in mags)
            assert [h["size_m"] for h in adapter.walk_target["hands"]] == pytest.approx([m * adapter.OBJECT_RADIUS for m in mags], abs=1e-3)
            assert term.walk_magnitude()[0].item() == 1.0     # the size is not a speed
        adapter.set_hand_point("left", 0.4, 0.1, 0.3, size=0.03)
        assert _command(adapter)[0, 3].item() == pytest.approx(0.5) and term.cfg.reach_frame == "fingertips"
        adapter.set_random_points(True, z_max=0.8)
        first = adapter.walk_target["random"]["point"]
        r = adapter.walk_target["random"]                   # the order lasts a + b x d0 + hold
        assert r["fit"] == {"a": 1.34, "b": 2.29, "hold": 1.0}
        assert r["order_s"] == pytest.approx(1.34 + 2.29 * r["d0"] + 1.0, abs=0.02)
        adapter.set_order_fit(0.0, 0.0, 3 * adapter.env.step_dt)   # a short order: a miss, the next comes
        assert adapter.walk_target["random"]["order_s"] == pytest.approx(3 * adapter.env.step_dt, abs=0.01)
        for _ in range(4):
            adapter.before_step()
        r = adapter.walk_target["random"]
        assert r["missed"] == 1 and r["n"] == 2 and r["point"] != first
        adapter.RANDOM_TOUCH_M = 10.0                       # reached at once, the next when the order ends
        for _ in range(4):
            adapter.before_step()
        r = adapter.walk_target["random"]
        assert r["touched"] >= 1 and r["n"] >= 3 and r["mean_time_s"] is not None
        with pytest.raises(ValueError):
            adapter.set_order_fit(a=float("nan"))
        adapter.set_order_fit(b=99.0)                       # clamped, the others kept
        assert adapter.order_fit["b"] == adapter.ORDER_FIT_LIMITS[1] and adapter.order_fit["a"] == 0.0
        adapter.set_order_fit(*adapter.SETTLE_FIT, adapter.ORDER_HOLD_S)
        adapter.set_sticks([0.3, 0], [0, 0])                # a hand on the sticks ends it
        assert adapter.walk_target["random"] is None
        hands = term.reach_pos_w()[0].clone()                # the baby run's scene: by each hand, 3 s
        adapter.set_random_points(True, z_max=1.2, near_hands=True)
        r = adapter.walk_target["random"]
        assert r["near_hands"] and r["order_s"] == adapter.HAND_NEAR_S
        assert float((term.target_w[0] - hands).norm(dim=-1).max()) < 0.6
        adapter.set_random_points(True)
        assert not adapter.walk_target["random"]["near_hands"]
        adapter.set_random_points(False)
        assert adapter.walk_target["random"] is None and _command(adapter).abs().sum() == 0
        adapter.set_policy_stage("walk_point")            # back to a palm, unit magnitudes
        assert term.cfg.object_radius == 0 and term.cfg.reach_frame == "palm"
    finally:
        for k in ("RANDOM_TOUCH_M",):
            adapter.__dict__.pop(k, None)
        adapter.set_sticks([0, 0], [0, 0])
        adapter.set_policy_stage("walk")


def test_the_sticks_stay_in_the_chosen_zone(adapter):
    term = adapter._term()
    adapter.set_policy_stage("walk_point")
    try:
        for zone, carried in (("far", True), ("reach", False)):
            adapter.set_stick_zone(zone)
            for d in (0.1, 0.5, 1.0):
                adapter.set_sticks([-d, 0], [0, d])
                assert [h["zone"] for h in adapter.walk_target["hands"]] == [zone, zone]
                assert bool(term.carried.all()) == carried
        with pytest.raises(ValueError):
            adapter.set_stick_zone("blue")
    finally:
        adapter.set_sticks([0, 0], [0, 0])
        adapter.set_stick_zone("all")
        adapter.set_policy_stage("walk")


def test_service_surface(adapter):
    svc = ControlService.__new__(ControlService)
    svc.adapter = adapter
    svc.set_sticks([1, 0], [1, 0])
    assert _points(adapter)[0, 0].item() == pytest.approx(FIGURE.reach[0] * FIGURE.outer, abs=1e-4)
    with pytest.raises(ValueError):
        svc.set_sticks([float("nan"), 0], [0, 0])
    svc.adapter = object()
    with pytest.raises(NotImplementedError):
        svc.set_sticks([0, 0], [0, 0])
    with pytest.raises(NotImplementedError):
        svc.set_point_height(0.1)
    with pytest.raises(NotImplementedError):
        svc.set_random_points(True)
    with pytest.raises(NotImplementedError):
        svc.set_order_fit(1.0, 2.0, 0.5)
