"""walk_point (walk and point): far, the legs; near, each hand goes to its own point.

    SIMULATOR=mjlab .venv-mjlab/bin/python -m pytest tests/test_walk_point.py -q
"""
import math
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("SIMULATOR", "mjlab")

import pytest

pytest.importorskip("mjlab")
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from mjlab_tasks.antagonist import mdp  # noqa: E402

N = 512


@pytest.fixture(scope="module")
def env():
    from mjlab_tasks.antagonist.graft_policy import build
    e, _, _ = build(N, "cpu", 4, stage="walk_point")
    e.reset()
    yield e
    e.close()


def _pose(env, x=0.0, yaw=0.0):
    p = torch.zeros(N, 7)
    p[:, 0], p[:, 2], p[:, 3], p[:, 6] = x, 0.78, math.cos(yaw / 2), math.sin(yaw / 2)
    env.scene["robot"].write_root_link_pose_to_sim(p)
    env.sim.forward()


def _place(env, deg, level, half_gap=0.1, mag=(1.0, 1.0), held=False, z=0.1):
    t = env.command_manager.get_term(mdp.COMMAND)
    f = lambda v: torch.full((N,), float(v))  # noqa: E731
    t.give_place(torch.arange(N), f(math.radians(deg)), f(level), torch.tensor([[half_gap, -half_gap]]).expand(N, 2),
                 torch.tensor([mag]).expand(N, 2), torch.full((N,), held))
    t.target_w[..., 2] = z
    t._update_command(None)
    return t


def test_scenes_cover_far_near_one_hand_and_stand_in_the_low_slice(env):
    _pose(env)
    t = env.command_manager.get_term(mdp.COMMAND)
    t._resample_command(torch.arange(N))
    on = t.magnitude > 0
    lv = t.figure.level(*t.hand_points().unbind(-1))
    share = lambda m: float(m.float().mean())  # noqa: E731
    assert 0.08 < share(~on.any(-1)) < 0.25 and 0.05 < share(on[:, 0] ^ on[:, 1]) < 0.35
    assert 0.08 < share((lv < 1.0).all(-1) & on.any(-1)) < 0.5 and share(t.carried) > 0.1
    z = t.target_w[..., 2][on]
    assert 0.0 <= z.min() and z.max() <= 0.2 + 1e-6 and z.std() > 0.04


def test_left_point_is_to_the_left_once_it_faces_the_place(env):
    for deg in (0, 90, 180, -135):
        _pose(env)
        t = _place(env, deg, 0.9)
        _pose(env, yaw=math.radians(deg))
        p = t.hand_points()[0]
        assert p[0, 1] == pytest.approx(0.1, abs=0.01) and p[1, 1] == pytest.approx(-0.1, abs=0.01)
        assert abs(float(t.heading_error()[0])) < 0.02


def test_command_goes_on_inside_the_green_zone(env):
    _pose(env)
    t = _place(env, 0, 0.8)
    c = t.command[0]
    assert c[3] == 1 and c[7] == 1 and c[0] == pytest.approx(0.8 * t.figure.reach[0], abs=0.01)
    assert c[2] == pytest.approx(0.1 - 0.78, abs=0.01)  # z is a real height


def test_share_and_asked_speed_are_continuous_from_far_to_near(env):
    _pose(env)
    sh, v = [], []
    levels = torch.linspace(1.55, 0.5, 60)
    for lv in levels:
        t = _place(env, 0, float(lv), half_gap=0.0)
        sh.append(float(t.hand_share()[0, 0])), v.append(float(t.walk_velocity()[0, 0]))
    assert sh[0] == 0 and sh[-1] == 1 and v[0] > 1.4 and v[-1] == 0
    assert all(0 <= b - a < 0.15 for a, b in zip(sh, sh[1:])) and all(0 <= a - b < 0.08 for a, b in zip(v, v[1:]))


def test_twin_points_do_not_ask_the_hands_to_collide(env):
    _pose(env)
    t = _place(env, 0, 0.8, half_gap=0.0)
    a = t.aim_w()[0]
    assert float(a[0, 1] - a[1, 1]) == pytest.approx(0.14, abs=1e-3)
    t = _place(env, 0, 0.8, half_gap=0.15)
    assert torch.allclose(t.aim_w(), t.target_w)
    t = _place(env, 0, 0.8, half_gap=0.0, mag=(1.0, 0.0))
    assert torch.allclose(t.aim_w(), t.target_w)


def test_each_hand_is_paid_for_its_own_point(env, monkeypatch):
    _pose(env)
    t = _place(env, 0, 0.8)
    aim = t.aim_w().clone()
    r = {}
    for name, palms in (("own", aim), ("swapped", aim.flip(1)), ("near", aim + torch.tensor([0.0, 0.0, 0.3]))):
        monkeypatch.setattr(t, "palm_pos_w", lambda p=palms: p)
        r[name] = float(mdp.point_reach(env, 0.1)[0])
    assert r["own"] == pytest.approx(1.0, abs=1e-3) and r["own"] > r["swapped"] > r["near"]
    t = _place(env, 0, 0.8, mag=(1.0, 0.0))
    monkeypatch.setattr(t, "palm_pos_w", lambda: torch.stack([aim[:, 0], aim[:, 1] + 1.0], 1))
    assert float(mdp.point_reach(env, 0.1)[0]) == pytest.approx(1.0, abs=1e-2)


def test_hand_direction(env, monkeypatch):
    _pose(env)
    t = _place(env, 0, 0.8)
    q, palm = t.robot.data.body_link_quat_w[:, t._palm_ids], t.palm_pos_w()
    from mjlab.utils.lab_api.math import quat_apply
    ahead = quat_apply(q.reshape(-1, 4), torch.tensor([0.0, 0.0, 0.3]).expand(2 * N, 3)).view(N, 2, 3)
    monkeypatch.setattr(t, "aim_w", lambda: palm + ahead)
    assert torch.allclose(mdp.point_cos(env), torch.ones(N, 2), atol=1e-3)


def test_still_means_no_order_or_at_the_place(env):
    _pose(env)
    _place(env, 0, 0.6)
    assert mdp._nothing_to_walk(env).all() and not mdp.no_order(env).any()
    _place(env, 180, 0.6)
    assert not mdp._nothing_to_walk(env).any()  # it must step to turn
    _place(env, 0, 1.3)
    assert not mdp._nothing_to_walk(env).any()
    _place(env, 0, 1.3, mag=(0.0, 0.0))
    assert mdp._nothing_to_walk(env).all() and mdp.no_order(env).all()


def test_upright_matches_mjlab(env):
    from mjlab.managers.scene_entity_config import SceneEntityCfg
    robot = env.scene["robot"]
    ids, _ = robot.find_bodies(("torso_link",))
    a = SceneEntityCfg("robot", body_names=("torso_link",))
    a.body_ids = ids
    up = mdp.torso_upright(env, 0.447, a)
    from mjlab.utils.lab_api.math import quat_apply_inverse
    g = quat_apply_inverse(robot.data.body_link_quat_w[:, ids[0]], torch.tensor([0.0, 0.0, -1.0]).expand(N, 3))
    assert torch.allclose(up, torch.exp(-g[:, :2].square().sum(-1) / 0.447**2), atol=1e-5)


def test_height_is_tall_in_the_blue_and_the_points_in_the_green(env):
    _pose(env)                                           # pelvis at 0.78 m
    for deg in (0, 180):
        for z in (0.1, 0.8):
            t = _place(env, deg, 1.1, held=True, z=z)
            assert torch.allclose(t.asked_height(), torch.full((N,), 0.72))
            assert torch.allclose(mdp.height_for_point(env), torch.ones(N))
    t = _place(env, 0, 0.9)                              # green and low, still walking: down
    assert torch.allclose(t.asked_height(), torch.full((N,), 0.36)) and (t.walk_left() > 0).all()
    assert (mdp.height_for_point(env) == 0).all()
    t = _place(env, 0, 0.9, z=0.8)                       # green and high: stay tall
    assert torch.allclose(t.asked_height(), torch.full((N,), 0.72))
    _place(env, 0, 1.4, mag=(0.0, 0.0))
    assert (mdp.height_for_point(env) == 0).all()


def test_approach_is_held_then_left_in_the_world(env):
    _pose(env)
    t = _place(env, 0, 1.5, held=True)
    assert torch.isinf(t.plant_in).all()                 # a stick never lets go by itself
    t.plant_in[:] = 2.5 * env.step_dt
    for k, held in enumerate((True, True, False)):
        _pose(env, x=0.1 * (k + 1))
        before = t.target_w.clone()
        t._update_command(None)
        assert bool(t.carried.all()) == held and torch.allclose(t.target_w, before, atol=1e-4) != held
    t._resample_command(torch.arange(N))
    a = torch.isfinite(t.plant_in)
    assert 0.3 < float(a.float().mean()) < 0.6 and t.carried[a].all()
    assert (t.time_left[a] - t.plant_in[a] >= 5.0 - 1e-3).all()


def test_order_fit_sizes_each_order_to_its_settling_time(env):
    """José, 2026-12-09: train the transient -- an order lasts a + b x d0 + hold (plus the hold
    of an approach), d0 = farthest hand to its point when it is given; off by default."""
    _pose(env)
    t = env.command_manager.get_term(mdp.COMMAND)
    cfg, ids = t.cfg, torch.arange(N)
    assert cfg.order_fit is None
    try:
        cfg.order_fit, cfg.rel_order_fit = (1.0, 2.0, 0.5), 1.0
        t.time_left[:] = 99.0
        t._resample_command(ids)
        on = t.magnitude > 0
        d0 = torch.where(on, t.aim_error(), torch.zeros_like(t.aim_error())).amax(-1)
        plant = torch.where(torch.isfinite(t.plant_in), t.plant_in, torch.zeros_like(d0))
        assert torch.allclose(t.time_left, plant + 1.0 + 2.0 * d0 + 0.5, atol=1e-4)
        assert (t.time_left < 99.0).all() and float(d0.max()) > 0.5   # far points take longer
        cfg.rel_order_fit = 0.0                                       # none sized: lengths untouched
        t.time_left[:] = 99.0
        t._resample_command(ids)
        a = torch.isfinite(t.plant_in)                                # approach keeps hold + stay
        assert (t.time_left[~a] == 99.0).all() and (t.time_left[a] - t.plant_in[a] >= 5.0 - 1e-3).all()
    finally:
        cfg.order_fit, cfg.rel_order_fit = None, 0.7


def test_touch_needs_the_place_stillness_and_the_hand(env, monkeypatch):
    _pose(env)
    env.scene["robot"].write_root_link_velocity_to_sim(torch.zeros(N, 6))
    env.sim.forward()
    t = _place(env, 0, 0.6)
    aim = t.aim_w().clone()
    monkeypatch.setattr(t, "palm_pos_w", lambda: aim)
    assert float(mdp.point_touch(env).mean()) > 0.95
    monkeypatch.setattr(t, "palm_pos_w", lambda: aim + torch.tensor([0.0, 0.0, 0.2]))
    assert 0.1 < float(mdp.point_touch(env).mean()) < 0.4      # felt from 20 cm away
    t = _place(env, 0, 1.3)
    monkeypatch.setattr(t, "palm_pos_w", lambda: t.aim_w())
    assert (mdp.point_touch(env) == 0).all()


def test_points_brought_to_the_hands(env):
    """José, 2026-12-10: like a baby learning to grab -- points right by each hand, mostly above
    it, dense near it, fixed-length orders; off by default."""
    _pose(env)
    t = env.command_manager.get_term(mdp.COMMAND)
    cfg, ids = t.cfg, torch.arange(N)
    assert cfg.rel_hand_near == 0.0
    stand0, z0 = cfg.rel_stand, cfg.walk_z
    try:
        cfg.rel_hand_near, cfg.rel_stand, cfg.walk_z = 1.0, 0.0, (0.0, 1.2)  # point_volume's heights
        hands = t.reach_pos_w().clone()
        t._resample_command(ids)
        on = t.magnitude > 0
        assert on.any(-1).all()                                    # every order has a point
        gap = t.target_w - hands
        dist = gap.norm(dim=-1)[on]
        assert float(dist.median()) < 0.2 and float((dist < 0.45).float().mean()) > 0.9
        up = (gap[..., 2] > 0)[on].float().mean()
        assert 0.6 < float(up) < 0.9                               # more above than below
        assert torch.allclose(t.time_left, torch.full_like(t.time_left, cfg.hand_near_s))
        assert torch.isinf(t.plant_in).all() and not t.carried.any()
    finally:
        cfg.rel_hand_near, cfg.rel_stand, cfg.walk_z = 0.0, stand0, z0


def test_brake_slows_the_asked_speed_near_the_end(env):
    """José, 2026-12-10: far orders asked 1.5 m/s at the blue's edge, 0.34 m before the green
    asked 0.2: it overshot. With brake_decel, v <= sqrt(2 a d_left)."""
    _pose(env)
    t = _place(env, 0, 1.1)                                  # just outside the green
    cfg = t.cfg
    free = t.walk_velocity().norm(dim=-1)
    try:
        cfg.brake_decel = 0.8
        v = t.walk_velocity().norm(dim=-1)
        cap = (2 * 0.8 * t.walk_left()).sqrt()
        assert (v <= cap + 1e-5).all() and (v <= free + 1e-6).all()
    finally:
        cfg.brake_decel = None
