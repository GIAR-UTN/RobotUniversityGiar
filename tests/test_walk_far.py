"""The walk_far order (HandTargetCommand.give_far): the same point in both hands,
the robot ends up facing it, the farther out the faster.

    SIMULATOR=mjlab .venv-mjlab/bin/python -m pytest tests/test_walk_far.py -q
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

N = 256


@pytest.fixture(scope="module")
def env():
    from mjlab_tasks.antagonist.graft_policy import build
    e, _, _ = build(N, "cpu", 4, stage="walk_far")
    e.reset()
    yield e
    e.close()


def _pose(env, x=0.0, y=0.0, yaw=0.0):
    rob = env.scene["robot"]
    p = torch.zeros(N, 7)
    p[:, 0], p[:, 1], p[:, 2], p[:, 3], p[:, 6] = x, y, 0.75, math.cos(yaw / 2), math.sin(yaw / 2)
    rob.write_root_link_pose_to_sim(p)
    env.sim.forward()


def _order(env, deg, level, held, m=1.0):
    t = env.command_manager.get_term(mdp.COMMAND)
    f = lambda v: torch.full((N,), float(v))  # noqa: E731
    t.give_far(torch.arange(N), f(math.radians(deg)), f(level), f(m), torch.full((N,), held))
    t._update_command(None)
    return t


def _angle(t):
    c = t.command[0]
    return math.degrees(math.atan2(c[1], c[0]))


def test_samples_fill_the_far_band_with_twin_points(env):
    _pose(env)
    t = env.command_manager.get_term(mdp.COMMAND)
    t._resample_command(torch.arange(N))
    p, on = t.hand_points(), t.magnitude[:, 0] > 0
    lv = t.figure.level(p[..., 0], p[..., 1])[on]
    assert torch.allclose(p[:, 0], p[:, 1]) and torch.equal(t.magnitude[:, 0], t.magnitude[:, 1])
    assert lv.min() > 0.999 and lv.max() < t.figure.outer + 1e-3
    assert lv.min() < 1.1 and lv.max() > t.figure.outer - 0.1
    a = torch.atan2(p[on, 0, 1], p[on, 0, 0])
    assert all(((a > q) & (a < q + math.pi / 2)).sum() > 20 for q in (-math.pi, -math.pi / 2, 0, math.pi / 2))


def test_held_point_comes_to_the_front_as_the_robot_turns(env):
    _pose(env)
    t = _order(env, -90, t_outer(env), True)
    assert _angle(t) == pytest.approx(-90, abs=0.5) and math.degrees(t.turn_left()[0]) == pytest.approx(-90, abs=0.5)
    assert t.yaw_rate()[0] < -0.9 and t.walk_velocity()[0].norm() < 0.02  # first turn
    _pose(env, yaw=math.radians(-60))
    t._update_command(None)
    assert _angle(t) == pytest.approx(-30, abs=0.5)
    _pose(env, x=3.0, yaw=math.radians(-100))  # overshot, and somewhere else: still the same way
    t._update_command(None)
    assert _angle(t) == pytest.approx(10, abs=0.5)
    _pose(env, yaw=math.radians(-90))
    t._update_command(None)
    assert t.walk_velocity()[0].tolist() == pytest.approx([t.cfg.far_speed[1], 0.0], abs=0.02)
    assert mdp.walk_face(env)[0] == pytest.approx(1.0, abs=1e-3)


def t_outer(env):
    return env.command_manager.get_term(mdp.COMMAND).figure.outer


def test_the_farther_out_the_faster(env):
    _pose(env)
    o = t_outer(env)
    v = [float(_order(env, 0, lv, True).walk_velocity()[0, 0]) for lv in (1.02, (1 + o) / 2, o)]
    assert 0.15 < v[0] < 0.3 and v[0] < v[1] < v[2] and v[2] == pytest.approx(1.5, abs=0.02)


def test_spot_slows_down_and_stops_once_within_reach(env):
    _pose(env)
    t = _order(env, 0, t_outer(env), False)
    v = []
    for x in (0.0, 0.15, 0.30, 0.36):
        _pose(env, x=x)
        t._update_command(None)
        v.append(float(t.walk_velocity()[0].norm()))
    assert v[0] > v[1] > v[2] > 0.15 and v[3] == 0.0 and t.walk_left()[0] == 0.0


def test_stand_is_all_zeros(env):
    _pose(env)
    t = _order(env, 90, 1.3, True, m=0.0)
    assert t.command.abs().sum() == 0 and t.walk_velocity().abs().sum() == 0 and t.turn_left().abs().max() < 1e-5


def test_a_point_within_reach_is_no_order(env):
    _pose(env)
    t = _order(env, 0, t_outer(env), False)
    assert t.command[0, 3] == 1.0 and not mdp.resting(env).any()
    _pose(env, x=0.36)
    t._update_command(None)
    assert t.command.abs().sum() == 0 and mdp.resting(env).all()


def test_asymmetry_is_zero_for_a_mirrored_posture(env):
    rob = env.scene["robot"]
    names = list(rob.joint_names)
    q = torch.zeros(N, len(names))
    for i, n in enumerate(names):
        if n.startswith("left_") and "right_" + n[5:] in names:
            q[:, i] = 0.1
            q[:, names.index("right_" + n[5:])] = -0.1 if ("roll" in n or "yaw" in n) else 0.1
    rob.write_joint_state_to_sim(q, torch.zeros_like(q))
    env.sim.forward()
    assert mdp.asymmetry(env).max() < 1e-5
    q[:, names.index("left_knee_joint")] = 0.5
    rob.write_joint_state_to_sim(q, torch.zeros_like(q))
    env.sim.forward()
    assert mdp.asymmetry(env).min() > 0.05


def test_top_speed_orders_are_common_and_pull_from_below(env, monkeypatch):
    _pose(env)
    t = env.command_manager.get_term(mdp.COMMAND)
    t._resample_command(torch.arange(N))
    on = t.magnitude[:, 0] > 0
    edge = (t._lv[on, 0] >= t.figure.outer - 1e-4).float().mean()
    assert 0.2 < edge < 0.5
    _order(env, 0, t.figure.outer, True)
    v = lambda x: (monkeypatch.setattr(mdp, "_vel_heading", lambda e: torch.tensor([[x, 0.0]]).expand(N, 2)),  # noqa: E731
                   float(mdp.walk_track(env, 0.25, 0.4)[0]))[1]
    assert v(1.5) > 0.99 and v(1.0) == pytest.approx(0.5, abs=0.05) and v(1.2) > v(1.0) + 0.2
    _order(env, 0, 1.05, True)  # a slow order stays as strict as before
    assert v(0.8) < 0.05
