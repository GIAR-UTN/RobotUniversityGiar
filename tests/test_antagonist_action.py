"""Unit tests for the antagonist family's muscle decode (no simulator)."""
import os

import pytest

pytest.importorskip("mjlab")
os.environ.setdefault("SIMULATOR", "mjlab")

import torch  # noqa: E402

from mjlab_tasks.antagonist.antagonist_action import decode, encode_home  # noqa: E402


def _limits(n=5):
    torch.manual_seed(0)
    lo = -torch.rand(n) * 2
    hi = torch.rand(n) * 2 + 0.1
    return (lo + hi) / 2, (hi - lo) / 2


def test_equal_muscles_hold_mid_range():
    mid, half = _limits()
    for v in (-3.0, 0.0, 2.5):
        raw = torch.full((3, 10), v)
        assert torch.allclose(decode(raw, mid, half), mid.expand(3, -1), atol=1e-6)


def test_full_contraction_reaches_the_limits():
    mid, half = _limits()
    ag = torch.stack([torch.full((5,), 30.0), torch.full((5,), -30.0)], -1).reshape(10)
    ant = torch.stack([torch.full((5,), -30.0), torch.full((5,), 30.0)], -1).reshape(10)
    assert torch.allclose(decode(ag, mid, half), mid + half, atol=1e-5)
    assert torch.allclose(decode(ant, mid, half), mid - half, atol=1e-5)


def test_agonist_raises_antagonist_lowers():
    mid, half = _limits()
    base = torch.zeros(10)
    up = base.clone(); up[0::2] += 0.5
    down = base.clone(); down[1::2] += 0.5
    assert (decode(up, mid, half) > mid).all()
    assert (decode(down, mid, half) < mid).all()


def test_encode_home_round_trip():
    mid, half = _limits()
    home = mid + half * torch.linspace(-0.9, 0.9, 5)
    raw = encode_home(home, mid, half)
    assert raw.shape == (10,)
    assert torch.allclose(raw[0::2], -raw[1::2])  # symmetric co-contraction
    assert torch.allclose(decode(raw, mid, half), home, atol=1e-5)


def _walk_cmd(rel, magnitude):
    """A HandTargetCommand with only what walk_velocity() reads."""
    from mjlab_tasks.antagonist.target_command import HandTargetCommand, HandTargetCommandCfg

    cmd = HandTargetCommand.__new__(HandTargetCommand)
    cmd.cfg = HandTargetCommandCfg(resampling_time_range=(4.0, 8.0), walk_axis=True)
    cmd.magnitude = torch.tensor(magnitude).unsqueeze(-1).expand(-1, 2)
    cmd.walk_vector = lambda: torch.tensor(rel)
    return cmd


def test_walk_cursor_direction_and_speed():
    # far point ahead / behind / left, full magnitude -> each direction's top speed
    v = _walk_cmd([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]], [1.0, 1.0, 1.0]).walk_velocity()
    assert torch.allclose(v, torch.tensor([[1.0, 0.0], [-0.6, 0.0], [0.0, 0.4]]), atol=1e-5)
    # magnitude scales the speed
    v = _walk_cmd([[1.0, 0.0]], [0.5]).walk_velocity()
    assert torch.allclose(v, torch.tensor([[0.5, 0.0]]), atol=1e-5)


def test_walk_cursor_slows_and_stops_on_the_point():
    v = _walk_cmd([[0.3, 0.0], [0.05, 0.0], [0.0, 0.0]], [1.0, 1.0, 1.0]).walk_velocity()
    assert torch.allclose(v[0], torch.tensor([1.5 * 0.2, 0.0]), atol=1e-5)  # gain x (dist - deadband)
    assert torch.all(v[1:] == 0)
