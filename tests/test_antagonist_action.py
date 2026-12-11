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


# The old walk-cursor unit tests (walk_velocity on a stub command) are gone: walk_velocity now
# reads the robot's heading, the zones (far / green) and the brake, so it is tested on a real env
# in tests/test_walk_point.py (asked speed continuous from far to near, brake near the end).
