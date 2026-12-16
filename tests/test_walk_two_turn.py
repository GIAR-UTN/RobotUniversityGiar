"""What two stick directions ask for (reach_zones.turn_order)."""
import math
import os
import sys

import pytest
import torch

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mjlab_tasks", "antagonist"))
from reach_zones import turn_order  # noqa: E402

CASES = [  # left, right, turn, where it then walks (deg, + = left)
    (0, 0, 0, 0), (90, 90, 0, 90), (-90, -90, 0, -90), (180, 180, 0, 180), (180, -180, 0, 180),
    (90, 0, 90, 0), (0, -90, -90, 0), (45, 0, 45, 0), (0, -45, -45, 0),
    (-90, 0, -90, 0), (0, 90, 90, 0), (180, 0, 180, 0), (0, 180, -180, 0),
    (90, 180, 90, 90), (180, -90, -90, -90), (45, -90, -135, 0),
]


def wrap(x):
    return (x + 180) % 360 - 180


@pytest.mark.parametrize("left,right,turn,walk", CASES)
def test_turn_and_direction(left, right, turn, walk):
    t, _, end = turn_order(torch.deg2rad(torch.tensor([[float(left), float(right)]])))
    assert math.degrees(float(t)) == pytest.approx(turn, abs=0.1)
    for e in end[0].tolist():
        assert abs(wrap(math.degrees(e) - walk)) < 0.1


def test_symmetric_pair_has_no_side():
    t, start, end = turn_order(torch.deg2rad(torch.tensor([[90.0, -90.0], [45.0, -45.0]])))
    assert t.abs().max() == 0 and torch.equal(start, end)


def test_angle_between_points_is_what_is_left_and_keeps_its_side():
    torch.manual_seed(0)
    a = (torch.rand(5000, 2) * 2 - 1) * (math.pi - 0.1)
    t, s, e = turn_order(a)
    ok = (t != 0) & (t.abs() < 3.0)
    for f in (0.75, 0.5, 0.25):
        t2, _, _ = turn_order(e + (s - e) * f)
        good = ((t2 - f * t).abs() < 0.02) | ((f * t).abs() < 0.06)
        assert good[ok].float().mean() > 0.97


def test_mirror():
    torch.manual_seed(1)
    a = (torch.rand(5000, 2) * 2 - 1) * (math.pi - 0.1)
    assert torch.allclose(turn_order(a)[0], -turn_order(-a.flip(-1))[0], atol=1e-4)
