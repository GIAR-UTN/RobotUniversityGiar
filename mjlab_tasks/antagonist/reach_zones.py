"""The banded ellipse around the robot: where a hand target can be.

José, 2026-12-07: one figure, split into concentric bands, that tells what a
target means by where it is (pelvis heading frame, floor projection):

    level < inner         OUT of reach: the torso keeps the hands out
    inner .. 1            WITHIN reach: the target is that hand's position
    1 .. outer            OUT of reach, far: the robot walks there
    > outer               does not exist: no stick, no training sample

``level`` is the elliptical radius: 1 on the reach limit, the same shape for
every border. Symmetric left-right and front-back (the arms reach behind as
far as ahead: 0.47 m at p99 both ways, arms only).

The zones split the input domain, so that a policy can specialise in each one
and they can be combined later (José, 2026-12-07): far ("lejano") = the legs and
body take the robot there; within reach = the hands work and the legs only
serve them.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ReachFigure:
    reach: tuple[float, float]
    """Semi-axes of the reach limit (m): ahead/behind, sideways."""
    inner: float
    outer: float
    """Inner border and outer edge, as a fraction of the reach limit."""

    def level(self, x, y):
        """Elliptical radius of a point; works on floats and tensors."""
        return ((x / self.reach[0]) ** 2 + (y / self.reach[1]) ** 2) ** 0.5

    def point(self, ux: float, uy: float, level: float) -> tuple[float, float]:
        """The point at ``level`` in the direction (ux, uy), any length > 0."""
        s = level / self.level(ux, uy)
        return ux * s, uy * s

    def stick_levels(self, zone: str) -> tuple[float, float]:
        """The band the sticks move in, chosen by the operator (José, 2026-12-08):
        "far" = blue only, "reach" = green only, "all" = from the torso to the edge."""
        return {"far": (1.02, self.outer), "reach": (self.inner, 0.999), "all": (self.inner, self.outer)}[zone]

    def from_stick(self, sx: float, sy: float, dead: float = 0.05, zone: str = "all") -> tuple[float, float] | None:
        """Stick (x ahead, y left, -1..1 each) to point: the direction is the
        stick's, the deflection goes from the inner to the outer border of ``zone``.
        None = released."""
        d = min(1.0, (sx * sx + sy * sy) ** 0.5)
        if d < dead:
            return None
        lo, hi = self.stick_levels(zone)
        return self.point(sx, sy, lo + (hi - lo) * d)

    def clamp(self, x: float, y: float) -> tuple[float, float]:
        """Nothing exists beyond the outer edge: pull the point back to it."""
        return (x, y) if self.level(x, y) <= self.outer else self.point(x, y, self.outer)

    def zone(self, x: float, y: float) -> str:
        lv = self.level(x, y)
        return "torso" if lv < self.inner - 1e-6 else "reach" if lv <= 1.0 else "far"


def turn_order(a):
    """Two sticks' directions ``a`` [..., 2] (rad, left hand then right, + = left)
    -> (turn [...], start [..., 2], end [..., 2]).

    José, 2026-12-07: targets that coincide = displacement; when they differ in
    angle, that angle is what the robot turns. ``turn`` = the angle between them
    (+ = left), towards the side the two point to: L left + R ahead = 90 left,
    L ahead + R right = 90 right, R ahead + L back = half a turn left. A symmetric
    pair (L left + R right) has no side: no turn. While the robot turns, the
    directions go from ``start`` to ``end``, where they coincide, so the angle
    between them is always what is LEFT to turn; ``end`` is where it then walks:
    the direction of the hand closer to straight ahead, or straight ahead (back)
    when each points to its own side."""
    import torch

    pi = torch.pi
    a = torch.remainder(a + pi, 2 * pi) - pi
    # Straight back has no side: it takes the other hand's, else its own hand's.
    other, own = a.flip(-1), a.new_tensor([1.0, -1.0]).expand_as(a)
    side = torch.where((other.abs() > 0.01) & (other.abs() < pi - 0.01), other.sign(), own)
    back = a.abs() > pi - 0.01
    both_back = back.all(-1, keepdim=True)
    start = torch.where(back & ~both_back, a.abs() * side, a)
    d = torch.remainder(start[..., 0] - start[..., 1] + pi, 2 * pi) - pi
    total = start.sum(-1)
    turns = (d.abs() > 0.05) & (total.abs() > 0.2 * d.abs())
    turn = torch.where(turns, d.abs() * total.sign(), torch.zeros_like(d))
    near = torch.where(start[..., :1].abs() <= start[..., 1:].abs(), start[..., :1], start[..., 1:]).expand_as(start)
    opposite = (start[..., :1] * start[..., 1:] < -1e-4)
    through_back = start.abs().sum(-1, keepdim=True) > pi
    pivot = torch.where(through_back, pi * start.sign(), torch.zeros_like(start))
    end = torch.where(opposite, pivot, near)
    return turn, start, torch.where(turns.unsqueeze(-1), end, start)


# The figure's three sizes: how far each zone goes AHEAD of the robot's centre
# (m); sideways is ASPECT times that. Fixed (José, 2026-12-07: one criterion, no
# choice in the web); to correct one, change it here. Green covers the measured
# reach of arms + waist (hand_reach.py) with margin; blue is 25 % bigger than the
# first version he saw (0.76), he asked for "un 20 % o 30 %".
TORSO, REACH, FAR = 0.27, 0.61, 0.95
ASPECT = 1.355
FIGURE = ReachFigure(reach=(REACH, REACH * ASPECT), inner=TORSO / REACH, outer=FAR / REACH)
