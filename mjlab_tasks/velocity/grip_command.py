"""Velocity-height command plus one grip channel per hand.

Command layout (6 wide): ``[vx, vy, wz, height, grip_left, grip_right]``.
The first four channels are exactly UniformVelocityHeightCommand's, so the
stock velocity rewards, track_base_height and MjlabVelocityAdapter keep
working. ``grip_*`` is the target hand closure in [0, 1] (0 = open, 1 =
closed), the same normalized scale Unitree's brainco_hand_service takes on
``rt/brainco/{left,right}/cmd``.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .height_command import UniformVelocityHeightCommand, UniformVelocityHeightCommandCfg


@dataclass(kw_only=True)
class UniformVelocityHeightGripCommandCfg(UniformVelocityHeightCommandCfg):
    grip_range: tuple[float, float] = (0.0, 1.0)
    rel_open_envs: float = 0.25
    """Fraction of resamples that command both hands fully open (the most
    common real-world state, and the pose the warm-started policy starts in)."""

    def build(self, env) -> "UniformVelocityHeightGripCommand":
        return UniformVelocityHeightGripCommand(self, env)


class UniformVelocityHeightGripCommand(UniformVelocityHeightCommand):
    cfg: UniformVelocityHeightGripCommandCfg

    def __init__(self, cfg: UniformVelocityHeightGripCommandCfg, env):
        super().__init__(cfg, env)
        self.grip_command = torch.zeros(self.num_envs, 2, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return torch.cat([super().command, self.grip_command], dim=-1)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        g = torch.empty(len(env_ids), 2, device=self.device).uniform_(*self.cfg.grip_range)
        open_ = torch.rand(len(env_ids), device=self.device) < self.cfg.rel_open_envs
        g[open_] = 0.0
        self.grip_command[env_ids] = g
