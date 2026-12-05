"""Choreography command: some envs play scripted command sequences.

José (2026-12-04): improve every skill at once without losing any, by
playing fixed command sequences ("choreographies", like QA cases) in the
training envs, with a held-out validation set. The cases live in
``choreographies.json`` next to this file; its _comment explains the format
and the timing rules.

``ChoreographyCommand`` extends the velocity-height-grip command:

* At each episode start, ``rel_choreo_envs`` of the envs get a *train* case
  (drawn with ``choreo_tag_weights``: a case's weight is the product of its
  tags' weights, so ``{"lateral": 3}`` triples every sidestep case). They
  start at a random step, so the steps of long cases are covered even though
  episodes last 20 s. The other envs keep the uniform random commands.
* A choreo env holds each step for its ``dur``, then moves to the next one.
  After the last step it draws a new case. The independent height timer is
  off for these envs, because the case scripts the height.
* ``choreo_eval=True`` is the evaluator's mode: env i plays case
  i % n_cases from step 0, every env plays, and the cases come from
  ``choreo_split``. ``case_id`` / ``step_id`` / ``step_time`` tell the
  evaluator where each env is.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import torch

from .grip_command import UniformVelocityHeightGripCommand, UniformVelocityHeightGripCommandCfg

CHOREO_FILE = os.path.join(os.path.dirname(__file__), "choreographies.json")
DEFAULT_STEP_S = 4.0

# Measured on v5 (2026-12-04): seconds to complete each kind of change.
TRANSITION_S = {"turn": 0.4, "sidestep": 0.8, "fwd_back": 1.0, "start_stop": 1.2, "height": 0.9}
SETTLE_S = 1.5   # after the transition: let the previous move's effect die out


def transition_s(prev: list[float] | None, cmd: list[float]) -> float:
    """Time the robot needs to go from command ``prev`` to ``cmd`` (the
    slowest kind of change involved). José (2026-12-05): steps may get
    faster, but each one must still leave room for the transition plus a
    window to stabilize."""
    if prev is None:
        return TRANSITION_S["start_stop"]
    t = 0.0
    moving = lambda c: abs(c[0]) + abs(c[1]) > 0.05
    if moving(prev) != moving(cmd):
        t = max(t, TRANSITION_S["start_stop"])
    if prev[0] * cmd[0] < 0:
        t = max(t, TRANSITION_S["fwd_back"])
    if prev[1] * cmd[1] < 0:
        t = max(t, TRANSITION_S["sidestep"])
    if (prev[2] * cmd[2] < 0) or ((abs(prev[2]) > 0.05) != (abs(cmd[2]) > 0.05)):
        t = max(t, TRANSITION_S["turn"])
    if abs(prev[3] - cmd[3]) > 0.05:
        t = max(t, TRANSITION_S["height"])
    return t


def min_step_s(prev: list[float] | None, cmd: list[float]) -> float:
    return transition_s(prev, cmd) + SETTLE_S


def load_cases(split: str = "train", path: str = CHOREO_FILE) -> list[dict]:
    with open(path) as f:
        data = json.load(f)
    if split == "all":
        return data["train"] + data["validation"]
    return data[split]


@dataclass(kw_only=True)
class ChoreographyCommandCfg(UniformVelocityHeightGripCommandCfg):
    rel_choreo_envs: float = 0.0
    """Share of episodes that play a choreography instead of random commands."""
    choreo_split: str = "train"
    choreo_file: str = CHOREO_FILE
    choreo_tag_weights: dict[str, float] = field(default_factory=dict)
    choreo_eval: bool = False
    choreo_dur_scale: tuple[float, float] = (1.0, 1.0)
    """Each played case's step durations are multiplied by a factor drawn
    from this range (once per case). José (2026-12-04): vary the timing and
    push it down round after round, so the robot learns to do everything
    faster. Steps never go below ``choreo_min_step_s``."""
    choreo_min_step_s: float = 1.0

    def build(self, env) -> "ChoreographyCommand":
        return ChoreographyCommand(self, env)


class ChoreographyCommand(UniformVelocityHeightGripCommand):
    cfg: ChoreographyCommandCfg

    def __init__(self, cfg: ChoreographyCommandCfg, env):
        cases = load_cases(cfg.choreo_split, cfg.choreo_file)
        self.case_names = [c["name"] for c in cases]
        rows, start, length, weight = [], [], [], []
        for c in cases:
            start.append(len(rows))
            length.append(len(c["steps"]))
            w = 1.0
            for t in c.get("tags", ()):
                w *= float(cfg.choreo_tag_weights.get(t, 1.0))
            weight.append(w)
            for s in c["steps"]:
                g = s.get("grip", [0.0, 0.0])
                rows.append([*map(float, s["cmd"]), float(g[0]), float(g[1]), float(s.get("dur", DEFAULT_STEP_S))])
        dev = env.device
        self._steps = torch.tensor(rows, device=dev)            # [S, 7]: vx vy wz h gl gr dur
        self._case_start = torch.tensor(start, device=dev)
        self._case_len = torch.tensor(length, device=dev)
        self._case_weight = torch.tensor(weight, device=dev)
        n = env.num_envs
        self.in_choreo = torch.zeros(n, dtype=torch.bool, device=dev)
        self.case_id = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.step_id = torch.zeros(n, dtype=torch.long, device=dev)
        self.step_time = torch.zeros(n, device=dev)
        self.dur_scale = torch.ones(n, device=dev)
        super().__init__(cfg, env)

    def _draw_scale(self, ids: torch.Tensor) -> None:
        lo, hi = self.cfg.choreo_dur_scale
        self.dur_scale[ids] = torch.empty(len(ids), device=self.device).uniform_(lo, hi)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)   # random commands for everyone first
        if len(env_ids) == 0 or (self.cfg.rel_choreo_envs <= 0.0 and not self.cfg.choreo_eval):
            return
        fresh = env_ids[self.command_counter[env_ids] == 0]     # episode start
        if len(fresh):
            if self.cfg.choreo_eval:
                self.in_choreo[fresh] = True
                self.case_id[fresh] = fresh % len(self.case_names)
                self.step_id[fresh] = 0
                self._draw_scale(fresh)
            else:
                pick = torch.rand(len(fresh), device=self.device) < self.cfg.rel_choreo_envs
                self.in_choreo[fresh] = pick
                ids = fresh[pick]
                if len(ids):
                    self.case_id[ids] = torch.multinomial(self._case_weight, len(ids), replacement=True)
                    self.step_id[ids] = (torch.rand(len(ids), device=self.device)
                                         * self._case_len[self.case_id[ids]]).long()
                    self._draw_scale(ids)
        cont = env_ids[(self.command_counter[env_ids] > 0) & self.in_choreo[env_ids]]
        if len(cont):
            self.step_id[cont] += 1
            done = cont[self.step_id[cont] >= self._case_len[self.case_id[cont]]]
            if len(done):
                if self.cfg.choreo_eval:   # hold the last step: the evaluator stops on its own
                    self.step_id[done] -= 1
                else:
                    self.case_id[done] = torch.multinomial(self._case_weight, len(done), replacement=True)
                    self.step_id[done] = 0
                    self._draw_scale(done)
        ids = env_ids[self.in_choreo[env_ids]]
        if len(ids):
            row = self._steps[self._case_start[self.case_id[ids]] + self.step_id[ids]]
            self.vel_command_b[ids] = row[:, :3]
            self.height_command[ids] = row[:, 3]
            self.grip_command[ids] = row[:, 4:6]
            self.is_standing_env[ids] = False
            self.is_heading_env[ids] = False
            self.is_world_env[ids] = False
            self.time_left[ids] = (row[:, 6] * self.dur_scale[ids]).clamp(min=self.cfg.choreo_min_step_s)
            self.height_time_left[ids] = 1e9
            self.step_time[ids] = 0.0

    def compute(self, dt, env_ids=None) -> None:
        if env_ids is None:
            self.step_time += dt
        super().compute(dt, env_ids)
