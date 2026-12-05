"""Native-MuJoCo physics backend (mjlab_tasks/native_physics.py) vs mujoco_warp.

Two Rugiar-G1Edu-Hands envs built with the same seed, one per backend; before
every env step the native one is resynced to the warp one's state, so each
step starts from identical physics. Observation noise is off (both envs draw
from the same global torch RNG, so their noise would differ). Measured
2026-12-05: obs within 0.1 %, every reward term within 0.4 %.
"""
import os

import numpy as np
import pytest

pytest.importorskip("mjlab")
os.environ.setdefault("SIMULATOR", "mjlab")

import torch  # noqa: E402


def _make(native):
  import mjlab_tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks import registry
  from mjlab_tasks.native_physics import enable_native_physics

  torch.manual_seed(0)
  np.random.seed(0)
  cfg = registry.load_env_cfg("Rugiar-G1Edu-Hands")
  cfg.scene.num_envs = 4
  cfg.seed = 0
  for g in cfg.observations.values():
    g.enable_corruption = False
  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  if native:
    enable_native_physics(env, 2)
  return env


def test_native_matches_warp():
  a, b = _make(False), _make(True)
  a.reset(seed=0)
  b.reset(seed=0)
  torch.manual_seed(1)
  n_act = a.action_manager.total_action_dim
  names = a.reward_manager.active_terms
  for _ in range(4):
    for f in ("qpos", "qvel", "qacc_warmstart", "ctrl"):
      getattr(b.sim.data, f)._tensor.copy_(getattr(a.sim.data, f)._tensor)
    b.sim.forward()
    act = 0.3 * torch.randn(4, n_act)
    ra, rb = a.step(act), b.step(act)
    key = next(iter(ra[0].keys()))
    oa, ob = ra[0][key], rb[0][key]
    assert ((oa - ob).abs().max() / oa.abs().max()).item() < 5e-3
    sa, sb = a.reward_manager._step_reward, b.reward_manager._step_reward
    for j, name in enumerate(names):
      rel = ((sa[:, j] - sb[:, j]).abs().max() / (sa[:, j].abs().max() + 1e-6)).item()
      assert rel < 2e-2, f"{name}: {rel:.3e}"
