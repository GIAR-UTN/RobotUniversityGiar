"""Native-MuJoCo physics backend for an mjlab env (local training on a Mac).

Why: on Apple silicon mjlab's mujoco_warp runs on the CPU backend, and
profiling (Rugiar-G1Edu-Hands, 256 envs, M1 Pro) put 98% of every env step in
``sim.step``/``sim.forward``; rewards, observations, terminations and commands
together cost ~2%. Native MuJoCo steps the same model ~40x faster per core.

How: everything mjlab-side stays untouched -- managers, rewards, observations,
domain randomization, choreographies -- because they keep reading and writing
the very same warp arrays (zero-copy torch views on the CPU). Only the two
physics calls are swapped: ``Simulation.step`` and ``Simulation.forward`` copy
each env's state from those arrays into its own native ``MjData``, step it on
a thread pool (MuJoCo releases the GIL while it steps), and write state plus
every derived quantity mjlab reads back into the arrays. The warp state stays
the single source of truth, so resets, pushes and DR writes need no hooks.

Memory: the G1-EDU hands model carries ~120 MB of mesh buffers, so there is
one native MjModel/MjData per worker thread, not per env. Each env's
per-world model fields that DR expanded (friction, CoM, ...) are written into
its thread's model right before that env is stepped; with the warp arrays
holding all state (warm start included), the native data is pure scratch.

Physics differences vs. warp (float64 vs float32, solver details) are of the
same order as sim-to-sim noise; tests/test_native_physics.py checks that one
step from the same state gives the same observations and rewards.
"""
from __future__ import annotations

import copy
import os
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np

# State the mjlab side may have written since the last physics call.
_IN_FIELDS = (
  "qpos", "qvel", "act", "ctrl", "qacc_warmstart", "qfrc_applied",
  "xfrc_applied", "mocap_pos", "mocap_quat",
)
# Between substeps mjlab only needs the state and the sensors (contact
# sensors keep per-substep history); derived quantities are written after the
# last substep of an env step and after forward().
_SUBSTEP_OUT_FIELDS = ("qpos", "qvel", "act", "qacc_warmstart", "sensordata")
# Everything mjlab (entity data, sensors, rewards) can read after a step --
# deliberately generous: copying costs ~7% of a step, the physics the rest.
_OUT_FIELDS = (
  "qpos", "qvel", "act", "act_dot", "qacc", "qacc_warmstart", "qacc_smooth",
  "sensordata",
  "actuator_force", "actuator_length", "actuator_velocity",
  "qfrc_actuator", "qfrc_bias", "qfrc_constraint", "qfrc_passive",
  "qfrc_smooth", "qfrc_spring", "qfrc_damper", "qfrc_gravcomp", "qfrc_fluid",
  "xpos", "xquat", "xmat", "xipos", "ximat", "xanchor", "xaxis",
  "geom_xpos", "geom_xmat", "site_xpos", "site_xmat",
  "subtree_com", "subtree_linvel", "subtree_angmom",
  "cvel", "cacc", "cfrc_int", "cfrc_ext", "cinert", "cdof", "cdof_dot",
  "ten_length", "ten_velocity",
)


def _np_view(torch_array, n):
  t = getattr(torch_array, "_tensor", torch_array)
  if t.ndim == 0 or t.shape[0] != n:
    return None
  return t.reshape(n, -1).numpy()


class NativePhysics:
  def __init__(self, sim, nthread: int | None = None, decimation: int | None = None):
    self.sim = sim
    self.n = sim.num_envs
    self.nthread = nthread or max(1, (os.cpu_count() or 2) - 2)
    base = sim.mj_model
    chunks = np.array_split(np.arange(self.n), self.nthread)
    self.chunks = [c for c in chunks if len(c)]
    self.models = [copy.deepcopy(base) for _ in self.chunks]
    self.datas = [mujoco.MjData(m) for m in self.models]
    d0 = self.datas[0]

    def pairs(names):
      out = []
      for name in names:
        if not hasattr(d0, name):
          continue
        try:  # empty CPU vec arrays (e.g. no mocap bodies) have no torch view
          v = _np_view(getattr(sim.data, name), self.n)
        except (AttributeError, TypeError):
          continue
        size = np.asarray(getattr(d0, name)).size
        if v is None or v.shape[1] != size or size == 0:
          continue
        out.append((name, v))
      return out

    in_fields = pairs(_IN_FIELDS)
    out_fields = pairs(_OUT_FIELDS)
    sub_names = set(_SUBSTEP_OUT_FIELDS)
    model_fields = []
    for name in sorted(sim.expanded_fields):
      v = _np_view(getattr(sim.model, name), self.n)
      if v is not None and v.shape[1] == np.asarray(getattr(base, name)).size:
        model_fields.append((name, v))
    self.model_fields = model_fields

    # Python-side copy overhead (it holds the GIL) is what bounds throughput,
    # so each thread caches flat views of its native model/data arrays once.
    def flat(obj, name):
      a = getattr(obj, name)
      return a.reshape(-1)

    self.views = []
    for m, d in zip(self.models, self.datas):
      self.views.append({
        "model": [(flat(m, n), v) for n, v in model_fields],
        "in": [(flat(d, n), v) for n, v in in_fields],
        "out": [(flat(d, n), v) for n, v in out_fields],
        "sub": [(flat(d, n), v) for n, v in out_fields if n in sub_names],
      })
    self.decimation = decimation
    self._substep = 0
    self.pool = ThreadPoolExecutor(max_workers=len(self.chunks))

  def _run(self, fn, *args):
    list(self.pool.map(lambda c: fn(c, *args), range(len(self.chunks))))

  def _chunk(self, c, forward, out_key):
    m, d, vw = self.models[c], self.datas[c], self.views[c]
    model, inp, out = vw["model"], vw["in"], vw[out_key]
    fn = mujoco.mj_forward if forward else mujoco.mj_step
    for i in self.chunks[c]:
      for dst, v in model:
        dst[:] = v[i]
      for dst, v in inp:
        dst[:] = v[i]
      fn(m, d)
      for src, v in out:
        v[i] = src

  def step(self):
    self._substep += 1
    last = self.decimation is None or self._substep >= self.decimation
    self._run(self._chunk, False, "out" if last else "sub")

  def forward(self):
    self._substep = 0
    self._run(self._chunk, True, "out")


def enable_native_physics(env, nthread: int | None = None) -> NativePhysics:
  """Route ``env.sim.step``/``forward`` through native MuJoCo (CPU envs only)."""
  sim = env.sim
  if str(sim.device) != "cpu":
    raise ValueError("native physics needs the env on device 'cpu'")
  native = NativePhysics(sim, nthread, getattr(env.cfg, "decimation", None))
  sim.step = native.step
  sim.forward = native.forward
  native.forward()
  return native
