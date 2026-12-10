"""Moving tiles: a floor of square tiles whose heights change while the robot
stands on them (José, 2026-12-06: "quiero que el piso cambie 2 veces por cada
iteración, así lo hacemos resistente a cambios en el piso").

ONE implementation for training and for the web viewer: `add_moving_tiles(cfg)`
wires the tiles into any mjlab ManagerBasedRlEnvCfg. The antagonist
"stand_tiles" stage calls it with its defaults, and the driver's
`--scenario moving_tiles` (legged_gym/control/mjlab_scenarios.py) calls the
same function with the same defaults, so what José sees in the viewer is the
floor the policy trains on.

How:
- The tiles are MOCAP bodies (box geoms, the rough_terrain scenario's 0.35 m
  paver size and orange colour). A mocap pose lives in MjData, i.e. per env:
  every training env gets its own heights with no per-world model fields,
  and it works on both physics backends (native_physics.py copies
  mocap_pos in every step).
- Each env's grid is centred on its env origin; stand barely leaves it
  (stand_v3 drifts ~0.33 m), and the grid spans +-1.9 m.
- Heights change every `change_every` policy steps. The default is 12: the
  PPO rollout is 24 steps per env (unitree_g1_ppo_runner_cfg), so the floor
  changes twice per training iteration. A change is not a teleport: each
  tile glides from its old to its new height over `ramp_steps` policy steps
  (the feet would otherwise end up inside a tile and be shot out of it),
  then holds until the next change.
- On an episode reset the heights are drawn again and set at once, before
  the robot lands.
- Heights are the tile TOP above the ground plane, uniform in
  [0, max_height]. "Alzar la vara" = raise max_height across runs
  (--scenario-option max_height=... in the viewer, the stage's own value
  in training).
"""
from __future__ import annotations

import torch

TILE_SIZE = 0.35          # same paver as the rough_terrain scenario (props.py)
TILE_HALF_THICK = 0.10    # boxes are 0.2 m thick, mostly below the ground plane
GRID = 11                 # 11 x 11 tiles = 3.85 m square
MAX_HEIGHT = 0.03         # first bar: tile tops in [0, 3 cm]
CHANGE_EVERY = 12         # policy steps; rollout 24 -> 2 changes per iteration
RAMP_STEPS = 6            # policy steps a change takes (0.12 s at 50 Hz)
NAME = "mtile"


def _tile_names(grid: int) -> list[str]:
    return [f"{NAME}_{i}_{j}" for i in range(grid) for j in range(grid)]


def _offsets(grid: int, size: float) -> torch.Tensor:
    c = (torch.arange(grid, dtype=torch.float32) - (grid - 1) / 2.0) * size
    gx, gy = torch.meshgrid(c, c, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # (n, 2)


def add_tiles_to_spec(spec, grid: int = GRID, size: float = TILE_SIZE) -> None:
    import mujoco

    gap = 0.002  # a hair between neighbours so two tiles never rub
    for k, (name, (x, y)) in enumerate(zip(_tile_names(grid), _offsets(grid, size).tolist())):
        body = spec.worldbody.add_body(name=name, pos=[x, y, -TILE_HALF_THICK], mocap=True)
        shade = 0.45 + 0.15 * ((k + k // grid) % 2)  # checkerboard, to see the steps
        body.add_geom(name=f"{name}_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[size / 2 - gap, size / 2 - gap, TILE_HALF_THICK],
                      rgba=[1.0, shade, 0.0, 1.0])


class _TileState:
    """Per-env tile heights and the change schedule, kept on the env."""

    def __init__(self, env, grid: int, size: float):
        import mujoco

        m = env.sim.mj_model
        ids = [int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)]) for n in _tile_names(grid)]
        self.mocap_ids = torch.tensor(ids, dtype=torch.long, device=env.device)
        n = len(ids)
        self.offsets = _offsets(grid, size).to(env.device)
        self.old = torch.zeros(env.num_envs, n, device=env.device)
        self.new = torch.zeros(env.num_envs, n, device=env.device)
        self.step = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.placed = False

    def write(self, env, env_ids, heights: torch.Tensor) -> None:
        origins = env.scene.env_origins[env_ids]                       # (k, 3)
        pos = torch.empty(len(env_ids), len(self.mocap_ids), 3, device=env.device)
        pos[..., :2] = origins[:, None, :2] + self.offsets[None]
        pos[..., 2] = origins[:, None, 2] + heights - TILE_HALF_THICK
        mp = env.sim.data.mocap_pos
        mp[env_ids[:, None], self.mocap_ids[None, :]] = pos


def _state(env, grid, size) -> _TileState:
    st = getattr(env, "_rugiar_moving_tiles", None)
    if st is None:
        st = _TileState(env, grid, size)
        env._rugiar_moving_tiles = st
    return st


def tiles_reset(env, env_ids, max_height: float = MAX_HEIGHT, grid: int = GRID, size: float = TILE_SIZE) -> None:
    """`reset` event: fresh heights, set at once."""
    st = _state(env, grid, size)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    h = torch.rand(len(env_ids), len(st.mocap_ids), device=env.device) * max_height
    st.old[env_ids] = h
    st.new[env_ids] = h
    st.step[env_ids] = 0
    st.write(env, env_ids, h)


def tiles_step(env, env_ids, max_height: float = MAX_HEIGHT, grid: int = GRID, size: float = TILE_SIZE,
               change_every: int = CHANGE_EVERY, ramp_steps: int = RAMP_STEPS) -> None:
    """`step` event: every `change_every` steps draw new heights; glide to
    them over `ramp_steps` steps."""
    st = _state(env, grid, size)
    every = torch.arange(env.num_envs, device=env.device)
    st.step += 1
    due = st.step >= change_every
    if bool(due.any()):
        ids = every[due]
        st.old[ids] = st.new[ids]
        st.new[ids] = torch.rand(len(ids), len(st.mocap_ids), device=env.device) * max_height
        st.step[ids] = 0
    frac = ((st.step.float() + 1.0) / max(1, ramp_steps)).clamp(max=1.0)[:, None]
    st.write(env, every, st.old + (st.new - st.old) * frac)


def add_moving_tiles(cfg, max_height: float = MAX_HEIGHT, change_every: int = CHANGE_EVERY,
                     ramp_steps: int = RAMP_STEPS, grid: int = GRID, size: float = TILE_SIZE):
    """Wires the moving-tile floor into an mjlab env cfg (training or play)."""
    from mjlab.managers.event_manager import EventTermCfg

    prev_fn = cfg.scene.spec_fn

    def _spec_fn(spec):
        if prev_fn is not None:
            prev_fn(spec)
        add_tiles_to_spec(spec, grid=grid, size=size)

    cfg.scene.spec_fn = _spec_fn
    # Feet on tile edges touch several boxes at once; the default contact
    # budget (sized for a flat plane) overflows.
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, 160)
    # Contact sensors filtered to the "terrain" body (the feet's ground
    # contact: slip, flat feet, soft landing, air time, the gates' slip and
    # impact meters) would never see a tile. A MuJoCo contact sensor takes a
    # single secondary, and the tiles are many bodies, so drop the filter:
    # the feet touch only floor in practice (a foot on the other foot also
    # counts now, rare while standing).
    import dataclasses
    for i, s in enumerate(cfg.scene.sensors):
        sec = getattr(s, "secondary", None)
        if sec is not None and sec.pattern == "terrain":
            cfg.scene.sensors = (*cfg.scene.sensors[:i], dataclasses.replace(s, secondary=None),
                                 *cfg.scene.sensors[i + 1:])
    common = {"max_height": float(max_height), "grid": int(grid), "size": float(size)}
    cfg.events["tiles_reset"] = EventTermCfg(func=tiles_reset, mode="reset", params=dict(common))
    cfg.events["tiles_step"] = EventTermCfg(func=tiles_step, mode="step",
                                            params={**common, "change_every": int(change_every),
                                                    "ramp_steps": int(ramp_steps)})
    return cfg
