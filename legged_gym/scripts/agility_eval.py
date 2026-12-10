"""Score Rugiar-G1Edu-Hands policies on the 'agility_course' scenario.

The agility course (legged_gym/utils/props.py::default_agility_course_props)
is one of the three graded scenarios of the RuGIAR competition
(legged_gym/control/scoring.py: race + obstacle_course + agility_course):
a 14.2 m lane down -x with a three-wall chicane (1 m passages, alternating
sides), four boxes to dodge, and a bar 1.20 m off the ground to duck under
right before the finish line.

A waypoint pilot drives each attempt with the same command channels an
operator or the rugiar MCP has (vx, vy, yaw rate, height): it steers toward
the next waypoint, slows in the chicane, and crouches for the bar. N
attempts run in parallel, one per env (independent worlds, same arena),
each with its own jitter on speed, gains and the waypoints' lateral
position, so attempts differ the way an operator's would.

Each attempt is scored with scoring.py's formula:
    score = progress * 100 + avg_velocity * 5
(progress = distance / 14.2 m, capped at 1).

Every attempt also gets the motion-quality metrics of quality_metrics.py
(floor impacts, torque, motor heat, energy, wear, foot slip), and a final
table compares the policies on them.

--scenario agility_mini / agility_mini_stairs run the cut-down benchmark
(corridor + duck bar [+ steps]), ~4-7 m instead of 14.2 m.

usage:
  SIMULATOR=mjlab python legged_gym/scripts/agility_eval.py [--attempts 10] \\
      [--scenario agility_mini] [--json out.json] name=policy.onnx [name=policy.onnx ...]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(R)

import numpy as np  # noqa: E402

from legged_gym.control.mjlab_scenarios import apply_scenario_to_mjlab_cfg, load_scenarios  # noqa: E402

TASK = "Rugiar-G1Edu-Hands"
STAND_H, CROUCH_H = 0.72, 0.45
SPEED_WEIGHT = 5.0  # scoring.py SPEED_WEIGHT["agility_course"]


def course():
  """Waypoints (x, y, max speed, crouch) and the track length, derived from
  the course's own constants so they follow any change to the arena."""
  load_scenarios()
  import legged_gym.utils.props as props  # loaded by load_scenarios()
  lane = props.AGILITY_LANE_WIDTH
  gap_y = lane / 2 - props.AGILITY_CURVE_PASSAGE_WIDTH / 2 - 0.05
  wps = []
  wall_gap = props.AGILITY_CURVE_WALL_GAP
  for i, side in enumerate(props.AGILITY_CURVE_WALL_SIDES):
    x = -(i + 1) * wall_gap
    y = gap_y if side == "left" else -gap_y  # a "left" wall leaves the +y side open
    wps += [(x + 0.45, y, 0.5, False), (x - 0.35, y, 0.5, False)]
  cursor = -(len(props.AGILITY_CURVE_WALL_SIDES) * wall_gap + props.AGILITY_SEGMENT_GAP)
  wps.append((cursor + 0.2, 0.0, 0.7, False))
  for i in range(props.AGILITY_DODGE_OBJECT_COUNT):
    x = cursor - (i + 1) * props.AGILITY_DODGE_OBJECT_GAP
    y = -0.6 if i % 2 == 0 else 0.6  # objects alternate +y/-y; pass on the other side
    wps.append((x, y, 0.7, False))
  cursor -= props.AGILITY_DODGE_OBJECT_COUNT * props.AGILITY_DODGE_OBJECT_GAP + props.AGILITY_SEGMENT_GAP
  bar_x = cursor - props.AGILITY_SEGMENT_GAP
  finish_x = bar_x - props.AGILITY_SEGMENT_GAP
  wps += [(bar_x + 0.9, 0.0, 0.6, True), (bar_x - 0.6, 0.0, 0.6, True), (finish_x - 1.0, 0.0, 0.8, False)]
  return wps, -finish_x, bar_x


def course_for(scenario):
  """(waypoints, track length, bar_x) for any of the agility scenarios."""
  if scenario == "agility_course":
    return course()
  load_scenarios()
  import legged_gym.utils.props as props
  _, length, marks = props.default_agility_mini_props(stairs=scenario == "agility_mini_stairs")
  bar_x = marks["bar_x"]
  wps = [(-1.3, 0.0, 0.8, False), (bar_x + 0.9, 0.0, 0.6, True), (bar_x - 0.6, 0.0, 0.6, True)]
  if marks["stairs"]:
    x0, x1 = marks["stairs"]
    wps += [(x0 + 0.2, 0.0, 0.5, False), ((x0 + x1) / 2, 0.0, 0.4, False), (x1 - 0.2, 0.0, 0.4, False)]
  wps.append((-length - 1.0, 0.0, 0.8, False))
  return wps, length, bar_x


def wrap(a):
  return (a + math.pi) % (2 * math.pi) - math.pi


def pilot_command(px, py, yaw, wp, y_offset=0.0, speed_k=1.0, gain_k=1.0, bar_x=None):
  """The waypoint pilot shared by this headless eval and agility_pilot.py
  (the live one): steer toward the waypoint, forward speed falls with the
  heading error, a little sidestep corrects the lateral offset, crouch for
  the bar. Returns (vx, vy, yaw_rate, height)."""
  wx, wy, vmax, crouch = wp
  wy += y_offset
  dx, dy = wx - px, wy - py
  err = wrap(math.atan2(dy, dx) - yaw)
  by = -math.sin(yaw) * dx + math.cos(yaw) * dy
  vx = vmax * speed_k * max(math.cos(err), 0.0) ** 2
  vy = float(np.clip(0.8 * by * gain_k, -0.35, 0.35)) if abs(err) < 1.2 else 0.0
  wz = float(np.clip(2.0 * err * gain_k, -1.0, 1.0))
  h = STAND_H
  if crouch or (bar_x is not None and bar_x + 1.2 > px > bar_x - 0.8):
    h = CROUCH_H
    vx = min(vx, 0.6)
  return vx, vy, wz, h


def next_waypoint(i, wps, px, py, y_offsets=None):
  """Index of the waypoint to steer to: skips the ones reached (within 0.3 m)
  or already passed in x."""
  while i < len(wps) - 1:
    wx = wps[i][0]
    wy = wps[i][1] + (y_offsets[i] if y_offsets is not None else 0.0)
    if math.hypot(wx - px, wy - py) < 0.3 or px < wx - 0.1:
      i += 1
    else:
      break
  return i


def run_policy(onnx, attempts, seed, max_s, scenario="agility_course"):
  import onnxruntime as ort
  import torch
  import mjlab_tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg
  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = attempts
  cfg.episode_length_s = max_s + 5
  apply_scenario_to_mjlab_cfg(cfg, scenario)
  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  # Every attempt runs in its own world of the same arena: spawn all of them
  # at the course's start line, not on mjlab's env grid.
  env.scene.env_origins[:] = 0.0
  try:
    from mjlab_tasks.native_physics import enable_native_physics
    enable_native_physics(env, max(1, min(attempts, (os.cpu_count() or 4) - 2)))
  except Exception as e:  # warp CPU fallback: slower, same physics
    print(f"[agility] native physics unavailable ({e}); using mjlab's own", flush=True)

  from quality_metrics import QualityMeter
  meter = QualityMeter(env)
  wps, length, bar_x = course_for(scenario)
  rng = np.random.default_rng(seed)
  speed_k = rng.uniform(0.9, 1.1, attempts)
  gain_k = rng.uniform(0.85, 1.15, attempts)
  y_jit = rng.uniform(-0.08, 0.08, (attempts, len(wps)))

  sess = ort.InferenceSession(onnx)
  iname = sess.get_inputs()[0].name
  rob = env.scene["robot"]
  term = env.command_manager.get_term("twist")
  dt = env.step_dt

  obs, _ = env.reset()
  wp_i = np.zeros(attempts, dtype=int)
  done = np.zeros(attempts, bool)
  fell = np.zeros(attempts, bool)
  finished = np.zeros(attempts, bool)
  best_x = np.zeros(attempts)
  t_end = np.full(attempts, np.nan)
  last_prog_t = np.zeros(attempts)
  head_at_bar = np.full(attempts, np.nan)
  m = env.sim.mj_model
  ids = rob.indexing.geom_ids
  ids = ids.cpu().numpy() if hasattr(ids, "cpu") else np.asarray(ids)
  # only the geoms that collide (the ones that could hit the bar)
  robot_geoms = np.array([g for g in ids if m.geom_contype[g] or m.geom_conaffinity[g]])
  rbound = m.geom_rbound[robot_geoms][None, :]
  steps = int(max_s / dt)
  for k in range(steps):
    t = k * dt
    pos = rob.data.root_link_pos_w[:, :2].numpy()
    q = rob.data.root_link_quat_w.numpy()  # wxyz
    yaw = np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    vx = np.zeros(attempts); vy = np.zeros(attempts); wz = np.zeros(attempts)
    h = np.full(attempts, STAND_H)
    for e in range(attempts):
      if done[e]:
        continue
      wp_i[e] = next_waypoint(wp_i[e], wps, pos[e, 0], pos[e, 1], y_jit[e])
      vx[e], vy[e], wz[e], h[e] = pilot_command(pos[e, 0], pos[e, 1], yaw[e], wps[wp_i[e]],
                                                y_jit[e, wp_i[e]], speed_k[e], gain_k[e], bar_x)
    term.time_left[:] = 1e9
    if hasattr(term, "height_time_left"):
      term.height_time_left[:] = 1e9
    for flag in ("is_heading_env", "is_standing_env", "is_world_env", "is_forward_env"):
      buf = getattr(term, flag, None)
      if buf is not None:
        buf[:] = False
    term.vel_command_b[:, 0] = torch.as_tensor(vx, dtype=term.vel_command_b.dtype)
    term.vel_command_b[:, 1] = torch.as_tensor(vy, dtype=term.vel_command_b.dtype)
    term.vel_command_b[:, 2] = torch.as_tensor(wz, dtype=term.vel_command_b.dtype)
    if hasattr(term, "height_command"):
      term.height_command[:] = torch.as_tensor(h, dtype=term.height_command.dtype)
    if hasattr(term, "grip_command"):
      term.grip_command[:] = 0.0

    o = obs["actor"].numpy().astype(np.float32)  # the exported ONNX takes batch 1
    act = np.concatenate([sess.run(None, {iname: o[e:e + 1]})[0] for e in range(attempts)])
    meter.set_active(~done)
    obs, _, terminated, truncated, _ = env.step(torch.as_tensor(act))
    pos = rob.data.root_link_pos_w[:, :2].numpy()
    # Conservative top of the robot: every colliding robot geom's center
    # plus its bounding radius.
    gz = env.sim.data.geom_xpos
    gz = getattr(gz, "_tensor", gz)[:, robot_geoms, 2].numpy()
    top = (gz + rbound).max(axis=1)
    term_np = terminated.numpy() if hasattr(terminated, "numpy") else np.asarray(terminated)
    for e in range(attempts):
      if done[e]:
        continue
      if abs(pos[e, 0] - bar_x) < 0.1 and np.isnan(head_at_bar[e]):
        head_at_bar[e] = top[e]
      if -pos[e, 0] > best_x[e] + 0.05:
        best_x[e] = -pos[e, 0]
        last_prog_t[e] = t
      if -pos[e, 0] >= length:
        finished[e] = True; done[e] = True; t_end[e] = t + dt
      elif term_np[e]:
        fell[e] = True; done[e] = True; t_end[e] = t + dt
      elif t - last_prog_t[e] > 10.0:  # stuck against something
        done[e] = True; t_end[e] = t + dt
    if done.all():
      break
  t_end[np.isnan(t_end)] = steps * dt
  quality = [meter.results(e, float(min(best_x[e], length))) for e in range(attempts)]
  env.close()
  rows = []
  for e in range(attempts):
    dist = float(min(best_x[e], length))
    prog = min(dist / length, 1.0)
    vel = dist / t_end[e] if t_end[e] else 0.0
    rows.append(dict(finished=bool(finished[e]), fell=bool(fell[e]), distance_m=round(dist, 2),
                     time_s=round(float(t_end[e]), 2), score=round(prog * 100 + vel * SPEED_WEIGHT, 1),
                     robot_top_z_at_bar=None if np.isnan(head_at_bar[e]) else round(float(head_at_bar[e]), 3),
                     quality=quality[e]))
  return rows, length


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("policies", nargs="+", help="name=path.onnx")
  ap.add_argument("--attempts", type=int, default=10)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--max_s", type=float, default=90.0, help="time limit per attempt")
  ap.add_argument("--json", default=None)
  ap.add_argument("--scenario", default="agility_course",
                  choices=("agility_course", "agility_mini", "agility_mini_stairs"))
  args = ap.parse_args()
  out = {}
  for item in args.policies:
    name, path = item.split("=", 1)
    rows, length = run_policy(path, args.attempts, args.seed, args.max_s, args.scenario)
    out[name] = rows
    fin = [r for r in rows if r["finished"]]
    print(f"\n{name}: {len(fin)}/{len(rows)} finished, {sum(r['fell'] for r in rows)} fell, "
          f"best score {max(r['score'] for r in rows):.1f}, mean {np.mean([r['score'] for r in rows]):.1f}"
          + (f", best time {min(r['time_s'] for r in fin):.1f} s" if fin else ""), flush=True)
    for i, r in enumerate(rows):
      state = "META" if r["finished"] else ("CAYÓ" if r["fell"] else "trabado")
      print(f"  #{i + 1:2d} {state:8s} {r['distance_m']:5.2f}/{length:.1f} m  {r['time_s']:5.1f} s  "
            f"score {r['score']:5.1f}  top z at bar {r['robot_top_z_at_bar']}", flush=True)
  print_quality_table(out)
  if args.json:
    with open(args.json, "w") as f:
      json.dump(out, f, indent=1)


def print_quality_table(out):
  """One row per policy: finish rate, score and the quality metrics, each
  the mean over the attempts that finished (all attempts if none did).
  Lower is better for every quality column."""
  from quality_metrics import SUMMARY
  head = ["policy", "meta", "score", "t s"] + [label for _, label in SUMMARY]
  rows = []
  for name, runs in out.items():
    fin = [r for r in runs if r["finished"]] or runs
    row = [name, f"{sum(r['finished'] for r in runs)}/{len(runs)}",
           f"{np.mean([r['score'] for r in runs]):.1f}", f"{np.mean([r['time_s'] for r in fin]):.1f}"]
    row += [f"{np.mean([r['quality'][k] for r in fin]):.3g}" for k, _ in SUMMARY]
    rows.append(row)
  w = [max(len(str(x)) for x in col) for col in zip(head, *rows)]
  print("\nCalidad (menor es mejor en cada métrica de calidad):")
  for r in [head] + rows:
    print("  " + "  ".join(str(x).rjust(n) for x, n in zip(r, w)), flush=True)


if __name__ == "__main__":
  main()
