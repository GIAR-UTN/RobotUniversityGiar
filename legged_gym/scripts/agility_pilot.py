"""Drive the LIVE viewer through the agility course, attempt after attempt,
so the runs can be watched in the usual control web.

It talks to the running driver's control WebSocket (the same protocol the
web UI and the rugiar MCP use) -- it never starts a simulator of its own.
Per attempt: switch to the policy, restart, then steer with the waypoint
pilot of agility_eval.py from the ~10 Hz status broadcast (position and
heading), sending set_command (vx, vy, yaw rate, height) on every update.

The driver must run the 'agility_course' scenario on an mjlab hands task:
  rugiar_driver_mjlab.py --task Rugiar-G1Edu-Hands --scenario agility_course ...

usage:
  python legged_gym/scripts/agility_pilot.py [--url ws://localhost:9017/ws] \\
      [--attempts 10] [--json out.json] [--speak] policy_name [policy_name ...]
"""
from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import os
import subprocess
import sys
import time

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(R)
sys.path.append(os.path.dirname(__file__))

import numpy as np  # noqa: E402
import websockets  # noqa: E402

from agility_eval import SPEED_WEIGHT, course, next_waypoint, pilot_command  # noqa: E402

_ids = itertools.count(1)
TRACE = bool(os.environ.get("AGILITY_TRACE"))


class Link:
  def __init__(self, ws):
    self.ws = ws
    self.status = None
    self.replies = {}

  async def pump(self):
    async for raw in self.ws:
      msg = json.loads(raw)
      if msg.get("method") == "status":
        self.status = msg["result"]
      elif "id" in msg:
        self.replies[msg["id"]] = msg

  async def call(self, method, **params):
    i = next(_ids)
    await self.ws.send(json.dumps({"id": i, "method": method, "params": params}))
    for _ in range(100):
      if i in self.replies:
        r = self.replies.pop(i)
        if "error" in r:
          raise RuntimeError(f"{method}: {r['error']}")
        return r.get("result")
      await asyncio.sleep(0.05)
    raise TimeoutError(method)

  async def next_status(self):
    old = self.status
    while self.status is old:
      await asyncio.sleep(0.01)
    return self.status


def pose(st):
  t = st.get("telemetry") or {}
  xy = (t.get("base_pos_xy") or {}).get("value")
  yaw = (t.get("base_yaw") or {}).get("value")
  h = (t.get("base_height") or {}).get("value")
  return xy, yaw, h


async def attempt(link, wps, length, bar_x, max_s, rng):
  await link.call("set_command", vx=0.0, vy=0.0, yaw=0.0, height=0.72, grip=[0.0, 0.0])
  await link.call("restart")
  await asyncio.sleep(2.5)  # reset + settle standing
  speed_k, gain_k = rng.uniform(0.9, 1.1), rng.uniform(0.85, 1.15)
  y_off = rng.uniform(-0.08, 0.08, len(wps))
  i, best, t_prog = 0, 0.0, 0.0
  t0 = time.time()
  outcome = "timeout"
  while (t := time.time() - t0) < max_s:
    st = await link.next_status()
    xy, yaw, h = pose(st)
    if xy is None or yaw is None:
      raise RuntimeError("the driver reports no base_pos_xy/base_yaw (needs the mjlab driver of this branch)")
    if st.get("safety_tripped") or (h is not None and h < 0.3):
      outcome = "fell"
      break
    if -xy[0] > best + 0.05:
      best, t_prog = -xy[0], t
    if -xy[0] >= length:
      outcome = "finished"
      break
    if t - t_prog > 10.0:
      outcome = "stuck"
      break
    i = next_waypoint(i, wps, xy[0], xy[1], y_off)
    vx, vy, wz, hc = pilot_command(xy[0], xy[1], yaw, wps[i], y_off[i], speed_k, gain_k, bar_x)
    await link.call("set_command", vx=vx, vy=vy, yaw=wz, height=hc, grip=[0.0, 0.0])
    if TRACE and int(t * 2) != int((t - 0.1) * 2):
      cmd = st.get("command", {})
      print(f"  t {t:5.1f} x {xy[0]:+6.2f} y {xy[1]:+5.2f} yaw {yaw:+5.2f} wp {i} -> cmd {vx:.2f} {vy:+.2f} "
            f"{wz:+.2f} h {hc:.2f} | applied {cmd.get('vx', 0):.2f} {cmd.get('vy', 0):+.2f} {cmd.get('yaw', 0):+.2f} "
            f"lim {st.get('operator_speed_limit')}", flush=True)
  elapsed = time.time() - t0
  await link.call("set_command", vx=0.0, vy=0.0, yaw=0.0, height=0.72, grip=[0.0, 0.0])
  dist = min(max(best, 0.0), length)
  return dict(outcome=outcome, distance_m=round(dist, 2), time_s=round(elapsed, 1),
              score=round(dist / length * 100 + dist / elapsed * SPEED_WEIGHT, 1))


def speak(text):
  subprocess.run(["las", "speak", text, "--name", "RuGIAR"], capture_output=True)


async def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("policies", nargs="+")
  ap.add_argument("--url", default="ws://localhost:9017/ws")
  ap.add_argument("--attempts", type=int, default=10)
  ap.add_argument("--max_s", type=float, default=90)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--json", default=None)
  ap.add_argument("--speak", action="store_true", help="announce each policy and its result (las speak)")
  args = ap.parse_args()
  wps, length, bar_x = course()
  rng = np.random.default_rng(args.seed)
  out = {}
  async with websockets.connect(args.url, max_size=None) as ws:
    link = Link(ws)
    pump = asyncio.create_task(link.pump())
    await link.next_status()
    for name in args.policies:
      await link.call("request_switch", name=name)
      for _ in range(100):
        if (link.status or {}).get("active") == name:
          break
        await asyncio.sleep(0.1)
      if args.speak:
        speak(f"Carreras con {name.replace('g1edu_hands_', 'la ').replace('_', ' punto ')}.")
      rows = []
      for k in range(args.attempts):
        r = await attempt(link, wps, length, bar_x, args.max_s, rng)
        rows.append(r)
        print(f"{name} #{k + 1:2d} {r['outcome']:8s} {r['distance_m']:5.2f}/{length:.1f} m "
              f"{r['time_s']:5.1f} s  score {r['score']:5.1f}", flush=True)
      out[name] = rows
      fin = [r for r in rows if r["outcome"] == "finished"]
      line = (f"{name}: {len(fin)}/{len(rows)} finished, best score {max(r['score'] for r in rows):.1f}, "
              f"mean {np.mean([r['score'] for r in rows]):.1f}"
              + (f", best time {min(r['time_s'] for r in fin):.1f} s" if fin else ""))
      print(line, flush=True)
      if args.speak:
        speak(f"{len(fin)} de {len(rows)} llegaron a la meta.")
      if args.json:
        with open(args.json, "w") as f:
          json.dump(out, f, indent=1)
    pump.cancel()


if __name__ == "__main__":
  asyncio.run(main())
