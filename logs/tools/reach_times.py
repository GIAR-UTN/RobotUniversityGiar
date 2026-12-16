"""How long the live policy takes to get to a point (José, 2026-12-09): uses the web's own sim
(port 9017) in Random points mode, so the trainings behind are not disturbed.

usage: python3 logs/tools/reach_times.py --points 60 --z_max 0.2 --out logs/point_volume/reach_<name>.json

Per point: its distance from the robot when it appears (walk_target.distance at the first
sample), its zone and height, the time the adapter says both palms got within 12 cm (or a miss
at 20 s), and the time the hands SETTLE: the worst palm error stays within 3 cm of its final
value for 1 s. Prints a table by distance band, so the order interval can be fitted to it."""
import argparse
import asyncio
import json
import statistics
import time

import websockets

ap = argparse.ArgumentParser()
ap.add_argument("--points", type=int, default=60)
ap.add_argument("--z_max", type=float, default=0.2)
ap.add_argument("--hz", type=float, default=10)
ap.add_argument("--out", required=True)
ap.add_argument("--keep_on", action="store_true", help="leave Random points on at the end")
a = ap.parse_args()

_id = 0


async def call(w, method, **params):
    global _id
    _id += 1
    me = _id
    await w.send(json.dumps({"id": me, "method": method, "params": params}))
    while True:
        r = json.loads(await w.recv())
        if r.get("id") == me:
            if "error" in r and r["error"]:
                raise RuntimeError(r["error"])
            return r.get("result")


def settle_time(series, band=0.03, hold=1.0):
    """First t after which the worst palm error stays within band of the final value for hold s."""
    if len(series) < 3:
        return None
    final = series[-1][1]
    for i, (t, _) in enumerate(series):
        rest = [e for tt, e in series[i:] if tt <= t + hold]
        if series[-1][0] - t >= hold * 0.9 and all(abs(e - final) <= band for e in rest):
            return round(t, 2)
    return None


async def main():
    async with websockets.connect("ws://localhost:9017/ws", max_size=None) as w:
        s = await call(w, "status")
        policy = s.get("active")
        await call(w, "set_random_points", on=True, z_max=a.z_max)
        rows, cur, last_n, t0 = [], None, None, time.time()
        while len(rows) < a.points:
            s = await call(w, "status")
            wt = s.get("walk_target") or {}
            r = wt.get("random")
            if r is None:
                await asyncio.sleep(1 / a.hz)
                continue
            if r["n"] != last_n:
                if cur is not None:
                    cur["settle_s"] = settle_time(cur.pop("series"))
                    rows.append(cur)
                    print(f"{len(rows):3d} d0 {cur['d0_m']:.2f} m  {cur['zone']:5s} z {cur['z']:.2f}  "
                          f"reach {cur['reach_s']}  settle {cur['settle_s']}  best {cur['best_m']}", flush=True)
                last_n = r["n"]
                cur = {"n": r["n"], "d0_m": wt.get("distance"), "zone": r["zone"], "z": r["point"][2],
                       "reach_s": None, "best_m": None, "series": []}
            hands = [h for h in wt.get("hands") or [] if h and h.get("palm_m") is not None]
            if hands:
                cur["series"].append((r["elapsed_s"], max(h["palm_m"] for h in hands)))
            cur["reach_s"] = r["reached_s"]
            cur["best_m"] = r["best_m"]
            await asyncio.sleep(1 / a.hz)
        if not a.keep_on:
            await call(w, "set_random_points", on=False)
    by = {}
    for x in rows:
        band = "green" if x["zone"] == "green" else ("<1 m" if x["d0_m"] < 1 else ("1-2 m" if x["d0_m"] < 2 else ">2 m"))
        by.setdefault(band, []).append(x)
    summary = {}
    for band, xs in by.items():
        got = [x["reach_s"] for x in xs if x["reach_s"] is not None]
        st = [x["settle_s"] for x in xs if x["settle_s"] is not None]
        summary[band] = {"n": len(xs), "reached": len(got), "reach_mean_s": round(statistics.mean(got), 2) if got else None,
                         "reach_p90_s": round(sorted(got)[int(0.9 * (len(got) - 1))], 2) if got else None,
                         "settle_mean_s": round(statistics.mean(st), 2) if st else None,
                         "d0_mean_m": round(statistics.mean(x["d0_m"] for x in xs), 2)}
    out = {"policy": policy, "z_max": a.z_max, "wall_s": round(time.time() - t0), "summary": summary, "points": rows}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(summary, indent=1))


asyncio.run(main())
