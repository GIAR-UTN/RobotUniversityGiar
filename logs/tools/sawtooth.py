"""Watch a training log for saw teeth (José, 2026-12-09: "observar las curvas de reward para
observar cualquier diente de sierra ... algo cae en algún momento y vuelve a subir").

usage: python3 logs/tools/sawtooth.py <training log> [--w 15] [--tol 0.15] [--all]

Reads every iteration's "Mean reward", "Mean episode length" and Episode_Reward/* terms,
smooths each with a running mean of --w iterations and reports, per curve, its start,
end and best, and every TOOTH: a fall of more than --tol of the curve's range below its
running best (higher is better for every curve, a penalty is better near 0), with where it
began, its bottom and whether it came back. A penalty that grows as the robot learns to move
more shows as one long fall: read it next to the rewards it pays for. Only curves with teeth are listed unless --all.
"""
import argparse
import re

ap = argparse.ArgumentParser()
ap.add_argument("log")
ap.add_argument("--w", type=int, default=15)
ap.add_argument("--tol", type=float, default=0.15)
ap.add_argument("--all", action="store_true")
ap.add_argument("--skip", type=int, default=30, help="first iterations left out: episodes are still filling the averages")
ap.add_argument("--min_range", type=float, default=0.01, help="curves that move less than this are skipped")
a = ap.parse_args()

KEYS = re.compile(r"^\s*(Mean reward|Mean episode length|Episode_Reward/\w+):\s*(-?[\d.]+(?:e-?\d+)?)\s*$")
series, it = {}, -1
for line in open(a.log, errors="replace"):
    if "Learning iteration" in line:
        it += 1
        continue
    m = KEYS.match(line)
    if m and it >= 0:
        series.setdefault(m.group(1), {})[it] = float(m.group(2))


def smooth(v, w):
    out, acc = [], []
    for x in v:
        acc.append(x)
        if len(acc) > w:
            acc.pop(0)
        out.append(sum(acc) / len(acc))
    return out


def teeth(v, tol):
    """Falls of more than tol x range below the running best, as (start, bottom, end or None, depth)."""
    rng = max(v) - min(v)
    if rng <= 1e-9:
        return []
    found, best, bi, low, li, inside = [], v[0], 0, None, None, False
    for i, x in enumerate(v):
        if not inside:
            if x >= best:
                best, bi = x, i
            elif best - x > tol * rng:
                inside, low, li = True, x, i
        else:
            if x < low:
                low, li = x, i
            if x >= best - 0.25 * tol * rng:  # back near where it fell from
                found.append((bi, li, i, (best - low) / rng))
                inside, best, bi = False, x, i
    if inside:
        found.append((bi, li, None, (best - low) / rng))
    return found


n = it + 1
print(f"{a.log}: {n} iterations, smoothing {a.w}, tooth = a fall over {a.tol:.0%} of the curve's range")
order = ["Mean reward", "Mean episode length"] + sorted(k for k in series if k.startswith("Episode_Reward/"))
for key in order:
    if key not in series:
        continue
    its = [i for i in sorted(series[key]) if i >= a.skip]
    if len(its) < 2:
        continue
    raw = [series[key][i] for i in its]
    v = smooth(raw, a.w)
    if max(v) - min(v) < a.min_range:
        continue  # a term that barely moves: its teeth are noise
    t = teeth(v, a.tol)  # higher is better for all: a penalty (negative) is better near 0
    if not t and not a.all:
        continue
    name = key.replace("Episode_Reward/", "")
    print(f"  {name:24} start {v[0]:9.4f}  end {v[-1]:9.4f}  best {max(v):9.4f}")
    for s, b, e, d in t:
        back = f"back at it {its[e]}" if e is not None else "NOT back yet"
        print(f"      tooth: falls from it {its[s]}, bottom at it {its[b]} ({d:.0%} of range), {back}")
