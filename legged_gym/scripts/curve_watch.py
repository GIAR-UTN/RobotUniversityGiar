"""Regression watchdog over a training run's TensorBoard curves.
José, 2026-12-04: curves that suddenly collapse mid-training (sidestep, torque
smoothness) must not go unnoticed. For every reward term and key metric:
start, best, end (smoothed) and the worst sudden drop; flags anything whose
end is clearly worse than its best.
usage: python legged_gym/scripts/curve_watch.py <run_dir> [<run_dir> ...]
(run_dir = an rsl_rl log folder with events.out.tfevents.* files)"""
import glob, sys
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# Lower is better for these (errors, failures, jerk); higher for every reward
# term (penalty terms are logged negative, so "higher" = smaller penalty).
LOWER_BETTER = ("Metrics/twist/error_vel_xy", "Metrics/twist/error_vel_yaw", "Metrics/twist/error_height",
                "Episode_Termination/fell_over", "Episode_Metrics/mean_action_acc", "Metrics/slip_velocity_mean",
                "Metrics/landing_force_mean")
WATCH_FIRST = ("track_lin_vel_xy_fine", "track_linear_velocity", "error_vel_xy", "torque", "joint_acc",
               "action_rate", "mean_action_acc", "fell_over", "hand_")


def load(run):
    vals = {}
    for f in sorted(glob.glob(f"{run}/events.out.tfevents.*")):
        ea = EventAccumulator(f, size_guidance={"scalars": 0}); ea.Reload()
        for tag in ea.Tags()["scalars"]:
            for ev in ea.Scalars(tag):
                vals.setdefault(tag, {})[ev.step] = ev.value
    return {t: np.array(sorted(d.items())) for t, d in vals.items()}


def smooth(y, k):
    k = max(1, min(k, len(y)))
    return np.convolve(y, np.ones(k) / k, mode="valid")


for run in sys.argv[1:]:
    data = load(run)
    # Episode_Reward/* are per-episode sums: while episodes are still short
    # (the first iterations after a reset of the env pool) every penalty
    # looks tiny. Only judge the part where episodes already last >= 90 % of
    # their eventual length.
    ep = data.get("Train/mean_episode_length")
    settled = ep[np.argmax(ep[:, 1] >= 0.9 * ep[:, 1].max()), 0] if ep is not None else 0
    print(f"(judging from iteration {int(settled)} on, once episodes are full length)")
    print(f"\n=== {run.split('/')[-1]}  ({max(len(v) for v in data.values())} points)")
    rows = []
    for tag, arr in data.items():
        if not (tag.startswith("Episode_Reward/") or tag in LOWER_BETTER):
            continue
        y = arr[arr[:, 0] >= settled, 1]
        if len(y) < 20:
            continue
        s = smooth(y, max(5, len(y) // 25))
        sign = -1.0 if tag in LOWER_BETTER else 1.0
        g = sign * s                       # higher = better
        best_i = int(np.argmax(g))
        start, best, end = s[0], s[best_i], s[-1]
        scale = max(abs(best), abs(start), 1e-6)
        loss = (g[best_i] - g[-1]) / scale          # fraction lost since the best
        w = max(3, len(g) // 20)
        jumps = g[w:] - g[:-w]                      # worst drop over ~5% of the run
        worst_drop = float(-jumps.min()) / scale if len(jumps) else 0.0
        flag = "REGRESSION" if loss > 0.15 else ("dip" if worst_drop > 0.25 else "")
        rows.append((flag != "", any(k in tag for k in WATCH_FIRST), tag, start, best, end, loss, worst_drop, flag))
    rows.sort(key=lambda r: (not r[0], not r[1], -r[6]))
    print(f"{'term':48s} {'start':>9s} {'best':>9s} {'end':>9s} {'lost':>6s} {'drop':>6s}")
    for _, _, tag, a, b, e, loss, drop, flag in rows:
        print(f"{tag:48s} {a:9.4f} {b:9.4f} {e:9.4f} {loss*100:5.0f}% {drop*100:5.0f}%  {flag}")
