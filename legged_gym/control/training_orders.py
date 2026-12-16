"""What a training asks of the robot, in words: the orders its command draws, read from the
stage's own config, so the web's Orchestration says what the trainer really does."""
from __future__ import annotations


def _r(v, unit="") -> str:
    lo, hi = (f"{x:.2f}".rstrip("0").rstrip(".") or "0" for x in v)
    return f"{lo} to {hi}{' ' + unit if unit else ''}"


def describe(cfg) -> list:
    """Lines for one stage's env config."""
    c, out = next(iter(cfg.commands.values()), None), []
    if c is None:
        return out
    every = f"A new order every {_r(c.resampling_time_range, 's')}"
    if hasattr(c, "ranges"):  # a velocity joystick
        r = c.ranges
        out += [f"{every}, drawn at random in these ranges.",
                f"Walk: {_r(r.lin_vel_x, 'm/s')} ahead (negative = backwards), {_r(r.lin_vel_y, 'm/s')} sideways.",
                f"Turn: {_r(r.ang_vel_z, 'rad/s')}."]
        shares = [(c.rel_standing_envs, "stand still"), (getattr(c, "rel_lateral_envs", 0), "only sidestep"),
                  (getattr(c, "rel_turn_envs", 0), "only turn in place")]
        said = ", ".join(f"{p:.0%} {what}" for p, what in shares if p)
        if said:
            out.append(f"Of all the orders: {said}.")
        if hasattr(c, "height_range"):
            out.append(f"Body height: {_r(c.height_range, 'm')}.")
        if hasattr(c, "grip_range"):
            out.append("Each hand: from open (0) to closed (1).")
    elif c.rel_stand >= 1.0:
        out.append("No order at all: both sticks released. It has to stay standing.")
    elif c.walk_point:
        out += [f"{every} at the most: points for the hands, {_r(c.walk_z, 'm')} above the floor.",
                f"{c.rel_stand:.0%} of the orders ask for nothing: it stands."]
    else:
        out.append(f"{every}: a direction, all around, and how far the stick is pushed.")
        if c.walk_two:
            out.append(f"{c.rel_different:.0%} give each hand its own direction (it turns the angle between them), "
                       f"{c.rel_one_hand:.0%} move only one stick.")
        else:
            out.append("Both sticks say the same.")
        out.append(f"{c.rel_stand:.0%} of the orders release the sticks: it stands.")
    push = cfg.events.get("push_robot")
    if push is not None:
        p = push.params
        v = max(p["max_xy"]) if "max_xy" in p else max(abs(x) for x in (*p["velocity_range"]["x"], *p["velocity_range"]["y"]))
        out.append(f"While it trains, a push from any side every {_r(push.interval_range_s, 's')}, up to {v:g} m/s.")
    return out
