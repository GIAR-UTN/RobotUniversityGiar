"""Moving-tile floor (mjlab_tasks/moving_tiles.py): the tiles change twice per
PPO rollout (24 steps), stay within [0, max_height], and the feet's ground
contact sensor sees them.

  SIMULATOR=mjlab .venv-mjlab/bin/python tests/test_moving_tiles.py
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(REPO)
os.environ.setdefault("SIMULATOR", "mjlab")

import torch  # noqa: E402


def main():
    from mjlab_tasks import moving_tiles as mt
    from mjlab_tasks.antagonist.graft_policy import build

    env, wrapped, _ = build(2, "cpu", 1, "Rugiar-G1Edu-Antagonist", stage="stand_tiles")
    env.reset()
    st = env._rugiar_moving_tiles
    tops = []
    for _ in range(48):
        wrapped.step(torch.zeros(2, env.action_manager.total_action_dim))
        tops.append(env.sim.data.mocap_pos[0, st.mocap_ids, 2].clone() + mt.TILE_HALF_THICK)
    tops = torch.stack(tops)
    assert float(tops.min()) >= -1e-5 and float(tops.max()) <= mt.MAX_HEIGHT + 1e-5, "tile height out of range"
    moving = (tops[1:] - tops[:-1]).abs().amax(-1) > 1e-6
    # One rollout (24 steps) -> 2 changes, each a ramp of RAMP_STEPS moving
    # steps. Only the first rollout is counted: with zero actions the robot
    # may fall later, and a reset restarts the schedule.
    first = moving[:24]
    starts = int((first[1:] & ~first[:-1]).sum()) + int(first[0])
    assert starts == 24 // mt.CHANGE_EVERY, f"expected {24 // mt.CHANGE_EVERY} changes per rollout, saw {starts}"
    found = env.scene["feet_ground_contact"].data.found
    assert float(found.sum()) > 0, "feet never touch the tiles"
    print("ok: changes", starts, "max top", round(float(tops.max()), 4))


if __name__ == "__main__":
    main()
