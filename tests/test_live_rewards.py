"""Live rewards for the info dock (MjlabAdapter._reward_tick) and the merge fallback of policy_info."""
import json
import os
import sys
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from legged_gym.control.mjlab_adapter import MjlabAdapter  # noqa: E402


class _RM:
    def __init__(self):
        self.v = {"a": 1.0, "b": -0.5}

    def get_active_iterable_terms(self, i):
        return [(k, [v]) for k, v in self.v.items()]


def _adapter(step=0):
    ad = MjlabAdapter.__new__(MjlabAdapter)
    ad.env = types.SimpleNamespace(reward_manager=_RM(), episode_length_buf=torch.tensor([step]), step_dt=0.02)
    return ad


def test_bins_average_steps_and_mark_resets():
    ad = _adapter(10)
    assert ad.live_rewards is None
    for k in range(5):
        ad.env.episode_length_buf[0] = 10 + k
        ad.before_step()
    b = ad.live_rewards["bins"]
    assert len(b) == 1 and b[0]["terms"] == {"a": 1.0, "b": -0.5} and b[0]["total"] == 0.5
    assert b[0]["reset"] is False and ad.live_rewards["dt_s"] == 0.1
    ad.env.reward_manager.v = {"a": 3.0, "b": 0.0}
    ad.env.episode_length_buf[0] = 0  # a new episode
    for _ in range(5):
        ad.before_step()
    b = ad.live_rewards["bins"]
    assert len(b) == 2 and b[1]["i"] == 2 and b[1]["reset"] is True and b[1]["terms"]["a"] == 3.0


def test_keeps_only_recent_bins():
    ad = _adapter()
    for _ in range(5 * (MjlabAdapter.LIVE_BINS_KEPT + 7)):
        ad.before_step()
    b = ad.live_rewards["bins"]
    assert len(b) == MjlabAdapter.LIVE_BINS_KEPT and b[-1]["i"] == MjlabAdapter.LIVE_BINS_KEPT + 7


def test_merge_shows_its_bases_curves(tmp_path, monkeypatch):
    from legged_gym.control import training
    monkeypatch.setattr(training, "POLICIES_DIR", tmp_path)
    for name, meta in {"merge": {"base_policy": "mid"}, "mid": {"base_policy": "run"},
                       "run": {"metrics": {"final": {"reward": 1}}}, "lone": {}}.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "meta.json").write_text(json.dumps(meta))
    tm = training.TrainingManager.__new__(training.TrainingManager)
    info = tm.policy_info("merge")
    assert info["metrics_from"] == "run" and info["metrics"]["final"]["reward"] == 1
    assert "metrics" not in tm.policy_info("lone")
