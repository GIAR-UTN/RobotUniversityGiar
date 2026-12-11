"""Antagonist family: two muscles per joint, body sensors only, a target per
hand (José, 2026-12-05). See g1_edu_antagonist_env_cfg.py.

ONE task, Rugiar-G1Edu-Antagonist: the structure never changes between
policies. Movements are training stages (--stage stand|walk in
mjlab_train.py), not tasks."""
from mjlab.rl import MjlabOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg

from .g1_edu_antagonist_env_cfg import DEFAULT_STAGE, STAGES, rugiar_g1_edu_antagonist_env_cfg  # noqa: F401

TASK = "Rugiar-G1Edu-Antagonist"

_rl_cfg = unitree_g1_ppo_runner_cfg()
_rl_cfg.experiment_name = "rugiar_g1_edu_antagonist"
# Raw observations, like the hands family: the first actor is grafted from
# g1edu_hands_v6.8 (graft_policy.py), and a running normalizer would change
# the function the grafted weights compute.
_rl_cfg.actor.obs_normalization = False

register_mjlab_task(
    task_id=TASK,
    env_cfg=rugiar_g1_edu_antagonist_env_cfg(),
    play_env_cfg=rugiar_g1_edu_antagonist_env_cfg(play=True),
    rl_cfg=_rl_cfg,
    runner_cls=MjlabOnPolicyRunner,
)
