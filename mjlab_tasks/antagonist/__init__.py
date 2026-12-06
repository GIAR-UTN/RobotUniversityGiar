"""Antagonist family: two muscles per joint, body sensors only, a target per
hand (José, 2026-12-05). See g1_edu_antagonist_env_cfg.py."""
from mjlab.rl import MjlabOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg

from .g1_edu_antagonist_env_cfg import (rugiar_g1_edu_antagonist_env_cfg, rugiar_g1_edu_antagonist_stand_env_cfg,
                                         rugiar_g1_edu_antagonist_walk_env_cfg)

_rl_cfg = unitree_g1_ppo_runner_cfg()
_rl_cfg.experiment_name = "rugiar_g1_edu_antagonist"
# Raw observations, like the hands family: the first actor is grafted from
# g1edu_hands_v6.8 (graft_policy.py), and a running normalizer would change
# the function the grafted weights compute.
_rl_cfg.actor.obs_normalization = False

register_mjlab_task(
    task_id="Rugiar-G1Edu-Antagonist",
    env_cfg=rugiar_g1_edu_antagonist_env_cfg(),
    play_env_cfg=rugiar_g1_edu_antagonist_env_cfg(play=True),
    rl_cfg=_rl_cfg,
    runner_cls=MjlabOnPolicyRunner,
)

# The family's first policy: walking only (both targets = one goal ahead or behind).
register_mjlab_task(
    task_id="Rugiar-G1Edu-Antagonist-Walk",
    env_cfg=rugiar_g1_edu_antagonist_walk_env_cfg(),
    play_env_cfg=rugiar_g1_edu_antagonist_walk_env_cfg(play=True),
    rl_cfg=_rl_cfg,
    runner_cls=MjlabOnPolicyRunner,
)

# Curriculum stage 1: stand still and take pushes cleanly (then walk).
register_mjlab_task(
    task_id="Rugiar-G1Edu-Antagonist-Stand",
    env_cfg=rugiar_g1_edu_antagonist_stand_env_cfg(),
    play_env_cfg=rugiar_g1_edu_antagonist_stand_env_cfg(play=True),
    rl_cfg=_rl_cfg,
    runner_cls=MjlabOnPolicyRunner,
)
