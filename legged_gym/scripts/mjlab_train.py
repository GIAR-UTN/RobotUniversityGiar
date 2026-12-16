"""
Training worker for **mjlab** tasks — the mjlab sibling of
legged_gym/scripts/web_train.py, launched by legged_gym/control/training.py
(TrainingManager.start()) as a subprocess under `.venv-mjlab`, one per
"Create Policy" job whose task lives in mjlab's registry (e.g.
Rugiar-G1-Mimic). Item 4 of HANDOFF_mimic_motion_library_ux.md; the frozen
design it implements is docs/mjlab_training_contract.md.

This is a real PORT of mjlab's own `mjlab/scripts/train.py::run_train()` —
the same relationship legged_gym/scripts/process_reference_motion_mjlab.py
has to its upstream converter — not a subprocess wrapper around mjlab's
tyro CLI. What's dropped from upstream: tyro (this repo's jobs are composed
by TrainingManager as plain argv, and the shared flag vocabulary with
web_train.py is the point), wandb (see --result_path/--progress_path below:
the parent process polls files, and forcing the tensorboard logger is what
keeps a job from needing a wandb login — see agent_cfg.logger below),
torchrunx multi-GPU, and video recording. What's added on top of upstream:
the same budget/chunking, progress-file and result-file contract
web_train.py already has with TrainingManager, plus a stateless ONNX export.

Three things here are deliberately NOT copied from web_train.py, because
mjlab's config model differs (see docs/mjlab_training_contract.md §6, §7, §4):

  - reward overrides go through `env_cfg.rewards[<term>].weight` (mjlab's
    rewards are a plain dict of RewardTermCfg) rather than Genesis's
    `env_cfg.rewards.scales.<term>` class attributes;
  - the iteration budget is counted by OUR OWN counter, never by deltas of
    `runner.current_learning_iteration` — rsl-rl 5.x sets that to the LAST
    iteration index, not last+1, so it advances by chunk-1 per resumed
    chunk (web_train.py's delta arithmetic would silently under-count here);
  - the exported policy is written by MjlabOnPolicyRunner's OWN
    export_policy_to_onnx, called explicitly on the parent class, to get a
    1-input/1-output (obs -> actions) graph. The tracking runner's
    auto-export is a 2-input/7-output graph that load_onnx_backend() would
    route to OnnxExplicitStatePolicy and drive with the wrong tensor fed
    back as `time_step` — silently wrong, no crash. See §4.

Usage (as composed by TrainingManager; also runnable by hand):
    CUDA_VISIBLE_DEVICES="" SIMULATOR=mjlab .venv-mjlab/bin/python \\
        legged_gym/scripts/mjlab_train.py --task Rugiar-G1-Mimic \\
        --name my_mimic_policy --num_envs 64 --max_iterations 500 \\
        --motion_file resources/reference_motion/unitree_g1/mjlab_run/dance1_subject2.npz \\
        --reward_scale motion_body_pos 2.0 \\
        --result_path /tmp/result.json --progress_path /tmp/progress.json
"""
import os
import sys
from pathlib import Path

REPO_ROOT = str(Path(__file__).resolve().parents[2])

# R1 (docs/mjlab_migration.md): the repo root has to be ON sys.path (that's
# the only place `mjlab_tasks` and `legged_gym` live) but LAST, so PyPI
# rsl-rl-lib in .venv-mjlab/site-packages wins over this repo's vendored
# top-level rsl_rl/ package. Same reorder rugiar_driver_mjlab.py and
# tests/conftest.py apply. Must run before any mjlab/rsl_rl/legged_gym
# import — and it is also what makes an inherited PYTHONPATH=<repo root>
# harmless, since that entry gets filtered and re-appended last.
sys.path = [p for p in sys.path if p not in ("", ".", REPO_ROOT)] + [REPO_ROOT]

# legged_gym/__init__.py refuses to import without this, and 'mjlab' is the
# value that makes it skip the Genesis/Isaac import entirely (there is no
# Genesis in this venv, by design). setdefault, not assignment, so an
# explicitly-set value still surfaces as the error it should be.
os.environ.setdefault("SIMULATOR", "mjlab")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from dataclasses import asdict  # noqa: E402
from datetime import datetime  # noqa: E402

import mjlab_tasks  # noqa: F401,E402 - import side effect: registers Rugiar-G1-Mimic
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks import registry  # noqa: E402
from mjlab.utils.torch import configure_torch_backends  # noqa: E402

# Iterations run per learn() call before re-checking the wall-clock deadline —
# same constant and same rationale as web_train.py:59 (small enough that a
# --max_minutes budget is honored within roughly this much overshoot, large
# enough that per-chunk overhead stays negligible).
TIME_BUDGET_CHUNK_ITERS = 10

# web_train.py flags with no mjlab analogue at all. Declared on the parser
# (so a stale caller gets a real explanation instead of argparse's bare
# "unrecognized arguments") and then rejected in one message listing
# everything that was supplied.
INAPPLICABLE = (
    "cmd_vx_range", "cmd_vy_range", "cmd_yaw_range", "base_height_target",
    "lin_vel_z_target", "ang_vel_xy_target", "orientation_tilt_target",
    "push_robots", "max_push_vel_xy", "push_interval_s", "push_dir",
)


def build_parser() -> argparse.ArgumentParser:
    """Split out from main() so the CLI surface itself (which flags exist,
    which are rejected) is unit-testable without constructing an mjlab env."""
    parser = argparse.ArgumentParser(
        description="Train (or fine-tune) and export one mjlab policy — worker process "
                    "for the control web's Create Policy panel (mjlab tasks only)")
    parser.add_argument('--task', type=str, required=True,
                        help="mjlab registry task id (e.g. Rugiar-G1-Mimic)")
    parser.add_argument('--name', type=str, required=True,
                        help="the policy's display name once loaded into the control web; "
                             "also agent_cfg.run_name and the log-dir suffix")
    parser.add_argument('--max_iterations', type=int, default=None,
                        help="stop after this many learning iterations RUN BY THIS JOB "
                             "(not an absolute rsl-rl iteration index — see the budget loop)")
    parser.add_argument('--max_minutes', type=float, default=None,
                        help="stop after this many minutes of wall-clock training time")
    parser.add_argument('--num_envs', type=int, default=64,
                        help="env_cfg.scene.num_envs (the registered default is 1)")
    parser.add_argument('--motion_file', type=str, default=None,
                        help="reference-motion .npz to train against — repo-root-relative or "
                             "absolute. REQUIRED for a tracking task (its registered command "
                             "term has no default clip)")
    parser.add_argument('--choreo', type=float, default=None,
                        help="share of episodes (0..1) that play choreographies.json's train cases")
    parser.add_argument('--choreo_dur_scale', type=str, default=None,
                        help="'lo,hi': each case's step durations times a factor in [lo, hi], e.g. '0.6,1.0'")
    parser.add_argument('--choreo_weights', type=str, default=None,
                        help="per-tag case weights, e.g. 'lateral=3,crouch=2,cut=2'")
    parser.add_argument('--device', type=str, default='cpu',
                        help="torch/mujoco device for both the env and the runner ('cpu', 'cuda:0')")
    parser.add_argument('--native_physics', action='store_true', default=False,
                        help="step the physics with native MuJoCo on a CPU thread pool instead of "
                             "mujoco_warp (env must be on cpu): ~11x faster on a Mac, same "
                             "rewards/obs/DR (mjlab_tasks/native_physics.py)")
    parser.add_argument('--native_threads', type=int, default=None,
                        help="worker threads for --native_physics (default: cores - 2)")
    parser.add_argument('--policy_device', type=str, default=None,
                        help="device for the policy/PPO update when it differs from the env's, "
                             "e.g. 'mps' (Apple GPU) with a cpu env; default: --device")
    parser.add_argument('--fresh_optimizer', action='store_true', default=False,
                        help="with --from_checkpoint, start Adam from scratch at the config's "
                             "learning rate instead of resuming the checkpoint's optimizer")
    parser.add_argument('--learning_rate', type=float, default=None,
                        help="start PPO at this learning rate (overrides the config's AND a "
                             "resumed optimizer's). For a grafted checkpoint (graft_policy.py), "
                             "whose Adam is fresh, use ~1e-4: 1e-3 on fresh moments wrecked v6")
    parser.add_argument('--stage', type=str, default=None,
                        help="training stage of a family that has them (Rugiar-G1Edu-Antagonist: "
                             "stand | stand_tiles | walk | walk_two | walk_far | walk_point | point_volume). Same network and task; only the command, reward "
                             "weights and pushes used while training change")
    parser.add_argument('--point_z_max', type=float, default=None,
                        help="stage point_volume: top of the points' heights (m) for this run, the "
                             "curriculum's portion (José, 2026-12-09: from the floor up, a portion at a time)")
    parser.add_argument('--point_z_min', type=float, default=None,
                        help="stage point_volume: lowest point height (m); also drops the stage's share of "
                             "floor points (José, 2026-12-11: forget the floor for a while, it cannot even reach it)")
    parser.add_argument('--point_mix', type=float, nargs=3, default=None, metavar=('STAND', 'NEAR', 'APPROACH'),
                        help="--stage point_volume: shares of the orders with no point, a point already in "
                             "reach, a fixed point in the blue it walks up to (the rest: far points held)")
    parser.add_argument('--point_z_new', type=float, default=None,
                        help="stage point_volume with --point_z_max: the last portion's top; 40 %% of the "
                             "points go between it and --point_z_max, the slice that is new")
    parser.add_argument('--order_fit', type=float, nargs=3, default=None, metavar=('A', 'B', 'HOLD'),
                        help="stages walk_point/point_volume: most orders last A + B x d0 + HOLD s (d0 = "
                             "farthest hand to its point, m), the settling time (José, 2026-12-09: train "
                             "the transient); settle_calib.py gives A, B. Default: the stage's old lengths")
    parser.add_argument('--rel_order_fit', type=float, default=None,
                        help="with --order_fit: share of the orders sized by it (default 0.7); the rest "
                             "keep the long stays")
    parser.add_argument('--hand_near', type=float, default=None,
                        help="stages walk_point/point_volume: share of the orders whose points are brought "
                             "right next to the hands, more above than below (José, 2026-12-10: like a "
                             "baby learning to grab); they last --hand_near_s")
    parser.add_argument('--brake_decel', type=float, default=None,
                        help="far orders: the asked speed is at most sqrt(2 x this x metres left) (m/s^2), "
                             "so it slows down in time instead of overshooting into the green")
    parser.add_argument('--hand_near_s', type=float, default=None, help="with --hand_near: order length (s), fixed")
    parser.add_argument('--hand_near_up', type=float, default=None, help="with --hand_near: P(point above the hand)")
    parser.add_argument('--hand_near_dist', type=float, nargs=2, default=None, metavar=('LO', 'HI'),
                        help="with --hand_near: distance from the hand (m), dense near LO")
    parser.add_argument('--critic_warmup', type=int, default=0,
                        help="iterations with the actor frozen before training starts, so a "
                             "fresh critic learns the value of an inherited actor first (not "
                             "counted in --max_iterations)")
    parser.add_argument('--anchor_coef', type=float, default=0.0,
                        help="with --from_checkpoint: weight of KL(current || starting actor) in "
                             "the PPO loss, so that RL improves the inherited behaviour instead "
                             "of forgetting it (0 = off)")
    parser.add_argument('--from_checkpoint', type=str, default=None,
                        help="fine-tune from this checkpoint's weights (optimizer state NOT "
                             "carried over, and the iteration counter is NOT resumed — this "
                             "job's budget always starts at zero)")
    parser.add_argument('--reward_scale', type=str, nargs=2, action='append', default=None,
                        metavar=('NAME', 'VALUE'),
                        help="override one reward-term weight, e.g. --reward_scale motion_body_pos 2.0 "
                             "— repeatable. NAME is any key of this task's env_cfg.rewards dict "
                             "(for Rugiar-G1-Mimic: motion_global_root_pos, motion_global_root_ori, "
                             "motion_body_pos, motion_body_ori, motion_body_lin_vel, "
                             "motion_body_ang_vel, action_rate_l2, joint_limit, self_collisions). "
                             "Positive rewards, negative penalizes; setting exactly 0.0 makes "
                             "RewardManager skip the term entirely (its chart series stays, at 0)")
    parser.add_argument('--hand_pull', type=float, nargs=2, default=None, metavar=('NEWTONS', 'ITERS'),
                        help="stages walk_point/point_volume: an external spring pulls each palm towards its "
                             "point (José, 2026-12-13: 'agarrarle la mano y decirle: es aquí'), up to NEWTONS per "
                             "hand, only within reach (hand_share), fading linearly to 0 over ITERS iterations so "
                             "the policy has to take over. The rewards for touching are felt while it pulls")
    parser.add_argument('--noise_std', type=float, default=None,
                        help="with --from_checkpoint: raise every action's exploration std to at least this "
                             "(raw muscle units; the checkpoints sit at 0.01-0.12 and never move with "
                             "entropy_coef 0). José, 2026-12-13: an 'electroshock' of noise so the policy takes "
                             "big jumps; std stays learnable and settles back on its own")
    parser.add_argument('--entropy_coef', type=float, default=None,
                        help="PPO's exploration-noise bonus weight (default: the task's own "
                             "agent_cfg.algorithm.entropy_coef)")
    parser.add_argument('--seed', type=int, default=None,
                        help="RNG seed for both env and agent (default: the task's own agent_cfg.seed)")
    parser.add_argument('--headless', action='store_true', default=True,
                        help="accepted and IGNORED — training never opens a viewer. Exists only so "
                             "the shared flag list on the TrainingManager side needn't special-case it")
    parser.add_argument('--result_path', type=str, required=True,
                        help="JSON {policy_path, task, name, iterations_done, stopped_reason, "
                             "train_checkpoint_path, ...} written here on success — the parent "
                             "process polls for this file rather than parsing stdout")
    parser.add_argument('--progress_path', type=str, default=None,
                        help="JSON {iterations_done, elapsed_s, updated_at, ...} overwritten once "
                             "per learning iteration, for the parent to show live progress")

    # --- accepted by argparse purely so they can be rejected with a real message ---
    for flag in ('--cmd_vx_range', '--cmd_vy_range', '--cmd_yaw_range'):
        parser.add_argument(flag, type=float, nargs=2, default=None, metavar=('LO', 'HI'),
                            help=argparse.SUPPRESS)
    for flag in ('--base_height_target', '--lin_vel_z_target', '--ang_vel_xy_target',
                 '--orientation_tilt_target', '--max_push_vel_xy', '--push_interval_s'):
        parser.add_argument(flag, type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument('--push_robots', type=str, default=None, choices=['on', 'off'],
                        help=argparse.SUPPRESS)
    parser.add_argument('--push_dir', type=str, default=None,
                        choices=['behind', 'front', 'left', 'right'], help=argparse.SUPPRESS)
    parser.add_argument('--cpu', action='store_true', default=False, help=argparse.SUPPRESS)
    parser.add_argument('--gpu', action='store_true', default=False, help=argparse.SUPPRESS)
    return parser


def validate_cli(parser: argparse.ArgumentParser, cli: argparse.Namespace) -> None:
    """Every check that doesn't need mjlab's registry — see main() for the
    two that do (unknown reward term, missing clip for a tracking task).
    Exits with argparse's code 2; TrainingManager surfaces that as
    "mjlab_train.py exited with code <rc> — see <log>"."""
    if cli.max_iterations is None and cli.max_minutes is None:
        parser.error("give at least one of --max_iterations / --max_minutes")

    supplied = [f"--{n}" for n in INAPPLICABLE if getattr(cli, n) not in (None, False)]
    if supplied:
        parser.error(f"{', '.join(supplied)} do not apply to mjlab task '{cli.task}' — "
                     f"a motion-tracking task has no velocity-command envelope, no "
                     f"base-height/tilt reward targets and no push domain randomization "
                     f"(see legged_gym/control/mjlab_adapter.py). Use --motion_file and "
                     f"--reward_scale instead.")

    # --cpu is a silent no-op: --device already defaults to cpu, so a caller
    # that still passes web_train.py's --cpu means exactly what we do anyway.
    if cli.gpu:
        parser.error("--gpu is not supported by mjlab_train.py; pass --device cuda:0")


def main():
    parser = build_parser()
    cli = parser.parse_args()
    validate_cli(parser, cli)

    env_cfg = registry.load_env_cfg(cli.task)
    if cli.stage is not None:
        if cli.task != "Rugiar-G1Edu-Antagonist":
            parser.error("--stage only applies to Rugiar-G1Edu-Antagonist")
        from mjlab_tasks.antagonist import rugiar_g1_edu_antagonist_env_cfg
        env_cfg = rugiar_g1_edu_antagonist_env_cfg(stage=cli.stage)
    if cli.point_z_min is not None and cli.point_z_max is None:
        parser.error("--point_z_min needs --point_z_max")
    if cli.point_z_max is not None:
        if cli.stage != "point_volume":
            parser.error("--point_z_max only applies to --stage point_volume")
        cmd = next(iter(env_cfg.commands.values()))
        z_min = float(cli.point_z_min or 0.0)
        if not 0.0 <= z_min < float(cli.point_z_max):
            parser.error("--point_z_min must be in [0, --point_z_max)")
        cmd.walk_z = (z_min, float(cli.point_z_max))
        if z_min > 0.0:
            cmd.rel_low_z = 0.0  # no floor share
            print(f"[point_volume] no floor: points from {z_min} m up, no low_z share")
        if cli.point_z_new is not None:
            cmd.rel_new_z, cmd.new_z = 0.4, (max(float(cli.point_z_new), z_min), float(cli.point_z_max))
            print(f"[point_volume] 40 % of them between {cmd.new_z[0]} and {cli.point_z_max} m")
        print(f"[point_volume] points from {z_min} up to {cli.point_z_max} m")
    if cli.point_mix is not None:
        if cli.stage != "point_volume":
            parser.error("--point_mix only applies to --stage point_volume")
        if sum(cli.point_mix) > 1.0 or min(cli.point_mix) < 0.0:
            parser.error("--point_mix shares must be >= 0 and add up to at most 1")
        cmd = next(iter(env_cfg.commands.values()))
        cmd.rel_stand, cmd.rel_near, cmd.rel_approach = (float(x) for x in cli.point_mix)
        print(f"[point_volume] orders: {cmd.rel_stand:.0%} none, {cmd.rel_near:.0%} in reach, "
              f"{cmd.rel_approach:.0%} walk up to a fixed point, the rest far points held")
    if cli.order_fit is not None or cli.rel_order_fit is not None:
        cmd = next(iter(env_cfg.commands.values()))
        if not getattr(cmd, "walk_point", False):
            parser.error("--order_fit/--rel_order_fit only apply to stages walk_point and point_volume")
        if cli.order_fit is not None:
            cmd.order_fit = tuple(cli.order_fit)
        if cli.rel_order_fit is not None:
            cmd.rel_order_fit = float(cli.rel_order_fit)
        print(f"[order_fit] {cmd.rel_order_fit:.0%} of the orders last {cmd.order_fit} = a + b x d0 + hold s")
    if cli.brake_decel is not None:
        cmd = next(iter(env_cfg.commands.values()))
        cmd.brake_decel = float(cli.brake_decel)
        print(f"[brake] far orders slow down at {cmd.brake_decel} m/s^2 to stop where the walk ends")
    if cli.hand_near is not None:
        cmd = next(iter(env_cfg.commands.values()))
        if not getattr(cmd, "walk_point", False):
            parser.error("--hand_near only applies to stages walk_point and point_volume")
        cmd.rel_hand_near = float(cli.hand_near)
        if cli.hand_near_s is not None:
            cmd.hand_near_s = float(cli.hand_near_s)
        if cli.hand_near_up is not None:
            cmd.hand_near_up = float(cli.hand_near_up)
        if cli.hand_near_dist is not None:
            cmd.hand_near_dist = tuple(cli.hand_near_dist)
        print(f"[hand_near] {cmd.rel_hand_near:.0%} of the orders: points {cmd.hand_near_dist} m from the hands, "
              f"{cmd.hand_near_up:.0%} above, {cmd.hand_near_s} s each")
    agent_cfg = registry.load_rl_cfg(cli.task)
    runner_cls = registry.load_runner_cls(cli.task) or MjlabOnPolicyRunner

    env_cfg.scene.num_envs = cli.num_envs

    # A tracking task's registered motion_file is "" — mjlab raises at env
    # construction without one, so this is required rather than defaulted.
    motion_path = None
    if "motion" in env_cfg.commands:
        if not cli.motion_file:
            parser.error(f"--motion_file is required for tracking task '{cli.task}' "
                         f"(its command term has no default clip)")
        motion_path = cli.motion_file
        if not os.path.isabs(motion_path):
            motion_path = os.path.join(REPO_ROOT, motion_path)
        motion_path = os.path.abspath(motion_path)
        if not os.path.isfile(motion_path):
            parser.error(f"--motion_file not found: {motion_path}")
        env_cfg.commands["motion"].motion_file = motion_path

    # mjlab's rewards are a plain dict of name -> RewardTermCfg(weight=...),
    # NOT Genesis's env_cfg.rewards.scales class attributes. Applied before
    # ManagerBasedRlEnv(), since RewardManager reads weights at construction.
    # Choreographies (mjlab_tasks/velocity/choreography.py): share of episodes
    # that play scripted train cases, and per-tag weights for which cases.
    if cli.choreo is not None or cli.choreo_weights or cli.choreo_dur_scale:
        twist = env_cfg.commands.get("twist")
        if twist is None or not hasattr(twist, "rel_choreo_envs"):
            parser.error(f"task '{cli.task}' has no choreography command")
        if cli.choreo is not None:
            twist.rel_choreo_envs = cli.choreo
        if cli.choreo_dur_scale:
            lo, hi = (float(x) for x in cli.choreo_dur_scale.split(","))
            twist.choreo_dur_scale = (lo, hi)
        for item in (cli.choreo_weights or "").split(","):
            if item.strip():
                tag, w = item.split("=")
                twist.choreo_tag_weights[tag.strip()] = float(w)
        print(f"[mjlab_train] choreo share={twist.rel_choreo_envs} tag weights={twist.choreo_tag_weights} "
              f"step duration x{twist.choreo_dur_scale}")

    for name, value in (cli.reward_scale or []):
        if name not in env_cfg.rewards:
            parser.error(f"unknown reward term '{name}' for mjlab task '{cli.task}' — "
                         f"valid terms: {', '.join(sorted(env_cfg.rewards))}")
        env_cfg.rewards[name].weight = float(value)

    # Multi-GPU (José, 2026-12-04: one training line, both Kaggle T4s on it).
    # Launched as `torchrun --nproc_per_node=N mjlab_train.py ...`: each rank
    # simulates its own num_envs on cuda:LOCAL_RANK and rsl-rl all-reduces
    # the gradients (it reads WORLD_SIZE/RANK itself and inits NCCL). Only
    # rank 0 logs, saves, exports and writes progress/result files.
    # Local chain (legged_gym/scripts/local_blocks.py): a Kaggle kernel embeds
    # its base checkpoint when it is pushed, but clones the branch when it
    # starts -- hours later, after the Mac may have trained several blocks.
    # kaggle/chain_base.txt names the chain head; on Kaggle, a hands
    # fine-tune starts from it instead of the kernel's stale default.
    # Same for the antagonist family's stages (kaggle/<stage>_chain_base.txt).
    chain_txt = os.path.join(REPO_ROOT, "kaggle",
                             "chain_base.txt" if cli.task == "Rugiar-G1Edu-Hands"
                             else f"{cli.stage}_chain_base.txt" if cli.stage else "-")
    if (os.environ.get("KAGGLE_KERNEL_RUN_TYPE") and cli.from_checkpoint
            and os.path.isfile(chain_txt)):
        head = os.path.join(REPO_ROOT, open(chain_txt).read().strip())
        if os.path.isfile(head):
            print(f"[chain] starting from the local chain head {head} "
                  f"instead of {cli.from_checkpoint}")
            cli.from_checkpoint = head
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world > 1:
        cli.device = f"cuda:{int(os.environ.get('LOCAL_RANK', '0'))}"
        os.environ["MUJOCO_EGL_DEVICE_ID"] = os.environ.get("LOCAL_RANK", "0")
    seed = cli.seed if cli.seed is not None else agent_cfg.seed
    seed += rank  # different rollouts per rank
    agent_cfg.seed = seed
    env_cfg.seed = seed
    # The registered default is "wandb", which would require a login on a
    # machine that has none. Forced to tensorboard — and this matters beyond
    # cosmetics: rsl-rl gates BOTH per-iteration printing and checkpoint
    # saving on `logger.writer is not None`.
    agent_cfg.logger = "tensorboard"
    agent_cfg.upload_model = False  # MjlabOnPolicyRunner.save() would call logger.save_model()
    agent_cfg.run_name = cli.name
    if cli.entropy_coef is not None:
        agent_cfg.algorithm.entropy_coef = cli.entropy_coef
    if cli.max_iterations is not None:
        # Cosmetic only (rsl-rl's own ETA line) — the real budget is the loop below.
        agent_cfg.max_iterations = cli.max_iterations

    log_dir = os.path.join(
        REPO_ROOT, "logs", "rsl_rl", agent_cfg.experiment_name,
        datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + f"_{cli.name}")
    if rank != 0:  # rsl-rl disables its logger on these ranks; keep them out of rank 0's dir
        log_dir = os.path.join(REPO_ROOT, "logs", "rsl_rl", "_rank_scratch", f"{cli.name}_rank{rank}")
    os.makedirs(log_dir, exist_ok=True)

    print(f"[mjlab_train] task={cli.task!r} num_envs={cli.num_envs} device={cli.device} "
          f"motion={motion_path} log_dir={log_dir}")

    configure_torch_backends()
    env = ManagerBasedRlEnv(cfg=env_cfg, device=cli.device)
    if cli.native_physics:
        from mjlab_tasks.native_physics import enable_native_physics
        nat = enable_native_physics(env, cli.native_threads)
        print(f"[mjlab_train] native MuJoCo physics on {len(nat.chunks)} threads")
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    # 2026-12-04: hands_v5_guard2 died at iteration 5 with "Mean value loss:
    # inf" -> NaN action std, hands_v5 survived a 1e27 value loss at
    # iteration 3, and hands_v6 died at iteration 18 after 4e6: one env's
    # step reward blows up (a physics spike) right after a fine-tune starts.
    # mjlab scales rewards by dt, so a healthy step total is ~0.1 in size:
    # zero non-finite values and clamp to +-1 (10x anything legitimate).
    import torch as _torch
    REWARD_CLAMP = 1.0
    _clamped = {"n": 0}
    _orig_step = env.step

    # Observations get the same guard (2026-12-05, v7 round): a blown-up env
    # can hand non-finite values to the obs normalizer, and one NaN there
    # turns every weight into NaN at the next update ("normal expects all
    # elements of std >= 0.0" -- rsl-rl already clamps std, so that error
    # means NaN). Normal obs stay far below OBS_CLAMP; only blow-ups touch it.
    OBS_CLAMP = 1e3
    _clamped["obs"] = 0
    _choreo_term = None
    try:
        _choreo_term = env.unwrapped.command_manager.get_term("twist")
        if not hasattr(_choreo_term, "in_choreo"):
            _choreo_term = None
    except Exception:
        pass
    _clamped["in_choreo"] = 0

    def _sanitize(t):
        bad = ~_torch.isfinite(t) | (t.abs() > OBS_CLAMP)
        _clamped["obs"] += bad.sum()
        return _torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0).clamp(-OBS_CLAMP, OBS_CLAMP)

    _pull = {"ids": None}

    def _apply_hand_pull():
        """--hand_pull: F = min(N, N x d / 0.15) towards the point, minus damping, per palm."""
        n0, span = cli.hand_pull
        try:  # `state` is only bound after the critic warm-up starts logging
            it = state.get("iteration", 0) or 0
        except NameError:
            it = 0
        strength = n0 * max(0.0, 1.0 - it / max(span, 1.0))
        u = env.unwrapped
        robot = u.scene["robot"]
        if _pull["ids"] is None:
            from mjlab_tasks.antagonist import mdp as _amdp
            from mjlab_tasks.antagonist.target_command import PALM_BODIES
            _pull["ids"], _ = robot.find_bodies(PALM_BODIES, preserve_order=True)
            _pull["cmd"] = u.command_manager.get_term(_amdp.COMMAND)
        ids, cmd = _pull["ids"], _pull["cmd"]
        f = _torch.zeros(u.num_envs, len(ids), 3, device=u.device)
        if strength > 0.0:
            to = cmd.aim_w() - cmd.reach_pos_w()                      # [N, 2, 3]
            d = to.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            share = cmd.hand_share().unsqueeze(-1)                     # 0 far (the legs' business) .. 1 near
            vel = robot.data.body_link_lin_vel_w[:, ids]
            f = share * (strength * (d / 0.15).clamp(max=1.0) * to / d - 0.1 * strength * vel)
        robot.write_external_wrench_to_sim(f, _torch.zeros_like(f), body_ids=ids)
        try:
            state["hand_pull_n"] = strength
        except NameError:
            pass

    def _safe_step(actions):
        if cli.hand_pull is not None:
            _apply_hand_pull()
        obs, rew, dones, extras = _orig_step(actions)
        rew = _torch.nan_to_num(rew, nan=0.0, posinf=0.0, neginf=0.0)
        hit = rew.abs() > REWARD_CLAMP
        _clamped["n"] += hit.sum()  # tensor: no GPU sync per step
        if _choreo_term is not None:  # where do the blow-ups come from?
            _clamped["in_choreo"] += (hit & _choreo_term.in_choreo).sum()
        _clamped["max"] = _torch.maximum(_clamped["max"], rew.abs().max()) if "max" in _clamped else rew.abs().max()
        obs = obs.apply(_sanitize) if hasattr(obs, "apply") else _sanitize(obs)
        return obs, rew.clamp(-REWARD_CLAMP, REWARD_CLAMP), dones, extras

    env.step = _safe_step
    # registry_name deliberately not passed — MotionTrackingOnPolicyRunner
    # defaults it to None, which is what we want (no wandb registry).
    # rsl-rl moves obs/rewards to its own device and actions back to the
    # env's, so the policy can live on the Apple GPU while the env is on cpu.
    policy_device = cli.policy_device or cli.device
    runner = runner_cls(env, asdict(agent_cfg), log_dir, policy_device)

    if cli.from_checkpoint:
        # 2026-12-05: fine-tunes used to restart Adam at the config's 1e-3,
        # while v6 had converged to 5e-5 (the adaptive KL schedule). 20x the
        # step size on fresh moments wrecked v6 in 3 iterations (it fell in
        # every validation choreography, warp or native physics alike) and a
        # long run had to spend its first stretch recovering. Resuming the
        # checkpoint's optimizer (moments + learning rate) keeps the policy
        # intact: 0 falls after the same 3 iterations.
        import torch as _t
        has_opt = "optimizer_state_dict" in _t.load(
            cli.from_checkpoint, map_location="cpu", weights_only=False)
        resume_opt = has_opt and not cli.fresh_optimizer
        print(f"Fine-tuning from: {cli.from_checkpoint} (optimizer state "
              f"{'resumed' if resume_opt else 'NOT carried over'})")
        runner.load(cli.from_checkpoint, load_cfg={
            "actor": True, "critic": True, "optimizer": resume_opt,
            "iteration": False, "rnd": True}, map_location=policy_device)
        if resume_opt:
            print(f"  learning rate resumed at {runner.alg.learning_rate:.2e}")

    def set_lr(lr):
        runner.alg.learning_rate = lr
        for g in runner.alg.optimizer.param_groups:
            g["lr"] = lr

    if cli.noise_std is not None:
        import torch as _t
        _dist = runner.alg.actor.distribution
        _p = getattr(_dist, "std_param", None)
        if _p is None:
            _p = getattr(_dist, "log_std_param")
            with _t.no_grad():
                _p.clamp_(min=float(_t.log(_t.tensor(cli.noise_std))))
            _now = _p.detach().exp()
        else:
            with _t.no_grad():
                _p.clamp_(min=cli.noise_std)
            _now = _p.detach()
        print(f"  [noise_std] exploration std raised to >= {cli.noise_std} "
              f"(now mean {_now.mean():.3f}, min {_now.min():.3f})")
    if cli.learning_rate is not None:
        set_lr(cli.learning_rate)
        print(f"  learning rate set to {cli.learning_rate:.2e}")
    if cli.critic_warmup > 0:
        # Frozen actor: no gradient, so Adam leaves it (and its std) as is.
        # The adaptive schedule sees KL = 0 and keeps raising the rate, so it
        # is put back afterwards.
        lr0 = runner.alg.learning_rate
        actor_params = list(runner.alg.actor.parameters())
        for prm in actor_params:
            prm.requires_grad_(False)
        print(f"[critic_warmup] {cli.critic_warmup} iterations, actor frozen")
        runner.learn(num_learning_iterations=cli.critic_warmup, init_at_random_ep_len=True)
        if world > 1:  # the warm-up was the first learn(): same reason as in the main loop below
            runner.alg.broadcast_parameters = lambda: None
        for prm in actor_params:
            prm.requires_grad_(True)
        set_lr(lr0)

    if cli.anchor_coef > 0 and cli.from_checkpoint:
        # rsl-rl has no such loss: its gradient is added right before every Adam
        # step, on a random slice of the same rollout (still in the storage).
        import copy
        import torch as _t
        alg, ref = runner.alg, copy.deepcopy(runner.alg.actor).eval()
        for prm in ref.parameters():
            prm.requires_grad_(False)
        mlp_params = list(alg.actor.mlp.parameters())

        def _anchor(opt, args, kwargs):
            if not mlp_params[0].requires_grad or mlp_params[0].grad is None:
                return
            o = alg.storage.observations.flatten(0, 1)
            o = o[_t.randint(0, o.batch_size[0], (4096,), device=alg.device)]
            with _t.enable_grad():
                std = alg.actor.distribution.std_param.detach().clamp(min=0.02)
                d = (alg.actor(o) - ref(o)) / std
                loss = cli.anchor_coef * 0.5 * d.square().sum(-1).mean()
                grads = _t.autograd.grad(loss, mlp_params)
            for prm, g in zip(mlp_params, grads):
                if world > 1:
                    _t.distributed.all_reduce(g)
                    g = g / world
                prm.grad.add_(g)
            state["anchor_kl"] = loss.detach() / cli.anchor_coef

        alg.optimizer.register_step_pre_hook(_anchor)
        print(f"[anchor] KL to the starting actor, weight {cli.anchor_coef}")

    start_time = time.time()
    deadline = start_time + cli.max_minutes * 60 if cli.max_minutes is not None else None
    # Our OWN counter, never a current_learning_iteration delta — rsl-rl 5.x
    # sets that attribute to the LAST iteration index it ran (not last+1), so
    # it advances by chunk-1 on every resumed chunk. See the module docstring.
    state = {"iterations_done": 0}
    stopped_reason = "max_iterations" if cli.max_minutes is None else "max_minutes"

    def write_progress():
        if not cli.progress_path or rank != 0:
            return
        # Best-effort — a failed write must not kill a training run that's
        # otherwise fine; the parent just misses this update and reads the
        # next one. Same spirit as web_train.py's write_progress().
        payload = {
            "iterations_done": state["iterations_done"],
            "elapsed_s": round(time.time() - start_time, 1),
            "updated_at": time.time(),
            "backend": "mjlab",
        }
        for key in ("iteration", "reward", "episode_length", "noise_std", "reward_terms"):
            if key in state:
                payload[key] = state[key]
        try:
            with open(cli.progress_path, 'w') as f:
                json.dump(payload, f)
        except OSError:
            pass

    # rsl-rl clears logger.ep_extras at the END of every log() call, so the
    # per-term episode rewards simply don't exist between learn() chunks —
    # they have to be snapshotted from inside the call. Wrapping log() also
    # gets us one progress write per ITERATION instead of per chunk, with
    # values that match the printed block exactly (both read the same window).
    _orig_log = runner.logger.log

    def _log_and_report(**kwargs):
        import statistics
        terms = {}
        for entry in runner.logger.ep_extras:  # snapshot BEFORE log() clears it
            for key, value in entry.items():
                if key.startswith("Episode_Reward/"):
                    terms.setdefault(key[len("Episode_Reward/"):], []).append(float(value.mean()))
        _orig_log(**kwargs)  # prints + tensorboard + clears ep_extras
        state["iteration"] = kwargs["it"]
        n, n_obs = int(_clamped["n"]), int(_clamped["obs"])
        if n or n_obs:
            src = f", {int(_clamped['in_choreo'])} in choreography envs" if _choreo_term is not None else ""
            print(f"[mjlab_train] it {kwargs['it']}: {n} step rewards clamped to +-{REWARD_CLAMP} "
                  f"(largest {float(_clamped.get('max', 0)):.3g}{src}); "
                  f"{n_obs} obs values sanitized", flush=True)
        _clamped["n"] = 0
        _clamped["obs"] = 0
        _clamped["in_choreo"] = 0
        _clamped.pop("max", None)
        state["noise_std"] = float(kwargs["action_std"].mean().item())
        state["reward_terms"] = {k: sum(v) / len(v) for k, v in terms.items()}
        if runner.logger.rewbuffer:
            state["reward"] = statistics.mean(runner.logger.rewbuffer)
        if runner.logger.lenbuffer:
            state["episode_length"] = statistics.mean(runner.logger.lenbuffer)
        write_progress()

    runner.logger.log = _log_and_report

    def past_deadline():
        late = deadline is not None and time.time() >= deadline
        if world > 1:  # every rank must stop on the same chunk, or the all-reduce hangs
            import torch
            flag = torch.tensor([1.0 if late else 0.0], device=policy_device)
            torch.distributed.broadcast(flag, src=0)
            late = bool(flag.item())
        return late

    while True:
        if past_deadline():
            stopped_reason = "max_minutes"
            break
        if cli.max_iterations is not None and state["iterations_done"] >= cli.max_iterations:
            stopped_reason = "max_iterations"
            break
        chunk = TIME_BUDGET_CHUNK_ITERS
        if cli.max_iterations is not None:
            chunk = min(chunk, cli.max_iterations - state["iterations_done"])
        # init_at_random_ep_len only on the FIRST chunk — re-randomizing
        # episode lengths mid-run would corrupt the tracking phase of
        # in-flight episodes. (The Genesis path passes True every chunk;
        # deliberately not copied.)
        runner.learn(num_learning_iterations=chunk,
                     init_at_random_ep_len=(state["iterations_done"] == 0))
        if world > 1 and state["iterations_done"] == 0:
            # learn() re-broadcasts rank 0's weights on every call; from the
            # second chunk on that load_state_dict hits the obs normalizer's
            # inference-mode tensors and raises (hands_v6, Kaggle). The ranks
            # stay in sync anyway: same start, all-reduced gradients.
            runner.alg.broadcast_parameters = lambda: None
        state["iterations_done"] += chunk
        write_progress()

    iterations_done = state["iterations_done"]
    print(f"Stopped after {iterations_done} iterations ({stopped_reason}).")
    if rank != 0:
        return

    # The tracking runner's save() auto-exports a 2-input/7-output ONNX next
    # to the checkpoints; that file is NOT usable as a policy_path (see the
    # module docstring). Calling the PARENT class's exporter explicitly is
    # what bypasses that override and yields the stateless obs->actions graph
    # load_onnx_backend() routes to OnnxStatelessPolicy — the same path
    # Javier's imported checkpoints already use.
    export_dir = os.path.join(log_dir, 'exported')
    MjlabOnPolicyRunner.export_policy_to_onnx(runner, export_dir, "policy.onnx")
    policy_path = os.path.join(export_dir, "policy.onnx")

    # learn() ends every call by saving model_{current_learning_iteration}.pt,
    # so unlike TrainingManager._train_checkpoint_from_export()'s after-the-
    # fact directory walk there's nothing to guess here — we just wrote it.
    train_checkpoint_path = os.path.join(log_dir, f"model_{runner.current_learning_iteration}.pt")
    if not os.path.isfile(train_checkpoint_path):
        train_checkpoint_path = None

    with open(cli.result_path, 'w') as f:
        json.dump({
            "policy_path": policy_path, "task": cli.task, "name": cli.name,
            "iterations_done": iterations_done, "stopped_reason": stopped_reason,
            "train_checkpoint_path": train_checkpoint_path,
            "motion_file": cli.motion_file,
            "simulator": "mjlab",
        }, f)
    print(f"Done. Exported to {policy_path}")


if __name__ == '__main__':
    main()
