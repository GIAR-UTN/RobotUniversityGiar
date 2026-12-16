"""
Third sibling driver: the same policy-switching / pause-restart / E-STOP /
live-telemetry control session as legged_gym/scripts/rugiar_driver.py, but
driving an **mjlab** (MuJoCo Warp) task instead of a Genesis one — phase 5
of docs/mjlab_migration.md.

Everything above the adapter is reused UNCHANGED: ControlService,
ControlServer (the same JSON-over-WebSocket protocol at /ws), the same
web/index.html UI on the same --control_port, PolicySupervisor's cross-fade
switching, SafetyGovernor's fall/NaN trip. The only genuinely new code is:
env construction (mjlab's registry + our own Rugiar-G1-Mimic task from the
repo-root mjlab_tasks/ package), MjlabAdapter
(legged_gym/control/mjlab_adapter.py), and the viewer bridge below.

Two things differ from its Genesis siblings, both structural:

1. **It runs in a different interpreter.** mjlab lives in `.venv-mjlab`
   (incompatible mujoco pin, plus an `rsl_rl` name collision with this
   repo's vendored copy — docs/mjlab_migration.md R1). Hence the sys.path
   reorder at the top of this file, and hence _relaunch_for_family() in
   BOTH directions picking an interpreter, not just a script.

2. **The viewer owns the loop, not us.** mjlab ships its own viser viewer
   (mjlab.viewer.viser.ViserPlayViewer — verified by reading
   .venv-mjlab/.../mjlab/viewer/viser/viewer.py; it takes an optional
   `viser_server`, which is how this file pins it to --viser_port), and
   that viewer's `run()` IS the sim loop: it calls `policy(obs)` and then
   `env.step()` itself, with its own real-time budget accumulator. So
   instead of our own `while True`, the per-tick control work
   (drain_commands -> service.tick -> publish_status) lives in the policy
   callback below — which the viewer calls on its own main thread, so
   ARCHITECTURE.md's hard invariant ("every ControlService call except the
   four cheap flag-setters must go through ControlServer's command queue,
   drained once per sim tick") is satisfied exactly as it is in
   rugiar_driver.py.

Reference-motion ghost overlay: mjlab renders it natively
(MotionCommandCfg.debug_vis + MjlabViserScene's debug visualization, on by
default in ViserPlayViewer.setup()) — nothing is reimplemented here.

NOT covered by tests/test_driver_family_parity.py, on purpose — see that
file's MJLAB_EXEMPT_DRIVER note: this driver shares no framework with its
Genesis siblings, so a text-identical-bodies check would be meaningless.

Usage:
    SIMULATOR=mjlab CUDA_VISIBLE_DEVICES="" .venv-mjlab/bin/python \
        legged_gym/scripts/rugiar_driver_mjlab.py --control_port 9017
"""
import os
import sys
from pathlib import Path

REPO_ROOT = str(Path(__file__).resolve().parents[2])

# R1 (docs/mjlab_migration.md): the repo root has to be ON sys.path (that's
# the only place `mjlab_tasks` and `legged_gym` live) but LAST, so PyPI
# rsl-rl-lib in .venv-mjlab/site-packages wins over this repo's vendored
# top-level rsl_rl/ package. Same reorder tests/conftest.py applies for the
# test session. Must run before any mjlab/rsl_rl/legged_gym import.
sys.path = [p for p in sys.path if p not in ("", ".", REPO_ROOT)] + [REPO_ROOT]

# legged_gym/__init__.py refuses to import without this, and 'mjlab' is the
# value that makes it skip the Genesis/Isaac import entirely (there is no
# Genesis in this venv, by design). setdefault, not assignment, so an
# explicitly-set value still surfaces as the error it should be.
os.environ.setdefault("SIMULATOR", "mjlab")

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from typing import Optional  # noqa: E402

import torch  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

import mjlab_tasks  # noqa: F401,E402 - import side effect: registers Rugiar-G1-Mimic
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks import registry  # noqa: E402

from legged_gym.control import (  # noqa: E402
    PolicySupervisor, SafetyGovernor, ControlService,
    load_policy, damping_policy, TrainingManager,
)
from legged_gym.control.mjlab_adapter import MjlabAdapter, MjlabVelocityAdapter, adapter_for_env  # noqa: E402
from legged_gym.control.transport import ControlServer  # noqa: E402
from legged_gym.control.cuda_utils import cuda_is_usable  # noqa: E402
from legged_gym.control.mjlab_scenarios import (  # noqa: E402
    apply_scenario_to_mjlab_cfg,
    default_scenario_for_task,
    load_scenarios,
)

DEFAULT_TASK = "Rugiar-G1-Mimic"
DEFAULT_MOTION = "resources/reference_motion/unitree_g1/mjlab_run/dance1_subject2.npz"


def parse_policy_args(policy_args):
    """--policy name:/path/to/checkpoint.onnx, repeatable. Same spec format
    as rugiar_driver.py's (kept identical so the two drivers' command lines
    read the same), but deliberately not shared code — see this module's
    docstring on the parity exemption."""
    policies = {}
    for spec in policy_args:
        name, path = spec.split(":", 1)
        policies[name] = path
    return policies


def _sibling_meta_field(checkpoint_path: str, field: str) -> Optional[str]:
    """A single string field from the policies/<name>/meta.json sitting
    next to `checkpoint_path`, or None if there's no readable one. Shared
    by _sibling_meta_task() and _motion_file_for_active_policy()."""
    if checkpoint_path is None:
        return None
    meta_path = os.path.join(os.path.dirname(checkpoint_path), "meta.json")
    try:
        with open(meta_path) as f:
            return json.load(f).get(field)
    except (OSError, ValueError):
        return None


def _sibling_meta_task(checkpoint_path: str) -> Optional[str]:
    """The `task` field of the policies/<name>/meta.json sitting next to
    `checkpoint_path`, or None if there's no readable one. Same guard
    rugiar_driver.py applies to an explicit --policy: a checkpoint trained
    for a different task must not be silently loaded here just because its
    obs/action sizes happen to line up."""
    return _sibling_meta_field(checkpoint_path, "task")


def _motion_file_for_active_policy(cli, policy_paths: dict,
                                   discovered: dict) -> Optional[str]:
    """The reference-motion clip the ACTIVE policy was trained against, if
    its meta.json records one (`discover_local_policies()` surfaces it as
    'motion_file'; an explicit `--policy` spec's sibling meta.json is read
    via _sibling_meta_field()). Returns None when there's no active policy
    or it doesn't record a clip.

    Only consulted when --motion_file was NOT explicitly given — an
    explicit flag always wins (see main(), where this defaults to None so
    "not given" is distinguishable). A policy only looks right against the
    clip it was trained on — docs/mjlab_migration.md R3: model_7000 tracks
    robot_motion.npz with 0 falls but falls 4-10x against dance1_subject2,
    so auto-picking the active policy's own clip is what makes
    `--policy javier_mjlab_model_7000:...` work out of the box."""
    active = cli.active or next(iter(policy_paths), None)
    if active is None:
        return None
    info = discovered.get(active)
    if info is not None:
        return info.get("motion_file")
    return _sibling_meta_field(policy_paths.get(active), "motion_file")


def _script_for_task(task: str) -> str:
    """Which driver script implements `task`'s family, from THIS process's
    point of view. mjlab tasks come from mjlab's own registry; anything
    else is a Genesis/Isaac task belonging to one of the two legged_gym
    drivers. This process cannot tell g1 from g1_target (that needs
    legged_gym's task_registry, which needs Genesis, which is not installed
    in .venv-mjlab), so it hands every non-mjlab task to rugiar_driver.py —
    whose OWN _script_for_task() then re-dispatches to
    rugiar_driver_target.py if the task turns out to be target-aware. One
    extra ~15s relaunch in that one case, versus importing Genesis here,
    which simply isn't possible."""
    if task in registry.list_tasks():
        return "rugiar_driver_mjlab.py"
    return "rugiar_driver.py"


def _base_relaunch_argv(cli: argparse.Namespace, script: str, interpreter: str, new_task: str) -> list:
    """The argv/flags every self-relaunch (family switch OR motion switch)
    shares: interpreter + script + the port/ramp/token wiring that lets the
    new process rebind the same --control_port/--viser_port so the
    browser's WS client just reconnects on its own — see
    _relaunch_for_family()'s and _relaunch_for_motion()'s docstrings for
    what each adds on top of this."""
    argv = [interpreter, script, "--task", new_task,
            "--viser_port", str(cli.viser_port), "--ramp_ticks", str(cli.ramp_ticks)]
    if cli.control_port is not None:
        argv += ["--control_port", str(cli.control_port)]
    if cli.token:
        argv += ["--token", cli.token]
    # Every driver (Genesis and mjlab) takes the same --scenario flags
    # (legged_gym/utils/scenarios.py), so the arena survives any relaunch.
    scenario = getattr(cli, "scenario", None)
    if scenario:
        argv += ["--scenario", scenario]
        for opt in getattr(cli, "scenario_option", None) or []:
            argv += ["--scenario-option", opt]
    return argv


def _argv_for_family_switch(cli: argparse.Namespace, new_task: str) -> Optional[tuple]:
    """Builds (argv, env) for a family-switch relaunch, or None if the
    target venv is missing (see _relaunch_for_family()'s docstring for
    that case). Split out from _relaunch_for_family() itself so the argv
    construction — in particular, that --motion_file gets preserved when
    the new family is still mjlab-hosted — is unit-testable without
    actually exec'ing a subprocess and os._exit()-ing the caller.

    Preserves --motion_file when relaunching BACK INTO an mjlab task: this
    process's cli.motion_file is whatever clip is actually active right
    now (may differ from DEFAULT_MOTION — see switch_motion()/
    _relaunch_for_motion() below) — dropping it here would silently revert
    the session to the default clip on every round-trip through a
    different family, discarding whatever was actually loaded. This was a
    real bug (found and fixed alongside item S1 of
    HANDOFF_mimic_motion_library_ux.md): the old argv rebuild never
    included --motion_file at all."""
    script_name = _script_for_task(new_task)
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), script_name)
    env = os.environ.copy()
    if script_name == "rugiar_driver_mjlab.py":
        interpreter = sys.executable
    else:
        interpreter = os.path.join(REPO_ROOT, ".venv", "bin", "python")
        if not os.path.exists(interpreter):
            print(f"[family switch] cannot switch to {new_task!r}: no Genesis venv at {interpreter} "
                  f"-- staying on the current family.")
            return None
        env["SIMULATOR"] = "genesis"
    argv = _base_relaunch_argv(cli, script, interpreter, new_task)
    if script_name == "rugiar_driver_mjlab.py" and cli.motion_file:
        # rugiar_driver.py (the Genesis sibling) has no --motion_file flag
        # at all -- only relevant when the NEW task is itself mjlab-hosted.
        argv += ["--motion_file", cli.motion_file]
    if new_task == "g1" and script_name != "rugiar_driver_mjlab.py":
        # g1's own default: forced --camera (same default rugiar_driver.py's own
        # _relaunch_for_family() applies for g1 -- see there). --scenario is already
        # forwarded by _base_relaunch_argv().
        argv += ["--camera"]
    return argv, env


def _stopped_env(env: dict, stopped: bool, argv: list) -> dict:
    """A relaunch of a stopped robot starts stopped. Only for this driver: the Genesis one does not
    read it and would hand it on."""
    env.pop("RUGIAR_STOPPED", None)
    if stopped and any(str(a).endswith("rugiar_driver_mjlab.py") for a in argv):
        env["RUGIAR_STOPPED"] = "1"
    return env


def _spawn_or_exec(argv: list, env: dict) -> None:
    """Dispatch a self-relaunch by replacing THIS process IN PLACE with
    os.execve() -- same PID, same session, same process group, so the new
    driver stays a foreground terminal job and Ctrl+C keeps working. (That
    is the bug this replaced: the old "spawn a detached child
    (start_new_session=True) + os._exit()" path put the new driver in its
    OWN new session, which the terminal's SIGINT-to-foreground-group never
    reaches -- so after a family/motion switch the process survived Ctrl+C
    and kept running, holding --control_port/--viser_port, and the next
    launch failed with "ControlServer failed to bind ... port likely
    already in use".) All listening sockets are non-inheritable (PEP 446:
    socket.socket() defaults to non-inheritable), so execve closes them and
    the new driver rebinds the same ports without EADDRINUSE. When this
    process is PID 1 (Docker init -- docker-entrypoint exec's the driver),
    execve'ing IN PLACE is doubly required: PID 1 never exits and the
    container survives the family/motion switch. On execve failure (missing
    interpreter, etc.) fall back to the old spawn-detached + os._exit() so
    a broken relaunch target can't wedge the current session. All exit
    paths skip interpreter cleanup, so callers must flush stdout/stderr
    first (see _relaunch_for_family())."""
    try:
        os.execve(argv[0], argv, env)  # replaces this process -- never returns on success
    except OSError:
        print("[relaunch] execve failed -- falling back to spawn+exit")
        sys.stdout.flush()
        sys.stderr.flush()
        subprocess.Popen(argv, start_new_session=True, env=env)
        os._exit(0)  # immediate -- release the port now, no cleanup needed


def _relaunch_for_family(cli: argparse.Namespace, new_task: str, stopped: bool = False) -> None:
    """Self-relaunch for a different family, mirroring rugiar_driver.py's
    function of the same name (see its docstring for the full why: the new
    process rebinds the same --control_port/--viser_port, and the browser's
    WS client reconnects on its own). Picks the INTERPRETER as well as the
    script: leaving mjlab means switching back to the main `.venv` (with
    SIMULATOR=genesis), since neither venv can import the other's
    simulator. Returns without exiting if that venv is missing, leaving
    this session alive rather than killing it for a switch that can't
    work. See _argv_for_family_switch() for the actual argv/env
    construction (including the --motion_file preservation)."""
    built = _argv_for_family_switch(cli, new_task)
    if built is None:
        return
    argv, env = built
    print(f"[family switch] relaunching for task {new_task!r}: {' '.join(argv)}")
    sys.stdout.flush()  # the exit paths below skip normal interpreter cleanup, which would
    sys.stderr.flush()  # otherwise silently drop this line when stdout is a redirected file
    _spawn_or_exec(argv, _stopped_env(env, stopped, argv))


def _argv_for_motion_switch(cli: argparse.Namespace, new_motion_file: str) -> list:
    """Builds argv for a motion-switch relaunch — split out from
    _relaunch_for_motion() for the same unit-testability reason as
    _argv_for_family_switch() above. Unlike a family switch, this never
    changes task or interpreter: mjlab can't rebuild its motion command
    term without a fresh env (see build_env()'s docstring), but the fresh
    env is still for THIS SAME task, so this always stays on the current
    interpreter/script — only --motion_file changes."""
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rugiar_driver_mjlab.py")
    argv = _base_relaunch_argv(cli, script, sys.executable, cli.task)
    argv += ["--motion_file", new_motion_file]
    return argv


def _argv_for_stage_switch(cli: argparse.Namespace, stage: str, active: str) -> list:
    """Same task, same clip, another training stage: the env is rebuilt for `stage` and `active`
    (a policy of that stage) starts driving."""
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rugiar_driver_mjlab.py")
    argv = _base_relaunch_argv(cli, script, sys.executable, cli.task)
    if cli.motion_file:
        argv += ["--motion_file", cli.motion_file]
    for spec in getattr(cli, "policy_specs", None) or []:
        argv += ["--policy", spec]  # `active` may be one of them
    return argv + ["--stage", stage, "--active", active]


def _relaunch_for_stage(cli: argparse.Namespace, stage: str, active: str, stopped: bool = False) -> None:
    argv = _argv_for_stage_switch(cli, stage, active)
    print(f"[stage switch] relaunching for stage {stage!r} with {active!r}: {' '.join(argv)}")
    sys.stdout.flush()
    sys.stderr.flush()
    _spawn_or_exec(argv, _stopped_env(os.environ.copy(), stopped, argv))


def _relaunch_for_motion(cli: argparse.Namespace, new_motion_file: str, stopped: bool = False) -> None:
    """Self-relaunch against a different reference-motion clip — the
    motion-switch counterpart to _relaunch_for_family() above, requested by
    ControlService.switch_motion() and drained by control_tick() below the
    same way family_switch_requested is."""
    argv = _argv_for_motion_switch(cli, new_motion_file)
    print(f"[motion switch] relaunching for motion {new_motion_file!r}: {' '.join(argv)}")
    sys.stdout.flush()  # see _relaunch_for_family()'s identical flush comment above
    sys.stderr.flush()
    _spawn_or_exec(argv, _stopped_env(os.environ.copy(), stopped, argv))


def _load_policies(cli: argparse.Namespace, adapter, num_obs: int, num_actions: int,
                    policy_paths: dict, device: str = "cpu") -> tuple:
    """Loads every --policy spec / auto-discovered local policy (each
    pinned by name -> checkpoint path) plus, always, the damping fallback
    -- and picks the starting active policy. Zero policies for cli.task is
    NOT fatal (S2, HANDOFF_mimic_motion_library_ux.md item 2): this session
    starts damping-only instead of raising, so a reference-motion clip's
    ghost overlay can still be previewed (robot holding a neutral pose)
    before anything is ever trained against it. Returns (policies,
    active_name)."""
    active_name = cli.active or next(iter(policy_paths), "damping")

    print("Loading policies:")
    policies = {}
    for name, path in policy_paths.items():
        checkpoint_task = _sibling_meta_task(path)
        if checkpoint_task is not None and checkpoint_task != cli.task:
            raise ValueError(
                f"--policy '{name}' ({path}) was trained for task '{checkpoint_task}', but this "
                f"server is running --task {cli.task!r}.")
        # hidden_size is irrelevant for these (Javier's are single-input
        # stateless ONNX — see policy.py's OnnxStatelessPolicy) but the
        # signature wants one; 0 keeps it honest rather than pretending
        # there's an LSTM here.
        policies[name] = load_policy(name, path, num_obs=num_obs, hidden_size=0,
                                     num_envs=adapter.num_envs, device=device,
                                     num_actions=num_actions)
        print(f"  '{name}' <- {path}")
    policies["damping"] = damping_policy(adapter.num_envs, num_actions, device=device)
    if not policy_paths:
        print(f"  no local policies for task {cli.task!r} yet -- starting damping-only "
              f"(neutral pose hold; preview the reference-motion ghost, train a policy "
              f"against this clip, then switch to it).")
    return policies, active_name


def drain_finished_training(training, supervisor, load_new_policy):
    """Call once per control tick. Any job TrainingManager reports done gets
    finalized and registered into the RUNNING supervisor right here, so a
    policy trained from this live session becomes selectable without
    restarting the process — the mjlab counterpart of rugiar_driver.py's
    same-named nested helper (which this cannot share: that one is a Genesis
    closure over env_cfg/hidden_size, and this driver's load_policy() call
    has a different shape — stateless ONNX, hidden_size=0).

    Unlike a family or motion switch, this needs NO relaunch: it only
    extends the running process's known-policies set, the same category of
    operation as ControlService.refresh_local_policies() picking up a policy
    dropped into policies/ by hand.

    Module-level (not nested in main()) and given its collaborators as
    arguments specifically so it's unit-testable without building an mjlab
    env or a viewer — the same split _argv_for_motion_switch() already uses
    against its un-testable _relaunch_for_motion() wrapper.

    `load_new_policy(job, checkpoint_path)` returns the loaded Policy for a
    finished job; everything else (finalize, register, report) is here.
    Returns the names actually loaded. A job whose export fails to load is
    marked failed on the job itself rather than raised — a bad export must
    never take down the control loop."""
    loaded = []
    for job in training.poll():
        try:
            # Copies both checkpoints out of the training log_dir into their
            # own policies/<name>/ folder and registers the result as a
            # Clone-from source — see TrainingManager.finalize_policy()'s
            # docstring. Load THAT path, not job.policy_path, so what's
            # running matches what's registered.
            final_checkpoint = training.finalize_policy(
                job.policy_name, task=job.task, checkpoint=job.policy_path,
                train_checkpoint=job.train_checkpoint_path, job=job,
            )
            supervisor.add_policy(load_new_policy(job, final_checkpoint))
            loaded.append(job.policy_name)
            print(f"[training] '{job.policy_name}' finished and is now selectable "
                  f"(job {job.id}, exported to {final_checkpoint})")
        except Exception as e:  # noqa: BLE001 - a bad export must not crash the control loop
            job.status = "failed"
            job.error = f"training finished but the policy failed to load: {e}"
            print(f"[training] job {job.id} ('{job.policy_name}') failed to load: {e}")
    return loaded


def _resolve_device(requested: Optional[str]) -> str:
    """Resolve the torch/mujoco-warp device from the optional --device request.

    Default (no --device): 'cuda:0' when a CUDA context can actually be created
    and used, else 'cpu' -- so an mjlab session uses the GPU whenever the host
    genuinely can (previously it was hard-coded to CPU even on a CUDA host).
    An explicit --device cuda[:N] is honoured only if the probe succeeds; if
    the GPU merely ENUMERATES but context creation fails (torch.cuda
    .is_available() True yet allocations die -- wedged GPU / broken GSP, the
    same trap gs.init(backend=gs.cuda) falls into -- see
    legged_gym/control/cuda_utils.py), we fall back to CPU with an actionable
    message instead of crashing mid-scene-build."""
    if requested is not None and requested != "cpu":
        usable, reason = cuda_is_usable(requested)
        if not usable:
            print(f"[device] requested {requested!r} but CUDA is not usable: {reason} -- using CPU.")
            return "cpu"
        return requested
    if requested is None:
        usable, reason = cuda_is_usable()
        if usable:
            print("[device] CUDA context usable -- running on cuda:0.")
            return "cuda:0"
        print(f"[device] no usable CUDA context ({reason}) -- running on CPU.")
    return "cpu"


def _command_ranges(adapter) -> Optional[dict]:
    """The trained velocity-command envelope for the web panel's sliders,
    plus a height range when the task has one (Rugiar-G1Edu-Velocity-Height),
    or None for a task without a velocity command (tracking)."""
    if hasattr(adapter, "command_ranges"):  # walk-target adapter: stick = cursor
        return adapter.command_ranges()
    if not isinstance(adapter, MjlabVelocityAdapter):
        return None
    term = adapter._term()
    ranges = term.cfg.ranges
    out = {"vx": list(ranges.lin_vel_x), "vy": list(ranges.lin_vel_y), "yaw": list(ranges.ang_vel_z)}
    if hasattr(term, "height_command"):
        out["height"] = list(term.cfg.height_range)
    if hasattr(term, "grip_command"):
        out["grip"] = list(term.cfg.grip_range)
    return out


def _stage_cfg_builder(task: str):
    """The (play, stage) -> env cfg builder of a task trained in stages (the antagonist family),
    or None for a task without stages."""
    try:
        from mjlab_tasks.antagonist import TASK as ANTAGONIST_TASK, rugiar_g1_edu_antagonist_env_cfg
    except ImportError:
        return None
    return rugiar_g1_edu_antagonist_env_cfg if task == ANTAGONIST_TASK else None


def _stage_for_active_policy(cli, policy_paths: dict) -> Optional[str]:
    """--stage when given, else the ACTIVE policy's own training stage (its meta.json), so the
    viewer env is the one that policy was trained in (docs/web_architecture_review.md F1)."""
    if getattr(cli, "stage", None):
        return cli.stage
    if _stage_cfg_builder(cli.task) is None:
        return None
    active = cli.active or next(iter(policy_paths), None)
    return _sibling_meta_field(policy_paths.get(active), "stage") or None


def build_env(task: str, motion_file: Optional[str], device: str, debug_vis: bool,
              scenario: Optional[str] = None, scenario_options: Optional[list] = None,
              stage: Optional[str] = None):
    """One mjlab env, num_envs=1, built from the registered task's PLAY cfg
    (same construction tests/test_javier_checkpoints_track.py validated the
    checkpoints against in phase 4). `debug_vis` is mjlab's own native
    reference-motion ghost overlay — on for a viewer session, off headless
    (nothing to draw into)."""
    staged = _stage_cfg_builder(task) if stage else None
    # A staged task's env is the training stage's own (rewards, episode length, command): the
    # same cfg mjlab_train.py --stage builds, in its play variant.
    cfg = staged(play=True, stage=stage) if staged else registry.load_env_cfg(task, play=True)
    cfg.scene.num_envs = 1
    if "motion" in cfg.commands:
        if motion_file is not None:
            cfg.commands["motion"].motion_file = motion_file
        cfg.commands["motion"].debug_vis = debug_vis
    # Same arenas as the Genesis drivers (legged_gym/utils/scenarios.py),
    # built into the MjSpec — see legged_gym/control/mjlab_scenarios.py.
    apply_scenario_to_mjlab_cfg(cfg, scenario, scenario_options)
    return ManagerBasedRlEnv(cfg=cfg, device=device)


def main():
    parser = argparse.ArgumentParser(
        description="Policy-switching control session on an mjlab task (see legged_gym/control/)")
    parser.add_argument('--policy', action='append', default=[], dest='policy_specs',
                        help="name:/path/to/checkpoint.onnx — repeatable, first one is the default "
                             "active. Optional: every policies/<name>/ folder whose meta.json names "
                             "--task is auto-discovered regardless.")
    parser.add_argument('--task', type=str, default=DEFAULT_TASK,
                        help="registered mjlab task id (see mjlab_tasks/) this session is built for.")
    parser.add_argument('--active', type=str, default=None,
                        help="which --policy name starts active (default: first one given)")
    parser.add_argument('--stage', type=str, default=None,
                        help="training stage the viewer env is built for (tasks trained in stages, "
                             "e.g. Rugiar-G1Edu-Antagonist). Default: the active policy's own stage. "
                             "Switching to a policy of another stage relaunches the server for it.")
    parser.add_argument('--ramp_ticks', type=int, default=15,
                        help="control ticks to cross-fade over on a switch")
    parser.add_argument('--headless', action='store_true', default=False,
                        help="no viewer at all — runs a scripted smoke test (switch once, then exit), "
                             "same shape as rugiar_driver.py's --headless")
    parser.add_argument('--viser_port', type=int, default=9021,
                        help="port for mjlab's own viser viewer (the 3D scene, including its native "
                             "reference-motion ghost overlay). Same flag/default as rugiar_driver.py.")
    parser.add_argument('--control_port', type=int, default=None,
                        help="if set, starts the ControlServer (JSON-over-WebSocket at /ws) on this "
                             "port and, unless --headless, serves the same unified control web "
                             "(web/index.html) at http://localhost:<control_port>/ that the Genesis "
                             "drivers serve.")
    parser.add_argument('--motion_file', type=str, default=None,
                        help="reference motion .npz the tracking task follows (mjlab format — see "
                             "legged_gym/scripts/process_reference_motion_mjlab.py). One clip per "
                             "session: switching dances means switching policies (R8). "
                             "Default: the ACTIVE policy's own meta.json motion_file when it has "
                             "one, else " + DEFAULT_MOTION + ".")
    # --scenario / --scenario-option: the same registry and flags as
    # rugiar_driver.py (legged_gym/utils/scenarios.py).
    load_scenarios().add_scenario_args(parser)
    parser.add_argument('--device', type=str, default=None,
                        help="torch/mujoco-warp device ('cpu', 'cuda:0'). Default: auto-detect "
                             "-- 'cuda:0' when a CUDA context is actually usable, else 'cpu'. "
                             "CPU is forced on macOS (evaluation-only there, R5).")
    parser.add_argument('--token', type=str, default=None,
                        help="shared secret required on every /ws connection (?token=...), same as "
                             "rugiar_driver.py's.")
    cli = parser.parse_args()
    # A task may carry its own default arena (e.g. DWAQ -> obstacle_course)
    # when the operator didn't explicitly choose a non-'default' scenario.
    # Do this before build_env()/the /config route/any relaunch argv.
    cli.scenario = default_scenario_for_task(cli.task, cli.scenario)

    device = _resolve_device(cli.device)

    # Resolve the reference-motion clip BEFORE building the env (the motion
    # file is baked into the env's motion command term at construction).
    # --motion_file explicitly given wins; otherwise prefer the ACTIVE
    # policy's own recorded clip (a policy only looks right against what it
    # was trained on — R3, model_7000 vs dance1_subject2); only then the
    # hardcoded default.
    training = TrainingManager()
    policy_paths = parse_policy_args(cli.policy_specs)
    discovered = training.discover_local_policies(exclude=policy_paths.keys())
    for name, info in discovered.items():
        if info["task"] != cli.task:
            continue  # a different task's obs/action space — see below
        policy_paths[name] = info["checkpoint"]
    if cli.motion_file is None:
        cli.motion_file = _motion_file_for_active_policy(cli, policy_paths, discovered) \
            or DEFAULT_MOTION

    env_stage = _stage_for_active_policy(cli, policy_paths)
    env = build_env(cli.task, cli.motion_file, device, debug_vis=not cli.headless,
                    scenario=cli.scenario, scenario_options=cli.scenario_option, stage=env_stage)
    adapter = adapter_for_env(env)
    num_obs = adapter.get_observations().shape[-1]
    num_actions = env.action_manager.total_action_dim
    print(f"[rugiar_driver_mjlab] task={cli.task!r} obs={num_obs} actions={num_actions} "
          f"motion={cli.motion_file} stage={env_stage}")

    policies, active_name = _load_policies(cli, adapter, num_obs, num_actions, policy_paths,
                                            device=device)

    supervisor = PolicySupervisor(policies, active=active_name, ramp_ticks=cli.ramp_ticks)
    safety = SafetyGovernor(supervisor, damping_policy_name="damping")

    for name, path in policy_paths.items():
        info = discovered.get(name, {})
        training.register_source(name, task=cli.task, checkpoint=path,
                                 train_checkpoint=info.get("train_checkpoint"),
                                 simulator=info.get("simulator", "mjlab"),
                                 category=info.get("category"))

    def _load_policy_for_refresh(name, path, task):
        if task != cli.task:
            raise ValueError(f"'{name}' is task '{task}', this server is running '{cli.task}'")
        return load_policy(name, path, num_obs=num_obs, hidden_size=0, num_envs=adapter.num_envs,
                           description="Rediscovered from disk (refresh)", device=device,
                           num_actions=num_actions)

    def _load_trained_policy(job, checkpoint_path):
        """A just-finished job's export, loaded against THIS session's
        obs/action space — see drain_finished_training() above."""
        return load_policy(job.policy_name, checkpoint_path, num_obs=num_obs, hidden_size=0,
                           num_envs=adapter.num_envs, device=device, num_actions=num_actions,
                           description=f"Trained via the control web ({job.command})")

    service = ControlService(adapter, supervisor, safety, selector=None, training=training,
                             policy_loader=_load_policy_for_refresh, task_name=cli.task,
                             motion_file=cli.motion_file)
    service.env_stage = env_stage
    service.paused = os.environ.pop("RUGIAR_STOPPED", "") == "1"  # relaunched while stopped: stay stopped

    control_server = None
    if cli.control_port is not None:
        control_server = ControlServer(service, port=cli.control_port, token=cli.token)

    if not cli.headless and control_server is not None:
        repo_root = Path(REPO_ROOT)
        web_scenario, web_scenario_options = load_scenarios().resolve_scenario(cli)

        @control_server.app.get("/config")
        def _web_config():
            return {
                "viser_port": cli.viser_port,
                "camera_enabled": False,
                "depth_camera_enabled": False,
                # A tracking task has no velocity command envelope at all
                # (see MjlabAdapter's docstring): None makes app.js leave its
                # own defaults alone and hide the Command panel outright off
                # status()'s missing `command` key — see applyStatus(). A
                # velocity task (MjlabVelocityAdapter) publishes its trained
                # envelope, same shape as rugiar_driver.py's.
                "command_ranges": _command_ranges(adapter),
                # Same keys/semantics as rugiar_driver.py's /config, so
                # web/app.js's scenario UI (banner, race HUD, Ready button)
                # works unchanged on mjlab.
                "scenario": web_scenario.name if web_scenario else None,
                "scenario_options": web_scenario.web_options(web_scenario_options) if web_scenario else {},
                "ready_button": {
                    "visible": web_scenario.ready_button_visible if web_scenario else False,
                    "armed_by_default": web_scenario.ready_button_armed_by_default if web_scenario else False,
                },
            }

        control_server.app.mount(
            "/docs", StaticFiles(directory=str(repo_root / "docs"), html=True), name="docs",
        )
        control_server.app.mount(
            "/", StaticFiles(directory=str(repo_root / "web"), html=True), name="web",
        )

    if control_server is not None:
        control_server.serve_in_thread()
        listening_at = f"ControlServer listening at ws://localhost:{cli.control_port}/ws"
        if not cli.headless:
            listening_at += f" — unified control web at http://localhost:{cli.control_port}/"
        print(listening_at)

    zero_action = torch.zeros(adapter.num_envs, num_actions, device=device)

    def run_headless_smoke_test():
        """No viewer at all: request one switch partway through, purely to
        prove the mechanism works end-to-end without a browser attached —
        deliberately the same shape (and step budget) as
        rugiar_driver.py's own run_headless_smoke_test()."""
        other = next((n for n in policy_paths if n != active_name), None)
        if other is None:
            print(f"Only one policy loaded ('{active_name}') — running without a switch.")

        obs = adapter.get_observations()
        switched = False
        for i in range(80):
            if control_server is not None:
                control_server.drain_commands()
            if i == 40 and not switched and other is not None:
                print(f"[autonomous] requesting switch to '{other}' at step {i}")
                service.request_switch(other)
                switched = True
            action = service.tick(obs)
            adapter.send_action(action)
            obs = adapter.get_observations()
            if control_server is not None:
                control_server.publish_status(service.status())
            if i % 20 == 0:
                print(f"step {i:3d} | active={service.status()['active']} "
                      f"pending={service.status()['pending']} tripped={service.status()['safety_tripped']}")
        print("Headless smoke test done.")

    if cli.headless:
        try:
            run_headless_smoke_test()
        finally:
            env.close()
        return

    import viser  # noqa: E402 - only needed for the viewer path
    from mjlab.viewer.viser.viewer import ViserPlayViewer  # noqa: E402

    viser_server = viser.ViserServer(port=cli.viser_port, label="rugiar-mjlab")
    service.lab.viser = viser_server  # the neuro lab draws its stimulus arrows on the robot
    print(f"Viser web viewer started at http://localhost:{cli.viser_port}")

    viewer = None

    def hold_while_stopped() -> None:
        """STOP (service.pause()): nothing is simulated, drawn or inferred. The viewer's loop waits
        right here, the robot frozen as it was, only listening to commands; PLAY goes on from the
        same instant. Returning a zero action instead would keep the physics running, at full cost
        and with the robot moving. Family/stage/motion changes still go through."""
        published = 0.0
        while service.paused:
            if service.family_switch_requested is not None or service.stage_switch_requested is not None \
                    or service.motion_switch_requested is not None:
                return  # still paused: the relaunch tells the new process (_stopped_env)
            if supervisor.pending_name is not None:
                safety.tick(adapter.get_state())  # another policy picked while stopped: its gate decides, as always
            if time.monotonic() - published >= 0.5:
                drain_finished_training(training, supervisor, _load_trained_policy)
                control_server.publish_status(service.status())
                published = time.monotonic()
            time.sleep(0.05)
            control_server.drain_commands()

    def hold_view() -> None:
        """The tutor asks to hold the picture a moment. Listening meanwhile: E-STOP, STOP and a scene
        that ends do not wait for it."""
        until = time.monotonic() + getattr(adapter, "hold_request", 0.0)
        while getattr(adapter, "hold_request", 0.0) and time.monotonic() < until and not service.paused and not safety.tripped:
            time.sleep(0.02)
            if control_server is not None:
                control_server.drain_commands()
            if service.scene_status() is None:
                break
        if hasattr(adapter, "hold_request"):
            adapter.hold_request = 0.0

    def control_tick(obs) -> torch.Tensor:
        """The viewer's policy callback — this IS our per-tick control loop
        (see this module's docstring). Runs on the viewer's main loop
        thread, once per env.step(), so every ControlService call here is
        on the sim thread, per legged_gym/control/ARCHITECTURE.md."""
        if control_server is not None:
            control_server.drain_commands()
            hold_while_stopped()

        if service.restart_requested:
            service.restart_requested = False
            safety.reset()
            # Queued, not immediate: we're INSIDE the viewer's step, whose
            # caller is about to apply whatever we return. BaseViewer drains
            # its action queue at the top of the next tick, so the reset
            # lands cleanly between steps.
            if viewer is not None:
                viewer.request_reset()

        if service.family_switch_requested is not None:
            requested_task = service.family_switch_requested
            service.family_switch_requested = None
            _relaunch_for_family(cli, requested_task, service.paused)  # normally never returns

        if service.stage_switch_requested is not None:
            stage, name = service.stage_switch_requested
            service.stage_switch_requested = None
            _relaunch_for_stage(cli, stage, name, service.paused)  # normally never returns

        if service.motion_switch_requested is not None:
            requested_motion = service.motion_switch_requested
            service.motion_switch_requested = None
            _relaunch_for_motion(cli, requested_motion, service.paused)  # normally never returns

        # Same "web layer requests, sim-loop thread executes" boundary as the
        # three flags above: loading a policy module isn't safety-relevant,
        # but it does touch the same supervisor the control loop reads every
        # tick, so it belongs on this thread and not the socket thread.
        drain_finished_training(training, supervisor, _load_trained_policy)

        action = service.tick(obs[MjlabAdapter.OBS_GROUP])
        # The viewer calls env.step() itself, right after this returns, so
        # this is the adapter's last chance to pin per-step state (a
        # velocity task's manual command — see MjlabVelocityAdapter).
        adapter.before_step()
        hold_view()
        if control_server is not None:
            control_server.publish_status(service.status())
        # tick() returns None while paused — a zero action is exactly the
        # damping skill's own output (hold the default pose against the PD
        # controller), which is the right thing to feed a viewer that is
        # going to step the physics regardless.
        action = zero_action if action is None else action
        flt = getattr(adapter, "filter_action", None)  # the tutor view acts an order's correction out
        return flt(action) if flt is not None else action

    viewer = ViserPlayViewer(env, control_tick, viser_server=viser_server)
    service.lab.viser_viewer = viewer  # its scene offset: the 3D view follows the robot

    token_qs = f"?token={cli.token}" if cli.token else ""
    if control_server is not None:
        print(f"\nOpen http://localhost:{cli.control_port}{token_qs} — switch policies, pause/restart, "
              f"E-STOP. {cli.viser_port} is the raw 3D view.")
    try:
        viewer.run()
    finally:
        env.close()


if __name__ == '__main__':
    main()
