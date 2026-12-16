"""
ControlService — the one call surface. A viser button callback calls
`service.request_switch("cautious")`. An autonomous Selector loop calls the
exact same method. A future WebSocket/HTTP bridge for controlling a real,
UI-less robot from an external web app would also just call this method —
it would be a thin transport wrapper around this class, not a parallel
implementation.

Today this class is used in-process (see legged_gym/scripts/rugiar_driver.py):
viser's GUI callbacks call straight into it, no network hop needed for a
local sim demo. The moment you want to drive this from a *different*
process or machine (a real robot with no local display, an external web
app), wrap this same class with a tiny JSON-RPC-ish layer over WebSocket —
switch/status/pause/estop is the whole surface, per the architecture
write-up in the README.
"""
from __future__ import annotations

import os
import uuid
import warnings
import re
import math
import time
from pathlib import Path
from typing import Callable, Optional

import torch

from .adapter import RobotAdapter, Lifecycle
from .policy import weight_fingerprint
from .run_recorder import RunRecorder
from .scoring import score_run
from .safety import SafetyGovernor
from .selector import Selector
from .supervisor import PolicySupervisor
from .training import TrainingManager, REPO_ROOT

# Where mjlab reference-motion clips live on disk -- the glob root for
# list_motions() and the only directory switch_motion() will ever resolve a
# path into (see its docstring for why that's enforced, not just assumed).
# Genesis has no equivalent concept -- see both methods' NotImplementedError
# guard via _require_motion_capable().
MOTION_DIR = REPO_ROOT / "resources" / "reference_motion" / "unitree_g1" / "mjlab_run"


def motion_clip_rows(discovered: dict, task: Optional[str] = None) -> list:
    """The has_policy-annotated clip list behind list_motions() — a bare
    module function (not a method) so rugiar's CLI can call it directly
    with its own `TrainingManager.discover_local_policies()` result,
    without needing a live ControlService/driver session (mirrors why
    task_defaults()/catalog() live on TrainingManager itself rather than
    ControlService: no adapter/session is actually needed to answer this).
    `discovered` is the name->info dict from discover_local_policies(),
    passed in rather than re-fetched here so a caller that already has a
    copy doesn't pay for a second disk scan. `task`, if given, scopes
    has_policy to only that task's local policies — see list_motions()'s
    own docstring for the exact-field-vs-heuristic precedence, unchanged
    here."""
    if task is not None:
        discovered = {n: i for n, i in discovered.items() if i.get("task") == task}
    clips = sorted(MOTION_DIR.glob("*.npz")) if MOTION_DIR.is_dir() else []

    exact_motion_files = set()
    for info in discovered.values():
        recorded = info.get("motion_file")
        if recorded:
            path = Path(recorded)
            exact_motion_files.add(str((path if path.is_absolute() else REPO_ROOT / path).resolve()))

    policy_stems = [n.lower() for n, i in discovered.items() if not i.get("motion_file")]

    result = []
    for clip in clips:
        stem = clip.stem.lower()
        has_policy = str(clip.resolve()) in exact_motion_files or \
            any(stem in name or name in stem for name in policy_stems)
        result.append({
            "name": clip.stem,
            "path": str(clip.relative_to(REPO_ROOT)),
            "has_policy": has_policy,
        })
    return result


SERVER_ID = uuid.uuid4().hex


class ControlService:
    paused = False
    task_name: Optional[str] = None
    training = None
    _scene: Optional[dict] = None        # what the Training tab plays (start_scene)
    _scene_fit: Optional[dict] = None    # the order lengths there were before it
    _let_go = False                      # this trip already took the stimuli off the robot (_drop_stimuli)

    def __init__(
        self,
        adapter: RobotAdapter,
        supervisor: PolicySupervisor,
        safety: SafetyGovernor,
        selector: Optional[Selector] = None,
        training: Optional[TrainingManager] = None,
        policy_loader: Optional[Callable[[str, str, str], "Policy"]] = None,  # noqa: F821 - see refresh_local_policies()
        task_name: Optional[str] = None,
        motion_file: Optional[str] = None,
    ):
        self.adapter = adapter
        self.supervisor = supervisor
        self.safety = safety
        self.selector = selector
        self.training = training
        # Which registered task THIS process's Genesis scene was built for —
        # e.g. "g1" or "g1_target". Only used to answer list_families()'s
        # `current` field and to validate switch_family() requests; None on a
        # caller that doesn't pass it (e.g. RealAdapter setups, or tests)
        # simply means family-switching isn't offered.
        self.task_name = task_name
        # Which reference-motion clip (repo-root-relative path) THIS mjlab
        # process's tracking command term was built against — only used to
        # answer list_motions()'s `current` field. None on any non-mjlab
        # caller (motion clips aren't a Genesis concept — see
        # _require_motion_capable()) or one that doesn't pass it.
        self.motion_file = motion_file
        # Set by switch_family() to the requested task name, drained (and
        # acted on) once per tick by rugiar_driver.py's main loop — same
        # "record intent, sim loop owns the actual work" split as
        # restart_requested below, except a family switch's "actual work" is
        # a process self-relaunch (see switch_family()'s docstring for why).
        self.family_switch_requested: Optional[str] = None
        # Tasks trained in stages: the stage the viewer env was built for (the driver sets it), and
        # a pending (stage, policy) relaunch when a policy of another stage is picked -- so the env,
        # its rewards and episode length are always those of the policy driving (F1).
        self.env_stage: Optional[str] = None
        self.stage_switch_requested: Optional[tuple] = None
        # Set by switch_motion() to the requested clip's repo-root-relative
        # path, drained once per tick by rugiar_driver_mjlab.py's control_tick
        # — same split as family_switch_requested above, and for the same
        # reason: mjlab can't rebuild its motion command term without a
        # fresh env, so a motion switch is also a process self-relaunch (see
        # switch_motion()'s docstring). Always None on a non-mjlab session.
        self.motion_switch_requested: Optional[str] = None
        # Neuro lab (docs/neuro_lab_plan.md): live activations, limb stimuli, shaking experiments.
        from legged_gym.control.neuro_lab import NeuroLab
        self.lab = NeuroLab(self)
        # The scene the Training tab plays (WATCH), owned here and not by the page, so a reload or
        # a second client sees what is running (docs/web_architecture_review.md, F3/6.1). None =
        # idle: the active policy with no order, which is how the server starts.
        self._scene: Optional[dict] = None
        # Turns a (name, checkpoint_path, task) triple into a loaded, in-process
        # Policy compatible with THIS running sim's obs/action space — see
        # refresh_local_policies() below. Lives outside ControlService/
        # TrainingManager on purpose: building a runtime Policy needs the
        # current env's obs size / hidden size / num_envs, which only
        # rugiar_driver.py's main() has in scope (same reason
        # drain_finished_training() there calls load_policy() directly
        # instead of this class doing it). None on a caller that never
        # wires one up (e.g. a future real-robot deployment with no local
        # training/refresh story) — refresh_local_policies() then no-ops.
        self.policy_loader = policy_loader
        self.paused = False
        # Restart only *records* intent, same shape as PolicySupervisor's
        # request_switch — the sim loop owns `obs` (the raw observation
        # tensor fed to policies) and must refresh it right after the reset,
        # so the actual adapter.reset()/safety.reset() calls stay in
        # rugiar_driver.py's loop rather than here. See restart()'s
        # docstring.
        self.restart_requested = False
        # Odometry tracking (simulator ground-truth position deltas) — see
        # get_odometry() below.
        self._last_odometry_pos: Optional[torch.Tensor] = None
        self._odometry_distance: float = 0.0
        self._odometry_start_time: Optional[float] = None

        # Competition run recording (runs/<scenario>/<team_id>/<run_id>/) —
        # see run_recorder.py. Idle (no-op record_tick calls) until
        # start_run() is called; simulator-only, see that module's docstring.
        self.run_recorder = RunRecorder()
        self._run_clock_start: Optional[float] = None

    # ---- the "human or autonomous, same call" surface ----

    def request_switch(self, name: str) -> bool:
        stage = getattr(self.supervisor.policies.get(name), "stage", "") or ""
        if self.env_stage and stage and stage != self.env_stage and not self.safety.tripped:
            # Another stage's policy: the env must be rebuilt for it (the driver relaunches on the
            # same ports, the page reconnects by itself). Checked first: a relaunch that cannot
            # start would leave no server.
            self._stage_cfg(self.task_name, stage)
            making = [j.policy_name for j in getattr(self.training, "jobs", {}).values() if j.status in ("starting", "running")]
            if making:
                raise ValueError(f"'{name}' needs the simulation to start again, and '{making[0]}' (Create Policy) would be "
                                 "lost: wait for it or stop it first")
            self.stage_switch_requested = (stage, name)
            return True
        return self.supervisor.request_switch(name)

    def delete_policy(self, name: str) -> None:
        """Discards a policy entirely — pulled from the switchable list AND
        the clone-from catalog, its exported checkpoint deleted from disk.
        For a training experiment that converged to something useless (the
        motivating case: a policy that never settled into a coherent gait —
        no reason to keep cluttering the panel or offering it as a
        fine-tuning base). Irreversible. Raises if `name` is 'damping', is
        currently active, or has a switch pending — see
        PolicySupervisor.remove_policy()'s docstring for why; the caller
        has to switch to something else first."""
        self.supervisor.remove_policy(name)
        if self.training is not None:
            self.training.forget_source(name)
            from legged_gym.control import policy_catalog
            policy_catalog.forget(name)

    def set_run_monitor(self, run_id: str, on: bool = True) -> dict:
        """Live cuts of a training running outside the web (its card's 👁 switch). Off: the
        training goes on without being cut; on again: the next cut is the newest checkpoint."""
        if self.training is None:
            raise NotImplementedError("no training manager")
        return self.training.set_run_monitor(run_id, on)

    def refresh_local_policies(self) -> list:
        """Rescans ./policies/<name>/ for folders not yet loaded into THIS
        running process and loads/registers each one — the counterpart to
        drain_finished_training() in rugiar_driver.py, which only catches
        completions of jobs THIS process itself started. A policy trained
        by a separate process (e.g. the `rugiar` CLI, running independently
        of any server) writes straight to disk and is otherwise invisible
        here until the server restarts — see rugiar's SKILL.md
        "Picking up policies trained outside the web" for why. Returns the
        list of names actually added (empty if nothing new was found, or if
        no policy_loader/training was wired up at construction). Best-effort
        per policy — one bad/incompatible checkpoint (e.g. a different
        task's obs shape) is skipped rather than blocking the rest."""
        if self.training is None or self.policy_loader is None:
            return []
        known = set(self.supervisor.policies.keys())
        discovered = self.training.discover_local_policies(exclude=known)
        added = []
        for name, info in discovered.items():
            try:
                # policy_loader is responsible for rejecting a task mismatch
                # (a different obs/action space) itself — see
                # rugiar_driver.py's wiring; ObsSpec enforcement elsewhere
                # is only a warning, not a hard stop, so this can't rely on
                # load_policy() to catch it after the fact.
                new_policy = self.policy_loader(name, info["checkpoint"], info["task"])
            except Exception:  # noqa: BLE001 - one bad/mismatched checkpoint must not block the rest
                continue
            self.supervisor.add_policy(new_policy)
            self.training.register_source(
                name, task=info["task"], checkpoint=info["checkpoint"],
                train_checkpoint=info.get("train_checkpoint"),
                simulator=info.get("simulator", "genesis"),
                category=info.get("category"),
            )
            added.append(name)
        return added

    _NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

    def rename_policy(self, old_name: str, new_name: str) -> None:
        """Renames a policy everywhere its identity is recorded: the
        running supervisor (so it stays switchable/active under the new
        name, mid-switch or not — see PolicySupervisor.rename_policy()),
        and its `policies/<name>/` folder plus clone-from catalog entry
        (see TrainingManager.rename_policy()). Requires a dedicated
        training folder, same restriction as the delete path's
        forget_source() — `stable` and other bare --policy CLI sources
        have no folder to rename and are rejected by the training-side
        call below. Does the supervisor rename first: if the training-side
        folder rename then fails (name collision, no folder), the running
        policy is left renamed but the catalog/disk are untouched, which
        is recoverable (rename back) rather than the reverse — a folder
        renamed on disk with the supervisor still pointing at the old
        name, which would make the policy unswitchable."""
        new_name = new_name.strip()
        if not new_name:
            raise ValueError("new name can't be empty")
        if not self._NAME_RE.match(new_name):
            raise ValueError("policy names may only contain letters, digits, '_', '-', '.'")
        if new_name == "damping":
            raise ValueError("'damping' is reserved and can't be used as a policy name")
        if new_name == old_name:
            return
        self.supervisor.rename_policy(old_name, new_name)
        if self.training is not None:
            self.training.rename_policy(old_name, new_name)
            from legged_gym.control import policy_catalog
            policy_catalog.renamed(old_name, new_name)

    def policy_info(self, name: str) -> Optional[dict]:
        """Backs the Policies list's "info" popup — everything known about
        how `name` came to exist: the exact command that trained it, what
        it was cloned from, entropy_coef, file paths, and (when available)
        the parsed `Mean action noise std` / `Mean reward` / `Mean episode
        length` trend plus final reward-term breakdown. Returns None rather
        than raising for a policy with no `policies/<name>/meta.json` (e.g.
        `stable`, an external checkpoint with no training history at all —
        see TrainingManager.finalize_policy()'s docstring) — the UI shows
        "no training info available" for that case instead of an error."""
        if self.training is None:
            return None
        try:
            return self.training.policy_info(name)
        except (FileNotFoundError, OSError):
            return None

    def get_policy_architecture(self, name: str) -> Optional[dict]:
        """Backs the info dock's network diagram: the actor's real layer
        sizes plus, when the policy belongs to the running task, what every
        input and output means (legged_gym/control/architecture.py). None
        for a policy with no policies/<name>/ folder."""
        from .architecture import describe
        from .training import POLICIES_DIR

        policy_dir = POLICIES_DIR / name
        if not policy_dir.is_dir():
            return None
        task = None
        try:
            import json as _json
            task = _json.loads((policy_dir / "meta.json").read_text()).get("task")
        except (OSError, ValueError):
            pass
        env = getattr(self.adapter, "env", None)
        return describe(policy_dir, task, env=env, env_task=self.task_name)

    def get_policy_weight_fingerprint(self, name: str) -> Optional[dict]:
        """Backs the Policy Info Dock's Weight Fingerprint panel -- real
        weight tensors read straight from `name`'s loaded checkpoint, one
        row per 2D weight matrix. Returns None if `name` isn't a currently
        loaded policy at all (mirrors policy_info()'s own "missing ->
        None, not an error" convention); returns
        {"supported": False, "reason": ...} rather than an empty/broken
        panel when the policy IS loaded but its checkpoint format has no
        inspectable weights -- see weight_fingerprint()'s docstring for
        exactly which formats that covers (ONNX-backed policies and the
        'damping' zero-action fallback)."""
        policy = self.supervisor.policies.get(name)
        if policy is None:
            return None
        layers = weight_fingerprint(policy.backend)
        if layers is None:
            return {
                "supported": False,
                "reason": "No inspectable weights for this checkpoint format (ONNX, or the damping fallback).",
            }
        return {"supported": True, "layers": layers}

    def _policy_created(self, name: str) -> Optional[float]:
        """Creation time of policies/<name>/ (its folder, through a symlink; birth time where
        the OS keeps one, else its last change), cached: status() runs ~10 Hz."""
        cache = self.__dict__.setdefault("_created_cache", {})
        if name not in cache:
            try:
                st = os.stat(REPO_ROOT / "policies" / name)
                cache[name] = float(getattr(st, "st_birthtime", st.st_mtime))
            except OSError:
                cache[name] = None
        return cache[name]

    def status(self) -> dict:
        s = self.supervisor.status
        s["paused"] = self.paused
        s["safety_tripped"] = self.safety.tripped
        # Every user-selectable policy name — "damping" is the safety
        # fallback skill, not a switch target, so it's excluded the same
        # way rugiar_driver.py's viser panel already excludes it.
        s["policies"] = [name for name in self.supervisor.policies if name != "damping"]
        # When each policy was made (epoch s; None = unknown), so the web lists the newest
        # first (José, 2026-12-09: "ordena las policies por antigüedad, las más nuevas arriba").
        s["policy_created"] = {name: self._policy_created(name) for name in s["policies"]}
        # Curriculum stage of each policy (meta.json), so the lab's Training tab lists the
        # policies of the training it shows.
        s["policy_stage"] = {name: getattr(self.supervisor.policies[name], "stage", "") or ""
                             for name in s["policies"]}
        # Adapter-declared, not UI-hardcoded — see SimAdapter/RealAdapter's
        # backend_name/capabilities class attributes. Lets a control web
        # show the same panel for sim and real, graying out what the
        # current backend can't do (e.g. "restart" on real hardware).
        s["backend"] = getattr(self.adapter, "backend_name", "sim")
        # The robot's own reward terms, live (mjlab adapters): the info dock charts them like a
        # training's curves, for the case running in the web now.
        live = getattr(self.adapter, "live_rewards", None)
        if live is not None:
            s["live_rewards"] = live
        s["current_task"] = self.task_name
        s["capabilities"] = getattr(self.adapter, "capabilities", {})
        # Optional — only SimAdapter exposes these today (see adapter.py's
        # command/random_events properties). Absent entirely for adapters
        # that don't support manual velocity/stimulus control.
        if hasattr(self.adapter, "command"):
            command = self.adapter.command
            s["command"] = {"vx": command[0], "vy": command[1], "yaw": command[2]}
            if len(command) > 3:
                # Height-capable tasks (MjlabVelocityAdapter over
                # UniformVelocityHeightCommand) append the 4th channel; the
                # web UI shows its height slider only when this key exists.
                s["command"]["height"] = command[3]
            grip = getattr(self.adapter, "grip", None)
            if grip is not None:
                # Rugiar-G1Edu-Hands: [left, right] closure, 0 open .. 1 closed.
                s["command"]["grip"] = grip
        if hasattr(self.adapter, "walk_target"):
            # Antagonist walk family: the point/magnitude the policy is asked
            # and the commanded vs actual velocity (see MjlabWalkTargetAdapter).
            s["walk_target"] = self.adapter.walk_target
        if hasattr(self.adapter, "controls"):
            s["controls"] = self.adapter.controls  # the sticks as held now, and the random orders moving them
        if hasattr(self.adapter, "random_events"):
            s["random_events"] = self.adapter.random_events
        if hasattr(self.adapter, "episode_timeout_s"):
            s["episode_timeout_s"] = self.adapter.episode_timeout_s
        if hasattr(self.adapter, "operator_speed_limit"):
            s["operator_speed_limit"] = self.adapter.operator_speed_limit
        if self.training is not None:
            s["training_jobs"] = self.training.status()
        s["telemetry"] = self._telemetry()
        s["scene"] = self.scene_status()
        s["env_stage"] = self.env_stage
        if self.stage_switch_requested is not None:
            s["relaunching_for_stage"] = self.stage_switch_requested[0]
        return s

    def _telemetry(self) -> Optional[dict]:
        """Live IMU-adjacent readout for the web panel — see RobotState's
        own field docstrings for what's a real sensor vs. simulator-only
        ground truth (surfaced verbatim in each field's 'source' below so
        the UI doesn't have to duplicate that knowledge). get_state() just
        reads already-populated tensors (no extra sim step), so this is
        cheap to call every tick. Only env 0 — rugiar_driver.py's live
        control demo always runs num_envs=1."""
        try:
            state = self.adapter.get_state()
        except Exception:  # noqa: BLE001 - a telemetry glitch must not break status()
            return None

        def scalar(t):
            return float(t[0]) if t is not None else None

        def vec3(t):
            return [float(x) for x in t[0]] if t is not None else None

        yaw = None
        if getattr(self.adapter, "base_quat_order", None) == "wxyz" and state.base_quat is not None:
            w, x, y, z = (float(v) for v in state.base_quat[0])
            yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

        tele = {
            "base_yaw": {
                "value": yaw, "unit": "rad", "source": "sim_ground_truth",
                "label": "Heading (yaw)",
                "note": "World-frame heading from the simulator's base orientation; lets a "
                        "client pilot a course (agility_pilot.py). None where the backend's "
                        "quaternion order isn't declared.",
            },
            "base_height": {
                "value": scalar(state.base_height), "unit": "m", "source": "sim_ground_truth",
                "label": "Base height",
                "note": "Not measured by any real sensor — the simulator's own base z position. "
                        "Fine as a training-time target (training only ever runs in sim); would need "
                        "a different signal (e.g. leg kinematics) to ever inform a real-robot policy.",
            },
            "projected_gravity": {
                "value": vec3(state.projected_gravity), "unit": "g", "source": "sensor",
                "label": "Orientation (gravity in body frame)",
                "note": "What an IMU actually gives you: the gravity vector expressed in the robot's "
                        "own frame — upright is ~(0,0,-1); the same signal legged_robot.py's fall "
                        "detection watches.",
            },
            "base_ang_vel": {
                "value": vec3(state.base_ang_vel), "unit": "rad/s", "source": "sensor",
                "label": "Angular velocity (gyroscope)",
                "note": "Real IMU gyroscope reading — available on both sim and real hardware.",
            },
            "base_lin_vel": {
                "value": vec3(state.base_lin_vel), "unit": "m/s", "source": "sim_ground_truth",
                "label": "Linear velocity",
                "note": "Not directly sensed on real hardware (no IMU measures velocity, only "
                        "acceleration) — simulator ground truth only, None on RealAdapter.",
            },
            "base_pos_xy": {
                "value": vec3(state.base_pos_xy), "unit": "m", "source": "sim_ground_truth",
                "label": "Position (x, y)",
                "note": "World-frame base position — not measured by any real sensor. Used by the "
                        "'race' scenario's track overlay (web/app.js) to time a run and detect the "
                        "finish line; simulator ground truth only, None on RealAdapter.",
            },
        }
        wt = getattr(self.adapter, "walk_target", None)
        if wt is not None:
            # Antagonist walk family: what the policy is asked, and whether it obeys.
            tele["walk_goal"] = {
                "value": [wt["x"], wt["y"]], "unit": "m", "source": "sim_ground_truth",
                "label": f"Walk goal (x ahead, y left) — {wt['mode']}",
                "note": "Where the robot is asked to walk, in its heading frame: the mean of the hand "
                        "points that carry an order (magenta = left, orange = right on the floor). With "
                        "the sticks they are re-placed every tick. Point mode: a fixed spot "
                        "(set_walk_target), it shrinks as the robot gets there.",
            }
            tele["walk_magnitude"] = {
                "value": wt["magnitude"], "unit": "", "source": "sim_ground_truth",
                "label": "Walk magnitude (speed 0..1)",
                "note": "1 = the gait's top speed in that direction (1.0 ahead, 0.6 back, 0.4 sideways m/s).",
            }
            tele["walk_v_cmd"] = {
                "value": wt["v_cmd"], "unit": "m/s", "source": "sim_ground_truth",
                "label": "Velocity asked (green arrow)",
                "note": "Towards the goal at magnitude x top speed, slowing down within ~0.7 m, zero on it.",
            }
            tele["walk_v_now"] = {
                "value": wt["v_now"], "unit": "m/s", "source": "sim_ground_truth",
                "label": "Velocity actual (white arrow)",
                "note": "The pelvis' velocity in its heading frame: compare with the asked one.",
            }
        return tele

    def _update_odometry(self, state) -> None:
        """Integrates base_pos_xy deltas once per control tick (called from
        tick()). It has to be per TICK, not per get_odometry() call: the
        teleport check below compares consecutive samples, and between two
        calls seconds apart a walking robot easily covers more than the
        threshold. That made every second call look like a reset, so the
        reported distance stayed at 0 (seen 2026-11-17 on the mjlab G1-EDU
        session)."""
        pos = getattr(state, "base_pos_xy", None)
        if pos is None:
            return
        now = time.time()
        if self._odometry_start_time is None or self._last_odometry_pos is None:
            self._odometry_start_time = now
            self._last_odometry_pos = pos.clone()
            self._odometry_distance = 0.0
            return
        step_dist = float(torch.norm(pos[0] - self._last_odometry_pos[0]))
        # A jump this large in ONE tick means a reset/teleport happened
        # underneath us (restart(), family switch, episode reset) rather
        # than real motion — re-baseline instead of counting it as travel.
        if step_dist > 1.0:
            self._odometry_start_time = now
            self._odometry_distance = 0.0
        else:
            self._odometry_distance += step_dist
        self._last_odometry_pos = pos.clone()

    def get_odometry(self) -> Optional[dict]:
        """Cumulative distance traveled, elapsed time, and average speed
        since tracking started (the first tick) or since the last detected
        reset — integrated every tick by _update_odometry() from simulator
        ground-truth base position (RobotState's `base_pos_xy`). Returns
        None on a backend where that's not available (real hardware —
        nothing directly senses world-frame position there), same "None
        means genuinely unavailable, not zero" rule as `base_height`/
        `base_lin_vel` above. Primarily for an external agent (e.g.
        rugiar_mcp) to answer "how far have I moved?"."""
        state = self.adapter.get_state()
        if getattr(state, "base_pos_xy", None) is None:
            return None
        if self._odometry_start_time is None:
            return {"distance_traveled": 0.0, "time_elapsed": 0.0, "average_speed": 0.0}
        elapsed = time.time() - self._odometry_start_time
        avg_speed = self._odometry_distance / elapsed if elapsed > 0 else 0.0
        return {
            "distance_traveled": round(self._odometry_distance, 3),
            "time_elapsed": round(elapsed, 3),
            "average_speed": round(avg_speed, 3),
        }

    # ---- training a new policy (see legged_gym/control/training.py) ----

    def _compatible_training_tasks(self) -> Optional[list]:
        """Only tasks whose observation space matches the currently-loaded
        policies are offered — a trained policy that doesn't match can't be
        hot-loaded into this running supervisor (PolicySupervisor requires
        one shared observation space; see supervisor.py's ObsSpec check).
        Returns None (meaning "don't filter") if the current env's obs count
        can't be determined."""
        env = getattr(self.adapter, "env", None)
        num_obs = getattr(getattr(env, "cfg", None), "env", None)
        num_obs = getattr(num_obs, "num_observations", None)
        if num_obs is None:
            return None
        from legged_gym.utils import task_registry
        compatible = []
        for name in task_registry.task_classes:
            try:
                env_cfg, _ = task_registry.get_cfgs(name)
            except Exception:  # noqa: BLE001 - a broken/unregistered cfg shouldn't break the catalog
                continue
            if getattr(env_cfg.env, "num_observations", None) == num_obs:
                compatible.append(name)
        return compatible

    def training_catalog(self) -> dict:
        """Everything the Create Policy panel needs to render its form and
        compose a command: trainable tasks compatible with this running sim,
        and every currently-loaded policy that's clonable (has a known
        checkpoint) as a fine-tuning base."""
        if self.training is None:
            raise NotImplementedError("no TrainingManager configured for this ControlService")
        return self.training.catalog(compatible_tasks=self._compatible_training_tasks())

    def start_training(self, policy_name: str, task: str, num_envs: int = 64,
                        max_iterations: Optional[int] = None, max_minutes: Optional[float] = None,
                        base_policy: Optional[str] = None,
                        cmd_vx: Optional[list] = None, cmd_vy: Optional[list] = None,
                        cmd_yaw: Optional[list] = None,
                        base_height_target: Optional[float] = None,
                        lin_vel_z_target: Optional[float] = None,
                        ang_vel_xy_target: Optional[float] = None,
                        orientation_tilt_target: Optional[float] = None,
                        push_robots: Optional[bool] = None,
                        max_push_vel_xy: Optional[float] = None,
                        push_interval_s: Optional[float] = None,
                        push_dir: Optional[str] = None,
                        entropy_coef: Optional[float] = None,
                        reward_scale_overrides: Optional[dict] = None,
                        motion_file: Optional[str] = None,
                        backend: str = "local") -> str:
        """Launches a new training job; returns its job id. Training runs
        out-of-process (see TrainingManager) — this call returns immediately,
        the job's progress shows up in status()['training_jobs'], and the
        resulting policy is hot-loaded into the supervisor automatically once
        it finishes (see rugiar_driver.py's per-tick poll_finished_training()
        drain, mirroring how restart_requested is drained today).

        Time budget is either or both of max_iterations/max_minutes —
        whichever is hit first stops training (see web_train.py's chunked
        learn() loop). base_height_target/lin_vel_z_target/ang_vel_xy_target/
        orientation_tilt_target/push_robots/max_push_vel_xy/push_interval_s
        are the "stability target" knobs — override the task's own
        reward/domain-rand defaults, e.g. to hold a fine-tuning base's
        crouched height instead of the task's standing height.
        entropy_coef overrides PPO's exploration-noise bonus weight — watch
        for a run whose action noise std climbs instead of shrinks (visible
        live via web_train.py's log); that's this knob set too high for how
        weak the task's actual reward signal is, not a bug to fix elsewhere.
        reward_scale_overrides overrides any subset of the task's own
        <Cfg>.rewards.scales — see TrainingManager.task_defaults()'s
        'reward_scales' for the full set this task defines and its current
        default for each, and web_train.py's --reward_scale for the
        per-term sign convention (positive rewards more of that term,
        negative penalizes it). backend='kaggle' runs this same job on a
        Kaggle GPU kernel instead of a local CPU subprocess — see
        TrainingManager.start()/backends/kaggle.py; only available when
        system_info()['kaggle_available'] is true, and Clone-from
        (base_policy/from_checkpoint) isn't supported on it yet.
        motion_file is the reference-motion clip to train against — REQUIRED
        for an mjlab motion-tracking task (e.g. Rugiar-G1-Mimic, whose
        registered command term has no default clip) and ignored by tasks
        with no motion term. An mjlab task routes to mjlab_train.py under
        `.venv-mjlab` instead of web_train.py, and does not support
        backend='kaggle' (that bootstrap is IsaacGym-specific) nor any of the
        velocity-command/stability/push knobs above — see
        TrainingManager.start()'s dispatch."""
        if self.training is None:
            raise NotImplementedError("no TrainingManager configured for this ControlService")
        return self.training.start(
            policy_name=policy_name, task=task, num_envs=num_envs,
            max_iterations=max_iterations, max_minutes=max_minutes,
            base_policy=base_policy, cmd_vx=cmd_vx, cmd_vy=cmd_vy, cmd_yaw=cmd_yaw,
            base_height_target=base_height_target,
            lin_vel_z_target=lin_vel_z_target, ang_vel_xy_target=ang_vel_xy_target,
            orientation_tilt_target=orientation_tilt_target,
            push_robots=push_robots,
            entropy_coef=entropy_coef,
            max_push_vel_xy=max_push_vel_xy, push_interval_s=push_interval_s,
            push_dir=push_dir,
            reward_scale_overrides=reward_scale_overrides,
            motion_file=motion_file,
            backend=backend,
        )

    def fuse_policies(self, names: list, out_name: str, weights: Optional[list] = None,
                       method: str = "weighted_average", export_task: Optional[str] = None) -> dict:
        """Merges 2+ already-registered local policies' weights into a new
        one — see TrainingManager.fuse_policies() for the actual merge/
        validation logic (this is a thin delegate, same style as
        start_training() above). Unlike start_training(), this runs to
        completion synchronously and returns the result directly — merging
        weights is a tensor op that takes seconds, not a multi-minute
        subprocess job, so there's no job id / polling story here.
        refresh_local_policies() afterward is what hot-loads the fused
        result into the running supervisor immediately, the same way a
        finished training job gets picked up (see poll_finished_training())
        — without it the new policy would only appear after the next
        connection/restart."""
        if self.training is None:
            raise NotImplementedError("no TrainingManager configured for this ControlService")
        result = self.training.fuse_policies(
            names, out_name, weights=weights, method=method, export_task=export_task)
        self.refresh_local_policies()
        return result

    def start_distillation(self, teacher: str, task: str, out_name: str,
                            rollout_steps: Optional[int] = None, bc_epochs: Optional[int] = None,
                            lr: Optional[float] = None, num_envs: Optional[int] = None,
                            method: str = "behavior_cloning") -> str:
        """Launches a new distillation job; returns its job id — same "runs
        out-of-process, returns immediately, progress shows up in
        status()['training_jobs'], hot-loaded automatically once it
        finishes" shape as start_training() above (see
        TrainingManager.start_distillation()'s docstring for why: a BC
        rollout+train run takes real wall-clock time, unlike fuse_policies()
        below). `teacher` may be ANY known local policy — crucially
        including ones with no train_checkpoint.pt at all (fuse_policies()
        requires one; this is the feature that doesn't), like `stable`. See
        distillation.DISTILL_METHODS (surfaced via training_catalog()'s
        `distill_methods` key) for the method options."""
        if self.training is None:
            raise NotImplementedError("no TrainingManager configured for this ControlService")
        kwargs = {}
        if rollout_steps is not None:
            kwargs["rollout_steps"] = rollout_steps
        if bc_epochs is not None:
            kwargs["bc_epochs"] = bc_epochs
        if lr is not None:
            kwargs["lr"] = lr
        if num_envs is not None:
            kwargs["num_envs"] = num_envs
        return self.training.start_distillation(teacher, task, out_name, method=method, **kwargs)

    def task_defaults(self, task: str) -> dict:
        """Reference values (e.g. the task's own default pelvis height) for
        the Create Policy panel's 'relative' target fields — see
        TrainingManager.task_defaults for what these are and aren't."""
        if self.training is None:
            raise NotImplementedError("no TrainingManager configured for this ControlService")
        return self.training.task_defaults(task)

    def kaggle_quota(self, force: bool = False) -> dict:
        """Weekly Kaggle GPU/TPU budget: used, reserved by running kernels,
        allowed, remaining, and when it resets. Non-blocking (cached, refreshed
        on a background thread) — see backends/kaggle.py::kaggle_quota. Local
        training has no such budget, so there is no local counterpart."""
        from .backends import kaggle as kaggle_backend
        return kaggle_backend.kaggle_quota(force=bool(force))

    def system_info(self) -> dict:
        """What this server's machine actually is — CPU, RAM, GPU
        availability, simulator backend — for the web panel that shows it
        (the user explicitly didn't want to be guessing at what their
        hardware can handle)."""
        if self.training is None:
            raise NotImplementedError("no TrainingManager configured for this ControlService")
        info = self.training.system_info()
        info["control_backend"] = getattr(self.adapter, "backend_name", "sim")
        return info

    def estimate_training_time(self, num_envs: int, max_iterations: Optional[int] = None,
                                max_minutes: Optional[float] = None, backend: str = "local",
                                task: Optional[str] = None) -> dict:
        """(iterations, seconds) estimate for a would-be training job, from
        that BACKEND+SIMULATOR's own history of completed jobs (see
        TrainingManager.estimate — local-genesis, local-mjlab and Kaggle are
        different throughput regimes, never pooled together). `task` is what
        lets a "local" request disambiguate between local-genesis and
        local-mjlab history (both persist backend="local" — see
        TrainingBackend.job_backend's docstring); omitting it falls back to
        estimate()'s legacy raw-backend filter. Called live as the Create
        Policy form's fields change, works whether the user filled in
        iterations, minutes, or both."""
        if self.training is None:
            raise NotImplementedError("no TrainingManager configured for this ControlService")
        return self.training.estimate(num_envs, max_iterations=max_iterations,
                                        max_minutes=max_minutes, backend=backend, task=task)

    def pause(self) -> None:
        self.paused = True

    def resume(self) -> None:
        self.paused = False

    def restart(self) -> None:
        """Requests a reset to the default standing pose, keeping the
        currently active policy. Only records intent (mirrors
        PolicySupervisor.request_switch) — see __init__'s note on why the
        actual reset happens in the sim loop, not here."""
        self.restart_requested = True
        self.paused = False  # a restart is asked for to see it

    def start_run(self, scenario: str, team_id: Optional[str] = None,
                   code_fingerprint: Optional[str] = None) -> dict:
        """Opens a new competition-run recording — see run_recorder.py.
        Caller (web/app.js's beginRace(), for the three scenarios
        INNOVATON grades) decides WHEN a run starts by calling this over
        the 'start_run' RPC (see transport.py's METHODS); this class has
        no opinion on scenario state, same as restart() above. No-ops for
        any scenario not in run_recorder.RECORDED_SCENARIOS (race,
        obstacle_course, agility_course) — see RunRecorder.start().

        `team_id` deliberately isn't taken from the client by default —
        each competition VM is provisioned for one team, so RUGIAR_TEAM_ID
        (set once in that VM's environment, not editable from the web UI
        or the forked repo's tracked files) is what actually identifies
        whose attempt this is. A caller can still override it (e.g. tests)
        by passing team_id explicitly.

        `code_fingerprint` is whatever the caller wants to attach (git
        commit hash, diff hash) identifying the control code producing
        this run — optional, None if the caller doesn't have one handy."""
        self._run_clock_start = time.time()
        return self.run_recorder.start(
            scenario=scenario,
            team_id=team_id or os.getenv("RUGIAR_TEAM_ID", "unknown"),
            policy_name=self.supervisor.active_name,
            policies_dir=REPO_ROOT / "policies",
            code_fingerprint=code_fingerprint,
        )

    def end_run(self, outcome: str, score: Optional[float] = None,
                metrics: Optional[dict] = None) -> Optional[dict]:
        """Closes the current run recording, if any. `outcome` is whatever
        the caller determined happened ('finished' / 'fell' / 'timeout' /
        'aborted') — see run_recorder.stop()'s docstring for why that call
        is the caller's, not this class's or RunRecorder's.

        `score` is normally left for THIS method to compute (via
        scoring.score_run(), see that module for the formula) from
        `metrics`'s distance_m/elapsed_s and the run's own scenario —
        callers (web/app.js) only ever pass metrics, never a score
        directly. An explicit `score` from the caller still wins, e.g. for
        a test that wants to bypass the formula."""
        self._run_clock_start = None
        if score is None and metrics is not None:
            score = score_run(
                self.run_recorder.scenario,
                metrics.get("distance_m"),
                metrics.get("elapsed_s"),
            )
        return self.run_recorder.stop(outcome=outcome, score=score, metrics=metrics)

    @staticmethod
    def _registered_task_names() -> list:
        """Genesis/Isaac task names from legged_gym's own task_registry —
        or an empty list when that import isn't available at all, which is
        the normal case under `.venv-mjlab` (mjlab runs from a separate venv
        with no Genesis and no vendored rsl_rl — see
        docs/mjlab_migration.md R1). An mjlab session's families then come
        entirely from the local policy catalog below, which is backend-
        agnostic (it just reads policies/<name>/meta.json)."""
        try:
            from legged_gym.utils import task_registry
        except ImportError:
            return []
        return list(task_registry.task_classes.keys())

    def _switchable_families(self) -> tuple:
        """(all task names, policies_per_task) — the union of every
        registered legged_gym task and every task some local policy was
        trained for. That union is what makes cross-BACKEND family
        switching work: `Rugiar-G1-Mimic` is an mjlab task and will never
        appear in legged_gym's task_registry, but Javier's checkpoints
        under policies/javier_mjlab_*/ declare it in their meta.json, so
        it shows up as a switchable family from a Genesis session (and,
        symmetrically, the Genesis families show up from an mjlab one).
        The driver decides which script/interpreter that task needs — see
        rugiar_driver.py's _script_for_task()."""
        policies_per_task: dict = {}
        if self.training is not None:
            for name, info in self.training.discover_local_policies().items():
                policies_per_task.setdefault(info["task"], []).append(name)
        tasks = set(self._registered_task_names()) | set(policies_per_task)
        if self.task_name is not None:
            tasks.add(self.task_name)
        return sorted(tasks), policies_per_task

    def list_families(self) -> dict:
        """Every registered task ('family'), and which local policies exist
        for each — what the control web's Family panel needs to render
        itself and know what's actually switchable-to (a task with zero
        local policies can't be switched to, see switch_family()). Unlike
        training_catalog()'s task list, this is NOT filtered to tasks whose
        obs shape matches the currently running one — the whole point here
        is offering tasks with a DIFFERENT shape, that's what a family
        switch is for."""
        tasks, policies_per_task = self._switchable_families()
        return {
            "tasks": tasks,
            "current": self.task_name,
            "policies_per_task": policies_per_task,
        }

    def switch_family(self, task: str) -> None:
        """Requests switching this ENTIRE session to a different registered
        task ('family') — e.g. from 'g1' (walking) to 'g1_target' (standing).
        Unlike request_switch() (swaps the active POLICY within the current
        task's already-built scene), this can't be done in-process: Genesis
        owns global, once-per-process simulator state (see
        legged_gym/control/training.py's module docstring on why training
        itself runs in a subprocess for exactly this reason) — there is no
        safe way to tear down one Genesis scene and build another inside
        this same process. So a family switch is a PROCESS-LEVEL operation:
        this only records intent (same 'sim loop owns the actual work' split
        as restart() above); rugiar_driver.py's main loop, seeing
        family_switch_requested set, self-relaunches a fresh process for the
        new task and exits this one — see that loop's comment for the full
        mechanism. Validates up front (task registered AND has at least one
        local policy to load) so a switch that can't succeed never kills a
        working session for nothing."""
        if self.training is None:
            raise NotImplementedError("no TrainingManager configured for this ControlService")
        tasks, policies_per_task = self._switchable_families()
        if task not in tasks:
            raise ValueError(f"unknown task '{task}'")
        if not policies_per_task.get(task):
            raise ValueError(f"no trained local policies for task '{task}' yet")
        self.family_switch_requested = task

    def _require_motion_capable(self) -> None:
        """Shared guard for list_motions()/switch_motion() — reference-motion
        clips are an mjlab-only concept (Genesis has no motion-tracking
        command term at all today), so both methods must fail cleanly with
        NotImplementedError rather than glob a directory of clips nobody's
        session can ever use, or (worse) let an unhandled AttributeError
        surface as an opaque 500 through ControlServer._dispatch()."""
        if getattr(self.adapter, "backend_name", None) != "mjlab":
            raise NotImplementedError(
                f"{type(self.adapter).__name__} does not support reference-motion clips "
                f"(mjlab-only concept)")

    def list_motions(self) -> dict:
        """Every mjlab reference-motion clip on disk under MOTION_DIR, plus
        a `has_policy` flag for whether at least one local policy trained
        for THIS session's task targets that specific clip.

        Precedence for the match: a policy's meta.json `motion_file` field
        (written by TrainingManager.finalize_policy() at the end of any job
        launched with --motion_file — an EXACT path match, no guessing) wins
        whenever it's present. Only policies with no such field (trained
        before this was recorded) fall back to the OLD heuristic — a policy
        folder name containing the clip's filename stem (e.g.
        'javier_mjlab_dance1_subject2' <-> 'dance1_subject2.npz'). That
        heuristic is now legacy-only: it's not a guarantee, deliberately
        biased toward false positives (a clip wrongly marked "has a policy"
        is harmless; wrongly marked "no policy" would nudge someone into
        training a needless duplicate), and superseded by the exact field
        for every policy trained through this UI from here on (see
        HANDOFF_mimic_motion_library_ux.md's Item 2 follow-up, now closed).
        The Motion panel must NOT disable clips with no match either way
        (unlike list_families()'s policies_per_task, which the web UI DOES
        use to disable family rows) — previewing a policy-less clip's
        reference-motion ghost against whatever's already active (even
        'damping') is exactly the point, see HANDOFF Item 2; this flag is
        purely an informational badge.

        Raises NotImplementedError on a backend with no motion-clip concept
        (e.g. Genesis) — see _require_motion_capable(). The clip/has_policy
        computation itself lives in the module-level motion_clip_rows() —
        see its docstring for why (rugiar's CLI calls it directly, with no
        live session)."""
        self._require_motion_capable()
        discovered = self.training.discover_local_policies() if self.training is not None else {}
        result = motion_clip_rows(discovered, self.task_name)
        return {"clips": result, "current": self.motion_file}

    def switch_motion(self, path: str) -> None:
        """Requests relaunching this session against a different reference-
        motion clip — same "record intent, sim loop owns the actual work"
        split as switch_family() (mjlab can't rebuild its motion command
        term without a fresh env — see rugiar_driver_mjlab.py's build_env()
        docstring). Deliberately does NOT require a matching local policy to
        exist first — previewing a clip's reference-motion ghost with
        whatever policy happens to be active (including 'damping', see S2)
        is the whole point, item 2 of HANDOFF_mimic_motion_library_ux.md.
        Validates only that `path` resolves to a real clip actually inside
        MOTION_DIR, up front, so this RPC can't be used to read/relaunch
        against an arbitrary file on disk, and so a switch that can't
        succeed never kills a working session for nothing (same "validate
        up front" shape as switch_family())."""
        self._require_motion_capable()
        candidate = Path(path)
        resolved = candidate if candidate.is_absolute() else REPO_ROOT / candidate
        try:
            resolved = resolved.resolve()
            resolved.relative_to(MOTION_DIR.resolve())
        except ValueError:
            raise ValueError(f"'{path}' is not a known reference-motion clip under {MOTION_DIR}")
        if not resolved.is_file():
            raise ValueError(f"reference-motion clip not found: {resolved}")
        self.motion_switch_requested = str(resolved.relative_to(REPO_ROOT))

    def set_episode_timeout(self, seconds: Optional[float] = None) -> None:
        """Configures/disables legged_robot.py's own timer-based episode
        reset — see SimAdapter.set_episode_timeout's docstring. None (the
        default from adapter construction) means the robot only ever resets
        via an explicit restart() or a real fall/contact-force trip. Raises
        if the current adapter doesn't support it (e.g. RealAdapter has no
        episode-timeout concept)."""
        fn = getattr(self.adapter, "set_episode_timeout", None)
        if fn is None:
            raise NotImplementedError(f"{type(self.adapter).__name__} does not support set_episode_timeout")
        fn(seconds)

    def set_operator_speed_limit(self, fraction: float) -> None:
        """Caps every set_command() call this session to `fraction` of the
        trained command envelope — see SimAdapter.set_operator_speed_limit's
        docstring for the full "why" (server-side, one enforced limit
        shared by every client: the web UI, examples/joystick_controller.py,
        and eventually other robots/clients on their own token-gated
        connections, instead of each reimplementing its own cap). 1.0 (no
        extra cap beyond the trained envelope) is the default, matching
        this repo's own — and upstream unitree_rl_gym's — community-standard
        command range. Values above 1.0 are allowed (up to
        adapter.OPERATOR_SPEED_LIMIT_MAX) for deliberate out-of-distribution
        experimentation in sim — the web UI shows an explicit warning past
        1.0 rather than silently allowing it. Raises if the current adapter
        doesn't support it — RealAdapter does not, on purpose: asking a
        real, physical robot to exceed its trained envelope is a separate,
        more deliberate decision this method does not make for you."""
        fn = getattr(self.adapter, "set_operator_speed_limit", None)
        if fn is None:
            raise NotImplementedError(f"{type(self.adapter).__name__} does not support set_operator_speed_limit")
        fn(fraction)

    def set_walk_target(self, x: float, y: float, magnitude: float = 1.0) -> dict:
        """Antagonist walk family: walk to (x, y) m in the robot's current
        heading frame (pulled back to the figure's outer edge) at magnitude x top speed.
        For an MCP, a vision process or a click on the floor."""
        fn = getattr(self.adapter, "set_walk_target", None)
        if fn is None:
            raise NotImplementedError("this task has no walk target (it is not an antagonist walk policy)")
        fn(float(x), float(y), float(magnitude))
        return {"ok": True}

    def set_sticks(self, left: list, right: list) -> dict:
        """Antagonist family: two sticks, one per hand. Each is [x, y] in
        -1..1 (x ahead, y left) and places that hand's point in the banded
        ellipse around the robot; [0, 0] = released, that hand has no order."""
        fn = getattr(self.adapter, "set_sticks", None)
        if fn is None:
            raise NotImplementedError("this task has no hand targets (it is not an antagonist policy)")
        self._hand_on_controls(*left, *right)
        fn(left, right)
        return {"ok": True}

    def set_stick_zone(self, zone: str) -> dict:
        """Antagonist family: the band set_sticks places the points in: "far" (blue,
        walk there), "reach" (green, point with the hands) or "all"."""
        fn = getattr(self.adapter, "set_stick_zone", None)
        if fn is None:
            raise NotImplementedError("this task has no hand targets (it is not an antagonist policy)")
        fn(zone)
        return {"ok": True}

    def set_random_points(self, on: bool, z_max: Optional[float] = None, near_hands: bool = False,
                          z_min: Optional[float] = None, reach_only: bool = False, far_only: bool = False) -> dict:
        """Antagonist family: random points in the cylinder over the figure, one after the
        other (the next once both hands reached theirs, or after a timeout): the scene the
        point_volume stage trains on. Status: walk_target.random (counts, times)."""
        fn = getattr(self.adapter, "set_random_points", None)
        if fn is None:
            raise NotImplementedError("this task has no hand targets (it is not an antagonist policy)")
        fn(bool(on), z_max, bool(near_hands), z_min, bool(reach_only), bool(far_only))
        if not on:
            self._end_training_scene()
        elif hasattr(self.adapter, "set_random_orders"):
            self.adapter.set_random_orders(None)
        return {"ok": True}

    def set_random_orders(self, on: bool, stage: Optional[str] = None, pushes: bool = False) -> dict:
        """Walking lessons: the orders a training draws, played on the live robot one after the
        other (its ranges, its shares, its lengths), so the controls move by themselves. ``stage``:
        whose orders (default: the active policy's); ``pushes``: with its random pushes too.
        Status: controls.orders. Touching the controls ends it."""
        fn = getattr(self.adapter, "set_random_orders", None)
        if fn is None or not hasattr(self.adapter, "controls"):
            raise NotImplementedError(f"{type(self.adapter).__name__} has no controls to move")
        if not on:
            fn(None)
            self._end_training_scene()
            return {"ok": True}
        stage = (self.supervisor.active.stage or "") if stage is None else stage
        cfg = self._stage_cfg(self.task_name, stage)
        if hasattr(self.adapter, "set_random_points"):
            self.adapter.set_random_points(False)
        fn(next(iter(cfg.commands.values())), stage, cfg.events.get("push_robot") if pushes else None)
        return {"ok": True}

    def _end_training_scene(self) -> None:
        if self._scene is not None and self._scene.get("kind") != "investigation":
            self._scene = None  # its stimulus was taken away: nothing plays any more

    def _hand_on_controls(self, *values) -> None:
        """A person moved a control: the random orders let go of it, and the scene ends (the adapter
        drops its own random points and tutor)."""
        if not any(values):
            return
        if (getattr(self.adapter, "controls", None) or {}).get("orders"):
            self.adapter.set_random_orders(None)
        self._end_training_scene()

    def _drop_stimuli(self) -> None:
        """E-STOP or a fall: whatever was acting on the robot lets go of it at once, so the damping
        the safety governor forces is all it gets."""
        self._scene = None
        self.lab.stop_all()
        fn = getattr(self.adapter, "release_stimuli", None)
        if fn is not None:
            fn()
        elif hasattr(self.adapter, "set_random_orders"):
            self.adapter.set_random_orders(None)

    def _stage_cfg(self, task: str, stage: str):
        cache = self.__dict__.setdefault("_stage_cfgs", {})
        if (task, stage) not in cache:
            from mjlab_tasks import stage_env_cfg
            cache[(task, stage)] = stage_env_cfg(task, stage)
        return cache[(task, stage)]

    def set_tutor_view(self, on: bool, period_s: float = 1.5, hold_s: float = 1.0) -> dict:
        """Antagonist family: the expert tutor (point_correct.py) on the live robot, as it trains: at the
        end of each random-point order, arrows to where the fingertip magnets take the fingertips, a
        hold_s pause, then period_s of magnets, squat and harness. The tutor chapter's WATCH turns it on."""
        fn = getattr(self.adapter, "set_tutor_view", None)
        if fn is None:
            raise NotImplementedError("this task has no hand targets (it is not an antagonist policy)")
        fn(bool(on), float(period_s), float(hold_s))
        return {"ok": True}

    def set_order_fit(self, a: Optional[float] = None, b: Optional[float] = None, hold: Optional[float] = None) -> dict:
        """Antagonist family: length of each random-points order, a + b x d0 + hold seconds
        (d0 = farthest hand to its point when it appears, m): the settling time to show and
        train with. None keeps a value. Status: walk_target.random.fit."""
        fn = getattr(self.adapter, "set_order_fit", None)
        if fn is None:
            raise NotImplementedError("this task has no hand targets (it is not an antagonist policy)")
        fn(a, b, hold)
        return {"ok": True, "fit": self.adapter.order_fit}

    def set_point_height(self, z: float) -> dict:
        """Antagonist family: height above the floor (m) of the hands' points from now on,
        the ones already given included. For the gamepad's L/R buttons, an MCP or a vision
        process that knows how high the object is."""
        fn = getattr(self.adapter, "set_point_height", None)
        if fn is None:
            raise NotImplementedError("this task has no hand targets (it is not an antagonist policy)")
        fn(float(z))
        return {"ok": True}

    def set_hand_point(self, hand: str, x: Optional[float] = None, y: float = 0.0, z: Optional[float] = None,
                       size: Optional[float] = None) -> dict:
        """Antagonist family: put a hand's point ("left", "right" or "both") at x ahead,
        y left (m, from the robot's centre now), z m above the floor, and leave it
        there, fixed in the world. x None = take it away. size: radius (m) of the ball
        there, for a point_volume policy (its fingertips make a ring of that size)."""
        fn = getattr(self.adapter, "set_hand_point", None)
        if fn is None:
            raise NotImplementedError("this task has no hand targets (it is not an antagonist policy)")
        fn(hand, x, y, z) if size is None else fn(hand, x, y, z, size)
        return {"ok": True}

    def set_command(self, vx: float, vy: float, yaw: float,
                    height: Optional[float] = None, grip: Optional[list] = None) -> None:
        """Directly commands a target walking velocity (m/s, m/s, rad/s) and,
        on height-capable tasks, a target base height (m), overriding
        whatever domain-randomization command resampling would otherwise
        pick — see SimAdapter/MjlabVelocityAdapter.set_command for the
        clamping and heading_command interaction. Raises if the current
        adapter doesn't support manual commands (e.g. a not-yet-built
        RealAdapter path), or if `height` is given to an adapter whose
        command term has no height channel."""
        set_command_fn = getattr(self.adapter, "set_command", None)
        if set_command_fn is None:
            raise NotImplementedError(f"{type(self.adapter).__name__} does not support set_command")
        supports_height = len(getattr(self.adapter, "command", ())) > 3
        if height is not None and not supports_height:
            raise NotImplementedError(
                f"{type(self.adapter).__name__} does not support a height command"
            )
        if grip is not None and getattr(self.adapter, "grip", None) is None:
            raise NotImplementedError(f"{type(self.adapter).__name__} does not support a grip command")
        self._hand_on_controls(vx, vy, yaw)
        extra = {"grip": grip} if grip is not None else {}
        if supports_height:
            set_command_fn(vx, vy, yaw, height=height, **extra)
        else:
            set_command_fn(vx, vy, yaw, **extra)

    def set_random_events(self, push_robots: bool, auto_commands: bool,
                           push_dir: Optional[str] = None) -> None:
        """Independently toggles random pushes and command auto-resampling
        — see SimAdapter.set_random_events. Turning both off is what lets
        you drive the robot deliberately instead of watching it react to
        the same randomized stressors used during training. push_dir biases
        push direction the same way Create Policy's training-time push_dir
        does (None/'behind'/'front'/'left'/'right') — kept as the same
        vocabulary on purpose, see Simulator.sample_push_vel_xy()."""
        fn = getattr(self.adapter, "set_random_events", None)
        if fn is None:
            raise NotImplementedError(f"{type(self.adapter).__name__} does not support set_random_events")
        fn(push_robots, auto_commands, push_dir)

    def estop(self) -> None:
        """Emergency stop. Trips safety (which forces the damping fallback —
        see SafetyGovernor.tick — every tick from here on, not just once),
        AND calls the adapter's own estop() if it has one. On SimAdapter
        that's just a lifecycle flag; on RealAdapter it's a real, immediate
        zero-torque write over DDS — the one action that must not depend on
        anything in this file working correctly."""
        self.safety.tripped = True
        adapter_estop = getattr(self.adapter, "estop", None)
        if adapter_estop is not None:
            adapter_estop()

    # ---- neuro lab (docs/neuro_lab_plan.md) ----

    def lab_poll(self, since: int = 0) -> dict:
        """New frames since frame `since`; also keeps the lab's recording lease alive."""
        return self.lab.poll(int(since))

    def lab_info(self, name: Optional[str] = None) -> dict:
        return self.lab.info(name or self.supervisor.active_name)

    def lab_weights(self, name: Optional[str] = None) -> Optional[dict]:
        return self.lab.weights(name or self.supervisor.active_name)

    def lab_select_joint(self, joint: Optional[int] = None) -> dict:
        """Show one joint's muscles (or position) as a can on the robot in the 3D view."""
        return self.lab.select_joint(joint)

    def lab_experiment_definition(self, experiment_id: Optional[str] = None) -> dict:
        """The experiment the lab shows: its question, protocol and planned trial schedule."""
        return self.lab.definition(experiment_id)

    def lab_experiment_start(self, **kw) -> dict:
        return self.lab.start_experiment(**kw)

    def lab_experiment_stop(self) -> Optional[dict]:
        return self.lab.stop_experiment()

    def lab_experiment_status(self) -> Optional[dict]:
        return self.lab.experiment_status()

    def lab_experiments(self) -> list:
        from legged_gym.control.neuro_lab import list_experiments
        return list_experiments()

    def lab_run_result(self, experiment_id: str, run_id: str) -> Optional[dict]:
        from legged_gym.control.neuro_lab import load_run_result
        return load_run_result(experiment_id, run_id)

    # ---- the scene: what the Training tab plays (docs/web_architecture_review.md 6.1) ----

    SCENE_METHODS = frozenset({
        "set_random_points", "set_order_fit", "set_hand_point", "set_point_height", "set_sticks",
        "set_stick_zone", "set_command", "set_random_events", "set_episode_timeout", "set_tutor_view",
        "set_random_orders",
    })
    """What an experiment's watch steps may call: stimulus setters only, never a switch or a stop."""

    def scene_status(self) -> Optional[dict]:
        """The scene playing now: {id, kind, title, started}, or None (idle). An investigation's
        scene is its experiment, also when the MCP or a script started it; it ends with it."""
        e = self.lab.experiment
        running = e is not None and e.get("state") == "running"
        sc = self._scene
        if sc is not None and sc.get("kind") == "investigation" and not (running and e.get("id") == sc["id"]):
            self._scene = sc = None
        if sc is None and running:
            return {"id": e.get("id"), "kind": "investigation", "title": e.get("title"), "started": None}
        return dict(sc) if sc is not None else None

    def _tell_policy_stage(self) -> None:
        """How the sticks and the points are sent depends on the policy driving. Every tick, and before
        a scene: a robot stopped since its server started, or since a switch, has had no tick to know."""
        if hasattr(self.adapter, "set_policy_stage"):
            self.adapter.set_policy_stage(self.supervisor.active.stage)

    def _experiment(self, experiment_id: str) -> dict:
        for exp in self.lab_experiments():
            if exp.get("id") == experiment_id:
                return exp
        raise ValueError(f"no experiment '{experiment_id}'")

    def _run_scene_steps(self, steps: list) -> None:
        for st in steps:
            method = st.get("method")
            if method not in self.SCENE_METHODS:
                raise ValueError(f"a scene may not call '{method}' (allowed: {sorted(self.SCENE_METHODS)})")
            getattr(self, method)(**(st.get("params") or {}))

    def start_scene(self, experiment_id: str) -> Optional[dict]:
        """Play a training's scene (its experiment.json watch.start steps) or run an
        investigation's protocol. Whatever played before is stopped first."""
        exp = self._experiment(experiment_id)
        steps, protocol = (exp.get("watch") or {}).get("start") or [], exp.get("kind") == "investigation"
        if not protocol and not steps:
            raise ValueError(f"'{experiment_id}' has no scene to play yet (no watch.start)")
        if not protocol and exp.get("family") and exp["family"] != self.task_name:
            raise ValueError(f"this training is for {exp['family']}, the robot runs {self.task_name}")
        self.stop_scene()
        self._tell_policy_stage()
        was_paused = self.paused
        self.resume()  # WATCH on a stopped robot plays
        fit = getattr(self.adapter, "order_fit", None)
        try:
            if protocol:
                self.lab.start_experiment(experiment_id=experiment_id)
            else:
                self._run_scene_steps(steps)
        except Exception:  # half a scene is no scene: all of it off, the robot as it was
            self._scene_fit = fit
            self.stop_scene()
            self.paused = was_paused
            raise
        self._scene_fit = fit
        self._scene = {"id": experiment_id, "kind": exp.get("kind") or "training",
                       "title": exp.get("title"), "started": time.time()}
        return self.scene_status()

    def stop_scene(self) -> dict:
        """Back to idle, whatever was playing: the scene's watch.stop steps, or the investigation
        stopped; and the random points and the tutor off, also when no scene had started them."""
        sc = self.scene_status()
        self._scene = None
        if sc is not None:
            if sc["kind"] == "investigation":
                self.lab.stop_experiment()
            else:
                try:
                    steps = (self._experiment(sc["id"]).get("watch") or {}).get("stop") or []
                except ValueError:
                    steps = []
                self._run_scene_steps(steps)
        if hasattr(self.adapter, "set_random_points"):
            self.adapter.set_random_points(False)
        if hasattr(self.adapter, "set_random_orders"):
            self.adapter.set_random_orders(None)
        fit, self._scene_fit = self._scene_fit, None
        if fit:
            self.adapter.set_order_fit(**fit)  # the lesson's order lengths do not follow into Operation
        return {"ok": True, "scene": None}

    # ---- a training's background run (TRAIN) and the policy catalogue (local / published) ----

    def training_rewards(self, experiment_id: str) -> dict:
        """What a training pays and charges for: the reward terms and weights of the stage it
        trains (not of the one the robot is in now), and whether its recipe takes other weights.
        "orders": what it asks of the robot, in lines (training_orders)."""
        from legged_gym.control.neuro_lab import NeuroLab
        exp = self._experiment(experiment_id)
        cache = self.__dict__.setdefault("_training_rewards", {})
        family, stage = exp.get("family"), (exp.get("stages") or [""])[0]
        if (family, stage) not in cache:
            from legged_gym.control.training_orders import describe
            cfg = self._stage_cfg(family, stage)
            cache[(family, stage)] = (NeuroLab.describe_rewards(cfg.rewards.items()), describe(cfg))
        recipe, (terms, orders) = exp.get("train") or {}, cache[(family, stage)]
        return {"experiment": experiment_id, "stage": stage, "terms": terms, "orders": orders, "recipe": bool(recipe),
                "editable": any("{rewards}" in str(a) for a in recipe.get("argv") or [])}

    def start_experiment_training(self, experiment_id: str, base: Optional[str] = None,
                                  rewards: Optional[dict] = None) -> dict:
        """Launch the training experiment's own recipe (experiment.json "train") in the
        background, on the policy ``base`` (the one driving without it): its result is a new
        policy, child of that one (policy_lineage). ``rewards``: weights that differ from the
        stage's own, {term: weight}, 0 = without it (training_rewards lists them)."""
        from legged_gym.control import experiment_training
        exp = self._experiment(experiment_id)
        if exp.get("kind") != "training":
            raise ValueError(f"'{experiment_id}' is not a training")
        if rewards:
            unknown = set(rewards) - {t["name"] for t in self.training_rewards(experiment_id)["terms"]}
            if unknown:
                raise ValueError(f"no reward term {', '.join(sorted(unknown))} in this training")
        return experiment_training.start(experiment_id, exp.get("train"), family=exp.get("family"), rewards=rewards,
                                         base=base or self.supervisor.active_name)

    def stop_experiment_training(self, experiment_id: str) -> dict:
        from legged_gym.control import experiment_training
        return experiment_training.stop(experiment_id)

    def experiment_training_status(self, experiment_id: Optional[str] = None) -> dict:
        """Every experiment's background training ({id: {pid, running, started, log, note}}), or
        one's, with the last lines of its log."""
        from legged_gym.control import experiment_training
        if experiment_id is None:
            return experiment_training.status()
        return {**experiment_training.status(experiment_id), "tail": experiment_training.tail(experiment_id)}

    def policy_lineage(self, task: Optional[str] = None) -> list:
        """The tree of one family's policies, this session's without ``task`` (policy_lineage.py):
        parents, merges, lessons. One tree per family: policies of a family share sensors and
        outputs, so they can be trained alike and mixed; between families they cannot."""
        from legged_gym.control import policy_lineage
        return policy_lineage.lineage(task=task or self.task_name)

    def publish_policy(self, name: str, on: bool = True) -> dict:
        """Publish a policy to the repository (manifest + git index) or take it back to local."""
        from legged_gym.control import policy_catalog
        return policy_catalog.publish(name, bool(on))

    def hello(self) -> dict:
        """Everything a page needs to paint once, in one reply: status (with the scene), the
        experiments of the Training combo, and which server process answers (a page that lost its
        connection starts over only if it is another one)."""
        return {"status": self.status(), "experiments": self.lab_experiments(), "server": SERVER_ID}

    # ---- the per-tick driving loop ----

    def tick(self, obs: torch.Tensor) -> Optional[torch.Tensor]:
        """One control step. Returns None if paused (caller should hold
        position / not call adapter.send_action this tick).

        Note: while safety.tripped, this still returns an action — but
        safety.tick() below has already forced the supervisor onto the
        damping (zero-action) skill and refuses to confirm any other
        pending switch, so "still returns an action" means "returns the
        harmless hold-position action," not "keeps running whatever policy
        was active when it tripped." estop()/a NaN/a fall are read this way
        on purpose: freezing entirely (returning None) would leave real
        motors holding their last commanded torque, which is not obviously
        safer than a controlled, zero-target hold."""
        if self.paused:
            return None
        self._tell_policy_stage()

        state = self.adapter.get_state()
        state = self.safety.tick(state)
        if self.safety.tripped and not self._let_go:
            self._drop_stimuli()
        self._let_go = self.safety.tripped
        self._update_odometry(state)

        if not self.safety.tripped and self.selector is not None:
            proposed = self.selector.propose(state)
            if proposed is not None and proposed != self.supervisor.active_name:
                self.supervisor.request_switch(proposed)
                # Autonomous proposals still go through the SAME safety gate
                # as a human's request — being self-driven doesn't grant a
                # shortcut. safety.tick() above already tried to confirm any
                # pending switch this tick if it judged the moment safe.

        action = self.supervisor.step(obs)
        self.adapter.record(obs, action, state)
        try:
            self.lab.on_tick(obs, action, self.supervisor.active_name)
        except Exception as e:  # noqa: BLE001 - the lab is a viewer aid, never the sim loop's problem
            if not getattr(self, "_lab_warned", False):
                self._lab_warned = True
                warnings.warn(f"neuro lab tick failed: {type(e).__name__}: {e}", stacklevel=2)

        if self.run_recorder.active and self._run_clock_start is not None:
            def _vec(t):
                # Same env-0-only, tensor-to-plain-list shape as
                # status()'s _telemetry() helper above — this is the exact
                # same data, just written to trajectory.jsonl instead of
                # returned to the web panel.
                return [float(x) for x in t[0]] if t is not None else None
            self.run_recorder.record_tick(
                t=time.time() - self._run_clock_start,
                pos=_vec(state.base_pos_xy),
                gravity=_vec(state.projected_gravity),
                lin_vel=_vec(state.base_lin_vel),
                ang_vel=_vec(state.base_ang_vel),
                command=_vec(state.commands),
                active_policy=self.supervisor.active_name,
            )

        return action
