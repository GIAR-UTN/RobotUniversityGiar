"""
MjlabAdapter — RobotAdapter over an mjlab (MuJoCo Warp) ManagerBasedRlEnv,
the third backend behind this repo's control engine after SimAdapter
(Genesis/Isaac, adapter.py) and RealAdapter (DDS, deploy_real/).

Phase 5 of docs/mjlab_migration.md. Nothing above this file changes for
mjlab: PolicySupervisor/SafetyGovernor/ControlService/ControlServer are
backend-agnostic by construction (see adapter.py's module docstring), so
"support mjlab" is exactly this file plus a driver script that wires it up
(legged_gym/scripts/rugiar_driver_mjlab.py).

Deliberately NOT implemented here: set_command / set_operator_speed_limit /
set_random_events / set_episode_timeout. Rugiar-G1-Mimic is a *motion
tracking* task — there is no velocity command to issue: the command IS the
reference motion clip loaded at env construction (one clip per policy, see
docs/mjlab_migration.md R8), and mjlab's tracking task has no
push_robots/heading_command/commands.ranges knobs to toggle. Following the
precedent RealAdapter already set for set_operator_speed_limit, these are
simply absent rather than stubbed: ControlService looks them up with
getattr() and raises NotImplementedError when they're missing (see
ControlService.set_command/set_operator_speed_limit), and status() omits
the `command`/`random_events`/`operator_speed_limit`/`episode_timeout_s`
keys entirely, which is what web/app.js reads to gray out the controls
that don't apply to this backend. A no-op stub would silently swallow an
operator's input instead.

This module imports mjlab lazily-by-duck-typing: it never imports mjlab at
all. It only reads `env.scene["robot"].data.*` and calls env.step/reset, so
it stays importable (and unit-testable) from the main .venv, which has no
mjlab installed.
"""
from __future__ import annotations

import math
import os
import random
from typing import Optional

import torch

from .adapter import Lifecycle, RobotState


class MjlabAdapter:
    """RobotAdapter over an mjlab ManagerBasedRlEnv.

    Read by ControlService.status() and surfaced to the web UI — same
    contract as SimAdapter/RealAdapter's own class attributes. `restart`
    is genuinely supported here (env.reset() teleports back to the start
    of the reference motion, exactly like Genesis's), so the Pause &
    Restart panel works unchanged.
    """

    backend_name = "mjlab"
    # RobotState.base_quat is w,x,y,z here (MuJoCo's order), which lets
    # ControlService._telemetry() report the heading (base_yaw).
    base_quat_order = "wxyz"
    # "motion": True gates the web UI's Motion panel — see
    # ControlService.status()'s docstring on capabilities being
    # adapter-declared, not UI-hardcoded, and web/app.js's applyStatus(),
    # which follows the same "absent key means unsupported" convention the
    # Command/Stimuli panels already use for 'command'/'random_events' in
    # status() itself. SimAdapter's capabilities has no 'motion' key at all
    # — Genesis has no reference-motion command term to switch.
    capabilities = {"restart": True, "motion": True}

    #: Which observation group feeds the policy. mjlab's tracking env
    #: returns a dict ({'actor': [N,154], 'critic': [N,286]}); everything
    #: above this layer expects a single tensor, so this is where the
    #: 154-dim actor group (docs/mjlab_migration.md §2 — the exact vector
    #: Javier's ONNX checkpoints were trained against) gets picked out.
    OBS_GROUP = "actor"

    def __init__(self, env, robot_name: str = "robot"):
        self.env = env
        self.num_envs = env.num_envs
        self._robot_name = robot_name
        self._lifecycle = Lifecycle.READY
        self._obs: Optional[torch.Tensor] = None
        obs, _ = env.reset()
        self._obs = obs[self.OBS_GROUP]

    # ---- RobotAdapter protocol ----

    def reset(self) -> RobotState:
        obs, _ = self.env.reset()
        self._obs = obs[self.OBS_GROUP]
        self._lifecycle = Lifecycle.READY
        return self.get_state()

    def get_state(self) -> RobotState:
        data = self.env.scene[self._robot_name].data
        return RobotState(
            dof_pos=data.joint_pos,
            dof_vel=data.joint_vel,
            default_dof_pos=data.default_joint_pos,
            # mjlab/MuJoCo quaternions are wxyz (same convention as this
            # repo's mjlab motion .npz files, docs/mjlab_migration.md §3).
            # RobotState documents base_quat as "per backend's own
            # convention" — SafetyGovernor only NaN-checks it, and
            # _telemetry() doesn't surface it, so no conversion is needed
            # or wanted here.
            base_quat=data.root_link_quat_w,
            base_ang_vel=data.root_link_ang_vel_b,
            base_lin_vel=data.root_link_lin_vel_b,
            # Already gravity-in-body-frame, normalized the same way
            # legged_robot.py's own projected_gravity is: upright is
            # ~(0,0,-1), so SafetyGovernor's max_projected_gravity_z fall
            # threshold applies unchanged.
            projected_gravity=data.projected_gravity_b,
            base_height=data.root_link_pos_w[:, 2],
            base_pos_xy=data.root_link_pos_w[:, :2],
            # No velocity command exists on a tracking task (see this
            # module's docstring) — a zero triple keeps RobotState's shape
            # contract for any consumer that reads it positionally, and
            # ControlService only surfaces status()['command'] when the
            # ADAPTER has a `command` property, which this one does not.
            commands=torch.zeros(self.num_envs, 3, device=data.joint_pos.device),
            action_scale=self._action_scale(),
            lifecycle=self._lifecycle,
        )

    def send_action(self, action: torch.Tensor) -> RobotState:
        self._lifecycle = Lifecycle.ACTIVE
        obs, _, _, _, _ = self.env.step(action.detach())
        self._obs = obs[self.OBS_GROUP]
        return self.get_state()

    def record(self, obs: torch.Tensor, action: torch.Tensor, state: RobotState) -> None:
        pass

    # ---- backend-specific extras (not part of RobotAdapter) ----

    def get_observations(self) -> torch.Tensor:
        """Same "not part of the protocol, ask the adapter directly" shape
        as SimAdapter.get_observations() — see its docstring. Returns the
        actor group only (see OBS_GROUP)."""
        if self._obs is None:
            self._obs = self.env.get_observations()[self.OBS_GROUP]
        return self._obs

    def get_camera_frame(self):
        """No robot-POV camera is built for the mjlab tracking task — same
        contract as SimAdapter.get_camera_frame() on a task without one:
        None means "nothing to stream this tick", not an error."""
        return None

    def get_depth_frame(self):
        """No robot-POV depth camera is built for the mjlab tracking task — same
        contract as get_camera_frame() above."""
        return None

    def _action_scale(self) -> float:
        """mjlab's G1 action scale is PER-JOINT-GROUP (a dict in
        JointPositionActionCfg.scale, ~0.075 to 0.548 — see
        docs/mjlab_migration.md §6), not the single flat float this repo's
        Genesis configs use, so `ActionTerm.scale` is a
        (num_envs, num_actions) tensor here. RobotState.action_scale is a
        single float by contract, and its only consumers are display/
        telemetry-adjacent, so this reports the mean. It is NOT used to
        compute any target: mjlab's own ActionTerm applies the real
        per-joint tensor inside env.step()."""
        term = self.env.action_manager.get_term(self.env.action_manager.active_terms[0])
        scale = getattr(term, "scale", None)
        if scale is None:  # antagonist muscles: no linear scale; report the mean half-range
            scale = getattr(term, "half_range", 1.0)
        if isinstance(scale, torch.Tensor):
            return float(scale.mean())
        return float(scale)

    def before_step(self) -> None:
        """Hook for a caller that steps the env ITSELF instead of going
        through send_action() (e.g. rugiar_driver_mjlab.py's
        ViserPlayViewer, which owns env.step()). It must be called once per
        tick, before that step. Here it only samples the live rewards;
        MjlabVelocityAdapter pins its manual command in it."""
        self._reward_tick()

    # ---- random orders: what a walking lesson feeds the robot, played live ----
    _orders: dict | None = None

    def set_random_orders(self, cfg=None, stage: str = "", push=None) -> None:
        """Play the orders a training draws, one after another: ``cfg`` is that training's command
        config (its ranges, shares and lengths), ``push`` its push event or None. The controls
        move by themselves; a person taking them ends it (ControlService). cfg None = stop."""
        if cfg is None:
            if self._orders is not None:
                self._orders = None
                self._release_controls()
            return
        self._orders = {"cfg": cfg, "stage": stage, "push": push, "n": 0, "t": 0.0, "len": 0.0,
                        "pushes": 0, "next_push": random.uniform(*push.interval_range_s) if push else None,
                        "push_xy": None, "push_t": None}

    def _orders_tick(self) -> None:
        o = self._orders
        if o is None:
            return
        dt = float(self.env.step_dt)
        o["t"] += dt
        if o["n"] == 0 or o["t"] >= o["len"]:
            o.update(n=o["n"] + 1, t=0.0, len=random.uniform(*o["cfg"].resampling_time_range))
            self._draw_order(o["cfg"])
        if o["push"] is None:
            return
        o["next_push"] -= dt
        if o["push_t"] is not None:
            o["push_t"] += dt
        if o["next_push"] <= 0.0:
            robot = self.env.scene[self._robot_name]
            from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat
            # read from qvel: the derived root velocity only changes at the next forward
            adr = robot.data.indexing.free_joint_v_adr[:3]
            before = robot.data.data.qvel[0, adr].clone()
            # ramp_steps grows the pushes along a run; the live robot gets them at full strength
            params = {**o["push"].params, **({"ramp_steps": 0} if "ramp_steps" in o["push"].params else {})}
            o["push"].func(self.env, torch.arange(self.num_envs, device=self.env.device), **params)
            dv = quat_apply_inverse(yaw_quat(robot.data.root_link_quat_w[:1]),
                                    (robot.data.data.qvel[0, adr] - before).unsqueeze(0))[0]
            o.update(pushes=o["pushes"] + 1, next_push=random.uniform(*o["push"].interval_range_s), push_t=0.0,
                     push_xy=[round(float(dv[0]), 2), round(float(dv[1]), 2)])

    def _orders_status(self) -> dict | None:
        o = self._orders
        if o is None:
            return None
        return {"stage": o["stage"], "n": o["n"], "elapsed_s": round(o["t"], 1), "order_s": round(o["len"], 1),
                "pushes": o["pushes"], "push_xy": o["push_xy"],
                "push_s": None if o["push_t"] is None else round(o["push_t"], 1)}

    LIVE_BIN_STEPS = 5
    """Live rewards: one bin = the mean of this many control steps (0.1 s at 50 Hz)."""
    LIVE_BINS_KEPT = 20
    """Bins sent with every status (2 s): the web merges them by index, so a slow push loses none."""

    def _reward_tick(self) -> None:
        """Live rewards of the robot in the web (José, 2026-12-09: the same curves as a training's,
        for the case running now): env 0's last step reward per term (weighted, per second, as the
        RewardManager computes it), averaged into bins of LIVE_BIN_STEPS steps."""
        rm = getattr(self.env, "reward_manager", None)
        if rm is None or not hasattr(rm, "get_active_iterable_terms"):
            return
        if not hasattr(self, "_rw"):
            from collections import deque
            self._rw = {"acc": {}, "n": 0, "i": 0, "bins": deque(maxlen=self.LIVE_BINS_KEPT), "ep": 0}
        rw = self._rw
        try:
            terms = rm.get_active_iterable_terms(0)
        except Exception:  # noqa: BLE001 - a viewer aid, never the sim loop's problem
            return
        for name, vals in terms:
            rw["acc"][name] = rw["acc"].get(name, 0.0) + float(vals[0])
        rw["n"] += 1
        step = int(self.env.episode_length_buf[0])
        if step < rw["ep"]:
            rw["reset"] = True
        rw["ep"] = step
        if rw["n"] >= self.LIVE_BIN_STEPS:
            mean = {k: round(v / rw["n"], 5) for k, v in rw["acc"].items()}
            rw["i"] += 1
            b = {"i": rw["i"], "episode_s": round(step * self.env.step_dt, 2), "total": round(sum(mean.values()), 5),
                 "terms": mean, "reset": rw.pop("reset", False), "order": self._live_order()}
            rw["bins"].append(b)
            rw["acc"], rw["n"] = {}, 0

    def _live_order(self):
        """An id of the order being followed, so the web marks where each one starts (None: no such notion)."""
        return None

    @property
    def live_rewards(self) -> Optional[dict]:
        rw = getattr(self, "_rw", None)
        if rw is None:
            return None
        return {"dt_s": round(self.LIVE_BIN_STEPS * float(self.env.step_dt), 3), "bins": list(rw["bins"])}

    def fault(self) -> None:
        self._lifecycle = Lifecycle.FAULT

    def estop(self) -> None:
        """Same as SimAdapter.estop(): there are no motors to cut power to
        in simulation, so the meaningful action is flagging FAULT and
        letting SafetyGovernor force the damping skill."""
        self.fault()


class MjlabVelocityAdapter(MjlabAdapter):
    """MjlabAdapter for an mjlab VELOCITY task (e.g. Rugiar-G1Edu-Velocity):
    the same env plumbing, plus the manual velocity command that a tracking
    task doesn't have.

    This is a separate class, not a flag on MjlabAdapter, because
    ControlService detects command support with hasattr(adapter, "command")
    (see ControlService.status()). A property that exists but raises would
    still pass that check, and the web UI would show a Command panel that
    can't work.

    How the manual command works: mjlab's UniformVelocityCommand resamples
    `vel_command_b` whenever its `time_left` runs out. It also rewrites the
    command for heading, standing and world-frame envs in
    _update_command(). Before every step this adapter pins the command:
    time_left is pushed far into the future, those three per-env flags are
    cleared, and vel_command_b is written. Only then does env.step() run.
    The observation that step returns therefore already carries the
    operator's command, with no one-tick lag and no random resample in
    between.

    Clamping follows SimAdapter.set_command: the trained `ranges` times
    operator_speed_limit (OPERATOR_SPEED_LIMIT_MAX bounds it).
    """

    capabilities = {"restart": True}
    COMMAND_TERM = "twist"

    def __init__(self, env, robot_name: str = "robot", operator_speed_limit: float = 1.0):
        super().__init__(env, robot_name)
        self._manual_command = (0.0, 0.0, 0.0)
        self._operator_speed_limit = 1.0
        term = self._term()
        # A height-capable command term (UniformVelocityHeightCommand) adds a
        # fourth `height_command` channel. Keep None for plain velocity tasks
        # so `command` stays the 3-tuple everything above this layer expects.
        self._manual_height = (
            float(term.cfg.default_height) if hasattr(term, "height_command") else None
        )
        self.set_operator_speed_limit(operator_speed_limit)
        # A grip-capable term (UniformVelocityHeightGripCommand, the
        # Rugiar-G1Edu-Hands task) adds per-hand closure, 0 open .. 1 closed.
        # None elsewhere, so nothing above this layer sees a grip it can't use.
        self._manual_grip = [0.0, 0.0] if hasattr(term, "grip_command") else None
        self._pin_command()

    def _term(self):
        return self.env.command_manager.get_term(self.COMMAND_TERM)

    def _pin_command(self) -> None:
        term = self._term()
        term.time_left[:] = 1.0e9
        if hasattr(term, "height_time_left"):  # height-only resample timer (v4)
            term.height_time_left[:] = 1.0e9
        for flag in ("is_heading_env", "is_standing_env", "is_world_env", "is_forward_env"):
            buf = getattr(term, flag, None)
            if buf is not None:
                buf[:] = False
        vx, vy, yaw = self._manual_command
        term.vel_command_b[:, 0] = vx
        term.vel_command_b[:, 1] = vy
        term.vel_command_b[:, 2] = yaw
        if self._manual_height is not None:
            term.height_command[:] = self._manual_height
        if self._manual_grip is not None:
            term.grip_command[:, 0] = self._manual_grip[0]
            term.grip_command[:, 1] = self._manual_grip[1]

    def _clamp_command(self, vx: float, vy: float, yaw: float) -> tuple:
        ranges = self._term().cfg.ranges
        limit = self._operator_speed_limit
        vx = max(min(vx, ranges.lin_vel_x[1] * limit), ranges.lin_vel_x[0] * limit)
        vy = max(min(vy, ranges.lin_vel_y[1] * limit), ranges.lin_vel_y[0] * limit)
        yaw = max(min(yaw, ranges.ang_vel_z[1] * limit), ranges.ang_vel_z[0] * limit)
        return (float(vx), float(vy), float(yaw))

    def _clamp_height(self, height: float) -> float:
        lo, hi = self._term().cfg.height_range
        return float(max(min(height, hi), lo))

    # ---- command surface (same names/semantics as SimAdapter) ----

    def set_command(self, vx: float, vy: float, yaw: float,
                    height: float | None = None, grip=None) -> None:
        self._manual_command = self._clamp_command(vx, vy, yaw)
        if grip is not None:
            if self._manual_grip is None:
                raise NotImplementedError(
                    f"{type(self).__name__}'s command term has no grip channel"
                )
            lo, hi = self._term().cfg.grip_range
            self._manual_grip = [float(max(min(float(g), hi), lo)) for g in grip][:2]
        if height is not None:
            if self._manual_height is None:
                raise NotImplementedError(
                    f"{type(self).__name__}'s command term has no height channel"
                )
            self._manual_height = self._clamp_height(height)
        self._pin_command()

    def set_operator_speed_limit(self, fraction: float) -> None:
        from .adapter import OPERATOR_SPEED_LIMIT_MAX
        if not (0.0 < fraction <= OPERATOR_SPEED_LIMIT_MAX):
            raise ValueError(f"operator_speed_limit must be in (0, {OPERATOR_SPEED_LIMIT_MAX}], got {fraction}")
        self._operator_speed_limit = float(fraction)
        self._manual_command = self._clamp_command(*self._manual_command)

    @property
    def operator_speed_limit(self) -> float:
        return self._operator_speed_limit

    @property
    def grip(self):
        """[left, right] hand closure command, or None without a grip channel."""
        return None if self._manual_grip is None else list(self._manual_grip)

    @property
    def command(self) -> tuple:
        if self._manual_height is None:
            return self._manual_command
        return (*self._manual_command, self._manual_height)

    # ---- RobotAdapter overrides: keep the command pinned ----

    def reset(self):
        state = super().reset()
        self._pin_command()
        return state

    def before_step(self) -> None:
        self._orders_tick()
        self._pin_command()
        self._reward_tick()

    # ---- random orders (MjlabAdapter.set_random_orders) ----

    def _draw_order(self, cfg) -> None:
        """One order, drawn by the trainer's own sampler, with that training's config."""
        term, mine = self._term(), self._term().cfg
        term.cfg = cfg
        try:
            term._resample_command(torch.arange(self.num_envs, device=self.env.device))
        finally:
            term.cfg = mine
        still = bool(term.is_standing_env[0])
        self._manual_command = self._clamp_command(*([0.0] * 3 if still else term.vel_command_b[0].tolist()))
        if self._manual_height is not None:
            self._manual_height = self._clamp_height(float(term.height_command[0]))
        if self._manual_grip is not None:
            self._manual_grip = [float(g) for g in term.grip_command[0]]

    def _release_controls(self) -> None:
        self._manual_command = (0.0, 0.0, 0.0)
        if self._manual_height is not None:
            self._manual_height = float(self._term().cfg.default_height)
        if self._manual_grip is not None:
            self._manual_grip = [0.0, 0.0]
        self._pin_command()

    @property
    def controls(self) -> dict:
        """The two sticks as they are held now ([ahead, left], -1..1 each), for the web's drawing."""
        r, (vx, vy, yaw) = self._term().cfg.ranges, self._manual_command
        part = lambda v, lim: round(v / max(abs(lim[0] if v < 0 else lim[1]), 1e-6), 3)  # noqa: E731
        return {"sticks": [[part(vx, r.lin_vel_x), part(vy, r.lin_vel_y)], [0.0, part(yaw, r.ang_vel_z)]],
                "labels": ["walk", "turn"],
                "values": [f"{vx:+.2f} m/s ahead, {vy:+.2f} m/s left", f"{yaw:+.2f} rad/s"],
                "height": self._manual_height, "grip": self.grip, "orders": self._orders_status()}

    def send_action(self, action: torch.Tensor):
        self._pin_command()
        return super().send_action(action)

    def get_state(self):
        state = super().get_state()
        vx, vy, yaw = self._manual_command
        if self._manual_height is None:
            state.commands[:, 0] = vx
            state.commands[:, 1] = vy
            state.commands[:, 2] = yaw
        else:
            # The web UI/telemetry/recorder treat commands as one flat vector;
            # a height-capable task gets the fourth slot instead of dropping
            # the height on the floor.
            commands = torch.zeros(
                self.num_envs, 4, device=state.commands.device, dtype=state.commands.dtype
            )
            commands[:, 0] = vx
            commands[:, 1] = vy
            commands[:, 2] = yaw
            commands[:, 3] = self._manual_height
            state.commands = commands
        return state


class MjlabWalkTargetAdapter(MjlabAdapter):
    """Adapter for the antagonist family's walking policy
    (Rugiar-G1Edu-Antagonist, HandTargetCommandCfg.walk_axis): the
    command is one POINT per hand (x, y on the floor, heading frame) plus a
    magnitude = speed. Points live in the banded ellipse around the robot
    (mjlab_tasks/antagonist/reach_zones.py). walk_v0/v1
    walk there without turning; walk_two turns the angle between the two
    points; walk_far turns to face the point and walks there forwards.

    Three ways to drive it, all through the same ControlService surface:

    * two sticks (set_sticks), one per hand: direction = where, deflection =
      how far, from the figure's inner border to its outer edge; re-placed
      around the robot every tick. A point beyond the reach limit makes the
      robot walk. A point within reach is that hand's position, but today's
      policies only know how to walk, so it is drawn and NOT sent (magnitude
      0 = no order) until a policy is trained for it. Released = no point.
    * a velocity client (set_command: MCP, one joystick): both hands get the
      same point, on the outer edge in that direction, re-placed around the robot
      every tick, and the deflection is the magnitude -- so holding the stick
      walks continuously, like a velocity joystick, and releasing it puts the
      point under the robot (stop). Yaw is ignored.
    * a fixed point (set_walk_target): x, y m in the robot's heading frame
      at that moment, stored in the world, for an MCP or a vision process
      ("go there"). The robot walks to it and stops on it.
    """

    capabilities = {"restart": True, "walk_target": True}
    COMMAND_TERM = "targets"
    BRIDGE_M = 1.0
    """What the sticks send to today's walking policies: the same point in both
    hands, this far away (the distance José approved walk_v1 at), instead of
    the two real ones. See HandTargetCommand.walk_bridge_m. Policies of
    TWO_POINT_STAGES get the two real points instead."""
    TWO_POINT_STAGES = ("walk_two",)
    """Trained on one point per hand: points that differ in angle make the robot
    turn that angle (reach_zones.turn_order). The order is given once, when the
    sticks change, because the turn counts from the heading at that moment."""
    FAR_STAGES = ("walk_far",)
    """Trained on the SAME point in both hands, but driven like the rest: each stick
    places its own hand's point and the policy gets both as they are (José,
    2026-12-07: coinciding is a particular case). A point keeps its direction in the
    world, so the robot turns to it once and goes on that way; the deflection is the speed."""
    POINT_STAGES = ("walk_point", "point_volume")
    """walk_far's successors: the point goes on existing within reach, where each hand
    goes to its own. A point in the green zone stays fixed in the WORLD, like a thing on the floor."""
    POINT_Z = 0.1
    """Height of the points above the floor (m) to start with: the middle of the slice walk_point trains."""
    POINT_Z_RANGE = (0.0, 1.4)
    OBJECT_RADIUS = 0.06
    """point_volume: radius (m) of the ball of magnitude 1 (g1_edu_antagonist_env_cfg.OBJECT_RADIUS)."""
    RANDOM_SIZES = (0.4, 1.0)
    """Random points: each hand's ball is drawn in this range x OBJECT_RADIUS, as in training."""
    RANDOM_TOUCH_M = 0.12
    """Random points: a hand this near its point (m, palm to aim) has reached it."""
    SETTLE_FIT = (1.34, 2.29)
    """Expected settling time of an order, a + b x d (s, d = farthest hand to its point in m when it
    appears): legged_gym/scripts/settle_calib.py's median fit on a
    fingertip-trained policy (pv_40cm_s501 model_1085), 2026-12-10; point_floor gave 1.15 + 2.78 d.
    The web marks it on the live chart: the event length to train with."""
    ORDER_HOLD_S = 1.0
    """Random points (José, 2026-12-09: train and show only the TRANSIENT): each order lasts
    a + b x d0 + hold seconds (SETTLE_FIT plus this short hold), then the next comes, reached
    or not. Tunable live with set_order_fit (the web's three fields next to Random points)."""
    ORDER_FIT_LIMITS = (0.0, 30.0)
    HAND_NEAR_S = 3.0
    """Random points "near the hands" (José, 2026-12-10, the baby run): each point drawn right
    next to its hand, more above than below (HandTargetCommand._bring_to_hands, as in training
    with --hand_near), every order this long, fixed."""
    """set_order_fit: each of a, b (s/m) and hold is clamped to this range."""
    """set_point_height's limits (m). walk_point trains 0-0.2 m so far: higher is untrained, for when it is."""
    NEW_ORDER_RAD = 0.17
    """A stick that moves less than this (10 deg) keeps the order, so a shaky
    thumb does not start the turn again."""

    def __init__(self, env, robot_name: str = "robot", operator_speed_limit: float = 1.0):
        super().__init__(env, robot_name)
        self._stick = (0.0, 0.0)       # set_command's stick, -1..1 per axis
        self._sticks = ((0.0, 0.0), (0.0, 0.0))  # set_sticks: left, right hand
        self._stick_zone = "far"        # the band the sticks move in: "far" | "reach" | "all"
        self._point_z = self.POINT_Z    # set_point_height: height of the sticks' points and of set_hand_point's default
        self._random = None             # set_random_points: the running test, or None
        self._order_fit = (*self.SETTLE_FIT, self.ORDER_HOLD_S)  # set_order_fit: (a, b, hold) of an order's length
        self.hold_request = 0.0         # seconds the view should hold still now (the driver's loop waits them)
        self._volume = False            # point_volume policy: magnitudes are ball sizes
        self._sizes = [1.0, 1.0]        # point_volume: each hand's ball, x OBJECT_RADIUS
        self._mode = "stick"            # "stick" | "sticks" | "point"
        self._operator_speed_limit = float(operator_speed_limit)
        self._ids = torch.arange(self.num_envs, device=env.device)
        self._two_points = self._far = self._point = False
        self._held, self._near_lv = True, None  # walk_point: is the order carried, and its levels
        self._order = None              # the order being carried out: ((angle, has order) per hand)
        self._last_step = 0
        self._pin_command()

    def _term(self):
        return self.env.command_manager.get_term(self.COMMAND_TERM)

    def _max_speed(self):
        return tuple(float(v) for v in self._term().cfg.walk_max_speed)

    def set_policy_stage(self, stage: str) -> None:
        """The active policy's training stage (Policy.stage), told every tick."""
        point = stage in self.POINT_STAGES
        volume = stage == "point_volume"
        kind = (stage in self.TWO_POINT_STAGES, stage in self.FAR_STAGES or point, point)
        if kind != (self._two_points, self._far, self._point) or volume != self._volume:
            (self._two_points, self._far, self._point), self._order, self._volume = kind, None, volume
            cfg = self._term().cfg  # what the policy sees within reach depends on its stage
            cfg.walk_point, cfg.stop_level = point, 0.75 if point else 1.0
            # point_volume: each point is a ball whose size is the magnitude, reached with the fingertips' ring
            cfg.object_radius, cfg.reach_frame = (self.OBJECT_RADIUS, "fingertips") if volume else (0.0, "palm")
            if self._mode == "hands":
                self._mode = "sticks"
            self._pin_command()

    def _pin_command(self) -> None:
        term = self._term()
        term.time_left[:] = 1.0e9
        term.walk_bridge_m = None if self._mode in ("point", "hands") or self._two_points or self._far else self.BRIDGE_M
        step = int(self.env.episode_length_buf[0])
        if step < self._last_step or self._mode in ("point", "hands") or (self._mode == "stick" and not self._far):  # a reset drew its own order
            self._order = None
        self._last_step = step
        if self._mode in ("point", "hands"):
            return
        if self._far:
            self._pin_far(term)
            return
        if self._mode == "sticks":
            self._pin_sticks(term)
            return
        sx, sy = self._stick
        defl = min(1.0, (sx * sx + sy * sy) ** 0.5)
        if defl < 0.05:  # released: no order (targets and magnitude zero) = stay put
            term.set_walk(self._ids, 0.0, 0.0, 0.0)
            return
        term.set_walk(self._ids, *term.figure.point(sx, sy, term.figure.outer), defl * self._operator_speed_limit)

    def _pin_far(self, term) -> None:
        """Give a walk_far policy its points, one per stick. A hand whose stick has
        not moved keeps its point's direction in the world when the other one does."""
        fig, dev = term.figure, self.env.device
        sticks = self._sticks if self._mode == "sticks" else (self._stick, self._stick)
        pts = [fig.from_stick(*s, zone=self._stick_zone) for s in sticks]
        far = [p is not None and fig.zone(*p) == "far" for p in pts]
        sent = [p is not None and (f or self._point) for p, f in zip(pts, far)]
        if not any(sent):  # released, or within reach of a policy that only walks: drawn, not sent
            self._order = None
            for hand, p in enumerate(pts):
                term.set_floor_target(self._ids, hand, *(p or (0.0, 0.0)), 0.0)
            return
        ang = [None if p is None else math.atan2(p[1], p[0]) for p in pts]
        old = self._order or (None, None)
        new = [(a is None) != (o is None) or (a is not None and abs(math.remainder(a - o, 2 * math.pi)) > self.NEW_ORDER_RAD)
               for a, o in zip(ang, old)]
        # The operator's speed limit pulls the point in: for this policy the distance is the speed.
        lv = [0.0 if p is None else 1.0 + (fig.level(*p) - 1.0) * (self._operator_speed_limit if f else 1.0)
              for p, f in zip(pts, far)]
        row = lambda v: torch.tensor([[float(x) for x in v]], device=dev).expand(self.num_envs, 2)  # noqa: E731
        level, mag = row(lv), row(sent)
        # walk_point, all the points within reach: they stay put in the world, so a new place is a new order.
        hold = any(far)
        moved = self._point and (hold != self._held or (not hold and (
            self._near_lv is None or max(abs(a - b) for a, b in zip(lv, self._near_lv)) > 0.03)))
        if any(new) or moved:
            held = term.bearing - term.yaw().unsqueeze(-1)
            angle = torch.where(row(new).bool(), row([a or 0.0 for a in ang]), held)
            term.give_far(self._ids, angle, level, mag, torch.full((self.num_envs,), hold, dtype=torch.bool, device=dev))
            if self._point:
                term.target_w[..., 2] = self._point_z
            term.time_left[:] = 1.0e9
            self._held, self._near_lv = hold, lv
            self._order = tuple(a if n else o for a, o, n in zip(ang, old, new))
        elif hold:
            term.update_sticks(self._ids, level, mag)

    def _pin_two_points(self, term) -> bool:
        """Give the two sticks to a two-point policy; False = no hand has an order."""
        fig = term.figure
        pts = [fig.from_stick(*s, zone=self._stick_zone) for s in self._sticks]
        far = [p is not None and fig.zone(*p) == "far" for p in pts]
        if not any(far):
            self._order = None
            return False
        dev = self.env.device
        level = torch.tensor([[0.0 if p is None else fig.level(*p) for p in pts]], device=dev).expand(self.num_envs, 2)
        mag = torch.tensor([[self._operator_speed_limit if f else 0.0 for f in far]], device=dev).expand(self.num_envs, 2)
        ang = [0.0 if p is None else math.atan2(p[1], p[0]) for p in pts]
        old = self._order
        if old is None or old[1] != far or any(
                f and abs(math.remainder(a - b, 2 * math.pi)) > self.NEW_ORDER_RAD for a, b, f in zip(ang, old[0], far)):
            term.give_sticks(self._ids, torch.tensor([ang], device=dev).expand(self.num_envs, 2), level, mag)
            self._order = (ang, far)
            term.time_left[:] = 1.0e9
        else:
            term.update_sticks(self._ids, level, mag)
        return True

    def _pin_sticks(self, term) -> None:
        if self._two_points and self._pin_two_points(term):
            return
        for hand, (sx, sy) in enumerate(self._sticks):
            p = term.figure.from_stick(sx, sy, zone=self._stick_zone)
            if p is None:
                term.set_floor_target(self._ids, hand, 0.0, 0.0, 0.0)
            else:
                far = term.figure.zone(*p) == "far"
                term.set_floor_target(self._ids, hand, *p, self._operator_speed_limit if far else 0.0)

    # ---- command surface ----

    def set_command(self, vx: float, vy: float, yaw: float, height: float | None = None, grip=None) -> None:
        fwd, back, side = self._max_speed()
        sx = vx / fwd if vx >= 0 else vx / back
        self._stick = (max(-1.0, min(1.0, sx)), max(-1.0, min(1.0, vy / side)))
        if self._mode != "stick" and (abs(vx) > 1e-3 or abs(vy) > 1e-3):
            self._mode = "stick"
        self._pin_command()

    def set_sticks(self, left, right) -> None:
        """One stick per hand, each (x ahead, y left) in -1..1; (0, 0) = released."""
        def stick(v):
            x, y = (float(c) for c in v)
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"stick values must be finite, got {v}")
            return max(-1.0, min(1.0, x)), max(-1.0, min(1.0, y))
        self._sticks = (stick(left), stick(right))
        if any(v for s in self._sticks for v in s):
            self._end_random()  # a hand on the sticks ends the random points
        if self._mode == "hands" and not any(v for s in self._sticks for v in s):
            return  # untouched sticks do not take away the points put by hand
        self._mode = "sticks"
        self._pin_command()

    def set_stick_zone(self, zone: str) -> None:
        """The band the sticks place their points in: "far" (blue: walk there), "reach"
        (green: point with the hands) or "all" (the whole figure)."""
        if zone not in ("far", "reach", "all"):
            raise ValueError(f"zone must be far, reach or all, got {zone!r}")
        self._stick_zone = zone
        self._pin_command()

    def set_hand_point(self, hand: str, x: float | None = None, y: float = 0.0, z: float | None = None,
                       size: float | None = None) -> None:
        """Put a hand's point at (x, y) m in the current heading frame, z m above the
        floor, and leave it there, fixed in the world. ``hand``: left, right or both
        (20 cm apart around the place). x None = take it away. Ends the random points.
        ``size``: radius (m) of the ball there, for a point_volume policy (default: the largest)."""
        self._end_random()
        self._put_hand_point(hand, x, y, z, size)

    def _put_hand_point(self, hand: str, x: float | None = None, y: float = 0.0, z: float | None = None,
                        size: float | None = None) -> None:
        if not self._far:
            raise ValueError("this policy takes no fixed point per hand (walk_far and walk_point do)")
        if hand not in ("left", "right", "both"):
            raise ValueError(f"hand must be left, right or both, got {hand!r}")
        term, fig, dev = self._term(), self._term().figure, self.env.device
        z = self._point_z if z is None else float(z)
        pts = term.hand_points()[0].tolist()
        zs, on = term.target_w[0, :, 2].tolist(), [m > 0 and self._mode == "hands" for m in term.magnitude[0].tolist()]
        for h in ((0, 1) if hand == "both" else (("left", "right").index(hand),)):
            on[h] = x is not None
            if x is None:
                continue
            p = [float(x), float(y)]
            if not all(math.isfinite(v) for v in (*p, z)):
                raise ValueError("the point must be finite")
            if hand == "both":
                d, s = max(math.hypot(*p), 1e-6), 0.1 * (1 - 2 * h)
                p = [p[0] - s * p[1] / d, p[1] + s * p[0] / d]
            pts[h], zs[h] = fig.clamp(*p), z
            if size is not None:
                if not math.isfinite(float(size)):
                    raise ValueError("the size must be finite")
                self._sizes[h] = max(0.1, min(1.0, float(size) / self.OBJECT_RADIUS))
        self._mode, self._order = "hands", None
        row = lambda v: torch.tensor([[float(c) for c in v]], device=dev).expand(self.num_envs, 2)  # noqa: E731
        mags = [float(o) * (self._sizes[h] if self._volume else 1.0) for h, o in enumerate(on)]
        term.give_far(self._ids, row([math.atan2(p[1], p[0]) for p in pts]), row([fig.level(*p) for p in pts]), row(mags),
                      torch.zeros(self.num_envs, dtype=torch.bool, device=dev))
        term.target_w[..., 2] = row(zs)
        self._pin_command()

    def set_point_height(self, z: float) -> None:
        """Height above the floor (m) of the points from now on: the sticks' ones and
        set_hand_point's when it gives none. The points already given move to it too
        (José, 2026-12-09: the gamepad's L and R lower and raise it)."""
        z = float(z)
        if not math.isfinite(z):
            raise ValueError("the height must be finite")
        lo, hi = self.POINT_Z_RANGE
        self._point_z = max(lo, min(hi, z))
        if self._point:
            self._term().target_w[..., 2] = self._point_z

    def set_random_points(self, on: bool, z_max: float | None = None, near_hands: bool = False,
                          z_min: float | None = None, reach_only: bool = False, far_only: bool = False) -> None:
        """Random points (José, 2026-12-09), the scene point_volume trains on: a place drawn
        at random in the cylinder over the figure (uniform over its area, from the torso's
        edge to the outer one, 0..z_max m high), both hands 20 cm apart around it, fixed in
        the world. Each order lasts its settling time, a + b x d0 + hold (set_order_fit, d0 =
        farthest hand to its point when it appears), then the next comes: reached if both
        hands got within RANDOM_TOUCH_M of theirs by then, missed if not. Off = the points
        are taken away."""
        if not on:
            if getattr(self, "_tutor", None) is not None:
                self.set_tutor_view(False)  # the tutor corrects these orders: without them it ends too
            if self._random is not None:
                self._random = None
                self._put_hand_point("both")
            return
        if not self._far:
            raise ValueError("this policy takes no hand points (walk_point and point_volume do)")
        z_max = self.POINT_Z_RANGE[1] if z_max is None else float(z_max)
        if not math.isfinite(z_max):
            raise ValueError("z_max must be finite")
        z_max = max(self.POINT_Z_RANGE[0], min(self.POINT_Z_RANGE[1], z_max))
        z_min = 0.0 if z_min is None else float(z_min)
        if not math.isfinite(z_min):
            raise ValueError("z_min must be finite")
        z_min = max(self.POINT_Z_RANGE[0], min(z_max, z_min))
        self._random = {"z_min": z_min, "z_max": z_max, "n": 0, "touched": 0, "missed": 0, "times": [], "near_hands": bool(near_hands),
                        "reach_only": bool(reach_only), "far_only": bool(far_only)}
        self._next_random_point()

    def _end_random(self) -> None:
        """The random points end, and the tutor that corrects their orders with them."""
        self._random = None
        if getattr(self, "_tutor", None) is not None:
            self.set_tutor_view(False)

    def release_stimuli(self) -> None:
        """E-STOP or a fall: nothing pulls, pushes or orders any more. The robot is not put back on
        its feet, that is Restart's."""
        if getattr(self, "_tutor", None) is not None:
            self._tutor_release()
            self._tutor = None
            self._term().ghosts, self._term().arrows = [], []
        self._random, self._orders, self.hold_request = None, None, 0.0
        self._release_controls()

    def _next_random_point(self) -> None:
        r, fig = self._random, self._term().figure
        if r.get("near_hands"):
            return self._next_point_near_hands()
        if r.get("reach_only"):   # within arm's reach, ahead: no walking (the expert tutor's scene)
            a = random.uniform(-0.6, 0.6)
            lv = math.sqrt(random.uniform((fig.inner * 1.05) ** 2, 1.0))
        elif r.get("far_only"):   # in the blue: it walks up first, then reaches
            a = random.uniform(-math.pi, math.pi)
            lv = math.sqrt(random.uniform(1.1 ** 2, fig.outer ** 2))
        else:
            a = random.uniform(-math.pi, math.pi)
            lv = math.sqrt(random.uniform(fig.inner ** 2, fig.outer ** 2))  # uniform over the area
        rad = lv / float(fig.level(math.cos(a), math.sin(a)))
        x, y, z = rad * math.cos(a), rad * math.sin(a), random.uniform(r.get("z_min", 0.0), r["z_max"])
        r.update(point=[round(x, 3), round(y, 3), round(z, 3)], zone=fig.zone(x, y), ticks=0, reached=None, best_m=None, tutored=False)
        r["n"] += 1
        self._point_z = z
        self._sizes = [random.uniform(*self.RANDOM_SIZES) for _ in range(2)]  # a ball of its own size in each hand
        self._put_hand_point("both", x, y, z)
        term = self._term()
        on = term.magnitude[0] > 0
        d0 = float(term.aim_error()[0][on].max()) if bool(on.any()) else 0.0
        a, b, hold = self._order_fit
        r.update(d0=round(d0, 3), expected_s=round(a + b * d0, 2), order_s=round(a + b * d0 + hold, 2))

    def _next_point_near_hands(self) -> None:
        """The baby run's scene: each hand's point a few cm from it, mostly above (training's
        _bring_to_hands with the same defaults), fixed in the world, HAND_NEAR_S seconds."""
        r, term, dev = self._random, self._term(), self.env.device
        self._sizes = [random.uniform(*self.RANDOM_SIZES) for _ in range(2)]
        mag = torch.tensor([[s if self._volume else 1.0 for s in self._sizes]], device=dev).expand(self.num_envs, 2)
        walk_z, term.cfg.walk_z = term.cfg.walk_z, (0.0, r["z_max"])
        try:
            term._bring_to_hands(self._ids, torch.ones(len(self._ids), dtype=torch.bool, device=dev), mag)
        finally:
            term.cfg.walk_z = walk_z
        self._mode, self._order = "hands", None
        self._pin_command()
        p = term.hand_points()[0].mean(0).tolist()
        z = float(term.target_w[0, :, 2].mean())
        self._point_z = z
        r.update(point=[round(p[0], 3), round(p[1], 3), round(z, 3)], zone=term.figure.zone(*p), ticks=0, reached=None, tutored=False,
                 best_m=None)
        r["n"] += 1
        on = term.magnitude[0] > 0
        d0 = float(term.aim_error()[0][on].max()) if bool(on.any()) else 0.0
        a, b, _ = self._order_fit
        r.update(d0=round(d0, 3), expected_s=round(a + b * d0, 2), order_s=self.HAND_NEAR_S)

    def set_order_fit(self, a: float | None = None, b: float | None = None, hold: float | None = None) -> None:
        """An order's length = a + b x d0 + hold (s; d0 in m), for the random points: José tunes
        it watching the live settle ticks. None keeps a value. Applies from the next order on,
        the running one's length is redrawn too so a change shows at once."""
        lo, hi = self.ORDER_FIT_LIMITS
        vals = []
        for new_v, cur in zip((a, b, hold), self._order_fit):
            v = cur if new_v is None else float(new_v)
            if not math.isfinite(v):
                raise ValueError("order fit values must be finite")
            vals.append(max(lo, min(hi, v)))
        self._order_fit = tuple(vals)
        r = self._random
        if r is not None and r.get("d0") is not None and not r.get("near_hands"):
            a, b, hold = self._order_fit
            r.update(expected_s=round(a + b * r["d0"], 2), order_s=round(a + b * r["d0"] + hold, 2))

    @property
    def order_fit(self) -> dict:
        a, b, hold = self._order_fit
        return {"a": a, "b": b, "hold": hold}

    def _random_tick(self) -> None:
        r = self._random
        if r is None or not self._far:
            return
        term = self._term()
        r["ticks"] += 1
        on = term.magnitude[0] > 0
        d = float(term.aim_error()[0][on].max()) if bool(on.any()) else float("inf")
        r["best_m"] = round(d if r["best_m"] is None else min(r["best_m"], d), 3)
        t = r["ticks"] * self.env.step_dt
        if r["reached"] is None and d < self.RANDOM_TOUCH_M:
            r["reached"] = t
            r["touched"] += 1
            r["times"] = (r["times"] + [round(t, 1)])[-50:]
        if self._tutor_tick(t, r["order_s"]):            # the tutor owns this order's end
            return
        if t >= r["order_s"]:                               # the transient is over: next order
            if r["reached"] is None:
                r["missed"] += 1
            self._next_random_point()

    @property
    def random_points(self) -> dict | None:
        r = self._random
        if r is None:
            return None
        return {"z_min": r.get("z_min", 0.0), "z_max": r["z_max"], "point": r["point"], "zone": r["zone"], "n": r["n"], "touched": r["touched"],
                "missed": r["missed"], "elapsed_s": round(r["ticks"] * self.env.step_dt, 1),
                "reached_s": None if r["reached"] is None else round(r["reached"], 1), "best_m": r["best_m"],
                "mean_time_s": round(sum(r["times"]) / len(r["times"]), 1) if r["times"] else None,
                "tutor": self._tutor_status(),
                "touch_m": self.RANDOM_TOUCH_M, "order_s": r.get("order_s"), "expected_s": r.get("expected_s"),
                "d0": r.get("d0"), "fit": self.order_fit, "near_hands": r.get("near_hands", False)}

    def set_walk_target(self, x: float, y: float, magnitude: float = 1.0) -> None:
        """Walk to (x, y) m in the current heading frame at magnitude x top speed."""
        x, y = self._term().figure.clamp(float(x), float(y))
        self._mode = "point"
        magnitude, term = max(0.0, min(1.0, float(magnitude))), self._term()
        if self._far and magnitude > 0:
            full = lambda v: torch.full((self.num_envs,), float(v), device=self.env.device)  # noqa: E731
            term.give_far(self._ids, full(math.atan2(y, x)), full(term.figure.level(x, y)), full(1.0), full(0.0).bool())
        else:
            term.set_walk(self._ids, x, y, magnitude)
        self._pin_command()

    def command_ranges(self) -> dict:
        fwd, back, side = self._max_speed()
        return {"vx": [-back, fwd], "vy": [-side, side], "yaw": [0.0, 0.0]}

    def set_operator_speed_limit(self, fraction: float) -> None:
        from .adapter import OPERATOR_SPEED_LIMIT_MAX
        if not (0.0 < fraction <= OPERATOR_SPEED_LIMIT_MAX):
            raise ValueError(f"operator_speed_limit must be in (0, {OPERATOR_SPEED_LIMIT_MAX}], got {fraction}")
        self._operator_speed_limit = float(min(fraction, 1.0))

    @property
    def operator_speed_limit(self) -> float:
        return self._operator_speed_limit

    @property
    def command(self) -> tuple:
        """The stick as the operator set it, in m/s (what the web's sliders
        echo); what the policy is actually asked is in walk_target."""
        fwd, back, side = self._max_speed()
        sx, sy = self._stick if self._mode == "stick" else (0.0, 0.0)
        return (sx * (fwd if sx >= 0 else back), sy * side, 0.0)

    @property
    def walk_target(self) -> dict:
        """What the policy is being asked, for the web's telemetry: the point
        (heading frame), magnitude, commanded and actual velocity."""
        term = self._term()
        rel = term.walk_vector()[0]
        from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat
        robot = self.env.scene["robot"]
        v_now = quat_apply_inverse(yaw_quat(robot.data.root_link_quat_w), robot.data.root_link_lin_vel_w)[0]
        v_cmd = term.walk_velocity()[0]
        return {"mode": self._mode, "x": round(float(rel[0]), 3), "y": round(float(rel[1]), 3),
                "distance": round(float(rel.norm()), 3), "magnitude": round(float(term.walk_magnitude()[0]), 3),
                "turn_deg": round(math.degrees(float(term.turn_left()[0]))) if self._two_points or self._far else None,
                "stick_zone": self._stick_zone, "point_z": round(self._point_z, 3), "random": self.random_points,
                "hands": self._hands(term), "figure": self._figure_info(term),
                "v_cmd": [round(float(v_cmd[0]), 3), round(float(v_cmd[1]), 3)],
                "v_now": [round(float(v_now[0]), 3), round(float(v_now[1]), 3)]}

    @staticmethod
    def _hands(term) -> list:
        """Left and right point (heading frame, m), None = no point."""
        fig, out = term.figure, []
        err = term.palm_error()[0].tolist()
        zs = term.target_w[0, :, 2].tolist()
        for (x, y), m, e, z in zip(term.hand_points()[0].tolist(), term.magnitude[0].tolist(), err, zs):
            if m <= 0 and fig.level(x, y) < fig.inner * 0.99:
                out.append(None)
            else:
                out.append({"x": round(x, 3), "y": round(y, 3), "z": round(z, 3), "magnitude": round(m, 3), "zone": fig.zone(x, y),
                            "size_m": round(m * term.cfg.object_radius, 3) if term.cfg.object_radius > 0 else None,
                            "palm_m": round(e, 3)})
        return out

    def _figure_info(self, term) -> dict:
        fig = term.figure
        return {"reach": [round(v, 3) for v in fig.reach],
                "inner": round(fig.inner, 3), "outer": round(fig.outer, 3)}

    # ---- keep the command pinned ----

    def reset(self):
        state = super().reset()
        if self._mode in ("point", "hands"):
            self._mode = "sticks" if self._mode == "hands" else "stick"
        self._pin_command()
        return state

    def _draw_order(self, cfg) -> None:
        """One order of a walking stage, placed with the sticks: none, the same place for both
        hands, or (walk_two) a place of its own for one or each."""
        if random.random() < cfg.rel_stand:
            self._sticks = ((0.0, 0.0), (0.0, 0.0))
        else:
            def stick(a):
                d = 1.0 if random.random() < cfg.rel_edge else random.uniform(0.2, 1.0)
                return (d * math.cos(a), d * math.sin(a))
            a = random.uniform(-math.pi, math.pi)
            left = right = stick(a)
            if cfg.walk_two:
                u = random.random()
                if u < cfg.rel_one_hand:
                    left, right = random.choice(((left, (0.0, 0.0)), ((0.0, 0.0), right)))
                elif u < cfg.rel_one_hand + cfg.rel_different:
                    right = stick(a + random.uniform(-math.pi / 2, math.pi / 2))
            self._sticks = (left, right)
        self._mode, self._stick_zone, self._order = "sticks", "far", None

    def _release_controls(self) -> None:
        self._stick, self._sticks, self._mode = (0.0, 0.0), ((0.0, 0.0), (0.0, 0.0)), "sticks"
        self._pin_command()

    @property
    def controls(self) -> dict:
        """The two sticks as they are held now ([ahead, left], -1..1 each), for the web's drawing."""
        s = self._sticks if self._mode == "sticks" else (self._stick, self._stick) if self._mode == "stick" else ((0, 0), (0, 0))
        return {"sticks": [[round(float(v), 3) for v in h] for h in s], "labels": ["left hand", "right hand"],
                "values": ["released" if not any(h) else "" for h in s], "orders": self._orders_status()}

    def before_step(self) -> None:
        self._orders_tick()
        self._pin_command()
        self._random_tick()
        self._reward_tick()

    TUTOR_ARM_TABLE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                   "logs", "walk_point", "arm_table.pt")  # made there the first time

    def set_tutor_view(self, on: bool, period_s: float = 1.5, hold_s: float = 1.0) -> None:
        """The expert tutor of point_correct.py on the live robot, exactly as it trains (José, 2026-12-14):
        each random-point order is one episode, from a fresh start. The policy plays it alone; at its end,
        if the balls are within reach, it goes on alone until the body is quiet (that is where it ended);
        then yellow arrows show where the fingertip magnets take each fingertip (a ring of the ball's
        radius) and a green one where the harness takes the pelvis, the view holds hold_s, and the magnets
        pull (legs to the squat, harness on the pelvis) until the fingertips are quiet; it holds hold_s
        again on that final posture, the one the student learns; then a fresh start and the next order.
        Training does the same with no holds. period_s is kept for old callers (the pull now ends when
        the fingertips are quiet)."""
        term = self._term()
        if not on:
            tu = getattr(self, "_tutor", None)
            if tu is not None:
                self._tutor_release()      # stopped while pulling: the magnets and the harness let go
                if tu["phase"] != 0:       # and the robot stands up again, not left in the pulled posture
                    self.reset()
            self._tutor = None
            term.ghosts, term.arrows = [], []
            return
        if not self._far:
            raise ValueError("this policy takes no hand points (walk_point and point_volume do)")
        from mjlab_tasks.antagonist.point_correct import ArmCorrector
        ex = ArmCorrector(self.env, table_path=self.TUTOR_ARM_TABLE)
        self._tutor = {"ex": ex, "hold": max(0.0, min(5.0, float(hold_s))), "phase": 0, "timer": 0.0, "still": 0.0,
                       "goal_y": None, "goal_z": None}

    TUTOR_QUIET_RAD, TUTOR_MAX_SETTLE, TUTOR_MAX_PULL, TUTOR_MIN_ORDER, TUTOR_QUIET_S = 0.4, 2.0, 3.0, 2.0, 0.5
    """Same as point_correct.py's --quiet_rad, --max_settle, --max_pull, --min_order, --quiet_s."""

    def _tutor_tick(self, t: float, order_s: float) -> bool:
        """The order's end as training plays it. True while the tutor owns the order (no next point yet)."""
        tu = getattr(self, "_tutor", None)
        if tu is None:
            return False
        if tu.pop("held", False):                       # the final posture was shown: the next order
            self._tutor_restart()
            return True
        ex, dt = tu["ex"], self.env.step_dt
        d, jid = ex.rob.data, ex.term.joint_ids
        term = ex.cmd
        on_b = term.magnitude[0] > 0
        hb = float(((term.aim_w() - term.reach_pos_w())[0].norm(dim=-1) * on_b).sum() / on_b.sum().clamp(min=1))
        gain, tu["hb"] = (tu.get("hb", hb) - hb) / dt, hb   # hands closing in on the balls (m/s)
        quiet = (float(d.joint_vel[0, jid].abs().mean()) < self.TUTOR_QUIET_RAD and float(d.root_link_lin_vel_w[0, :2].norm()) < 0.15
                 and abs(gain) < 0.05)
        if tu["phase"] == 0:                            # its order: ends once quiet (it does not improve any more)
            tu["still"] = tu["still"] + dt if quiet else 0.0
            if not ((t >= self.TUTOR_MIN_ORDER and tu["still"] >= self.TUTOR_QUIET_S) or t >= order_s):
                return False
            tu["times"] = {"order_s": round(t, 1)}
            if float(ex.reach()[0]) < 0.3:              # ended far: a fresh start, as in training
                tu["last"] = f"order {self._random['n']} ended far (reach {float(ex.reach()[0]):.2f}): no correction"
                self._tutor_restart()
                return True
            tu.update(phase=1, timer=0.0)               # quiet already: the pull starts right away
        tu["timer"] += dt
        if tu["phase"] == 1:                            # settling: the policy alone, until the body is quiet
            tu["still"] = tu["still"] + dt if quiet else 0.0
            if tu["still"] >= self.TUTOR_QUIET_S or tu["timer"] >= self.TUTOR_MAX_SETTLE:
                tu["times"]["settle_s"] = round(tu["timer"], 1)
                g, h = ex.final_pose(ex.term.targets.clone())
                tu.update(phase=2, timer=0.0, still=0.0, goal_y=g, goal_z=h)
                self._tutor_draw()
                self.hold_request = tu["hold"]
            return True
        if tu["phase"] == 2:                            # pulled: until the fingertips are quiet
            tv = float(d.body_link_lin_vel_w[0, ex.tips].norm(dim=-1).mean())
            tu["still"] = tu["still"] + dt if tv < 0.05 else 0.0
            if (tu["still"] >= 0.3 and tu["timer"] >= 0.6) or tu["timer"] >= self.TUTOR_MAX_PULL:
                self._term().arrows = []
                self.hold_request, tu["held"] = tu["hold"], True  # the final posture: what the student learns
                tu["times"]["pull_s"] = round(tu["timer"], 1)
                tu["last"] = f"order {self._random['n']} corrected: " + ", ".join(f"{k[:-2]} {v} s" for k, v in tu["times"].items())
            return True
        return True

    def _tutor_release(self) -> None:
        """No more forces on the robot: fingertip magnets, palms and harness to zero."""
        ex = self._tutor["ex"]
        n = self.num_envs
        z = torch.zeros(n, 12, 3, device=self.env.device)
        ex.rob.write_external_wrench_to_sim(z, z, body_ids=torch.cat([ex.tips, torch.as_tensor(ex.palms, device=z.device)]))
        z1 = torch.zeros(n, 1, 3, device=self.env.device)
        ex.rob.write_external_wrench_to_sim(z1, z1, body_ids=[ex.pelvis])

    def _tutor_restart(self) -> None:
        """End of the episode: no forces, a fresh start, the next order."""
        tu = self._tutor
        self._tutor_release()
        tu.update(phase=0, timer=0.0, still=0.0)
        self._term().arrows = []
        r = self._random
        if r is not None and r["reached"] is None:
            r["missed"] += 1
        self.reset()
        if self._random is not None:
            self._next_random_point()

    def _tutor_status(self) -> dict | None:
        """The tutor's phase for the status: what it is doing with this order's end, and why."""
        tu = getattr(self, "_tutor", None)
        if tu is None:
            return None
        ex = tu["ex"]
        names = ("own order", "settling", "pulled")
        return {"phase": names[tu["phase"]], "timer_s": round(tu["timer"], 2), "still_s": round(tu["still"], 2),
                "reach": round(float(ex.reach()[0]), 2), "last": tu.get("last"),
                "pelvis_z": round(float(ex.rob.data.root_link_pos_w[0, 2]), 3)}

    def _tutor_draw(self) -> None:
        tu, term = self._tutor, self._term()
        ex = tu["ex"]
        tips = ex.rob.data.body_link_pos_w[0, ex.tips].cpu().numpy()
        ring = ex.ring_points()[0].reshape(10, 3).cpu().numpy()
        on = (term.magnitude[0] > 0).repeat_interleave(5).cpu().numpy()
        arrows = [(tips[i], ring[i], (0.95, 0.8, 0.2, 0.9)) for i in range(10) if on[i]]
        pel = ex.rob.data.body_link_pos_w[0, ex.pelvis].cpu().numpy()
        goal = ex.harness_goal(tu["goal_z"], 0.35)[0].cpu().numpy()
        arrows.append((pel, goal, (0.3, 0.85, 0.4, 0.9)))
        term.arrows = arrows

    def _tutor_action(self, action: torch.Tensor) -> torch.Tensor:
        """While pulled: legs step to the squat, the rest follows; magnets and harness pull."""
        tu = self._tutor
        ex = tu["ex"]
        from mjlab_tasks.antagonist.antagonist_action import encode_home
        term_a = ex.term
        q = ex.rob.data.joint_pos[:, term_a.joint_ids]
        tgt = q.clone()
        tgt[:, ex.stiff] = (q + (tu["goal_y"] - q).clamp(-0.06, 0.06))[:, ex.stiff]
        k = torch.ones(self.num_envs, device=q.device)
        fm, ids = ex.magnets(k)
        f, tq = ex.harness(tu["goal_z"], 0.35, k)
        ex.rob.write_external_wrench_to_sim(fm, torch.zeros_like(fm), body_ids=ids)
        ex.rob.write_external_wrench_to_sim(f, tq, body_ids=[ex.pelvis])
        self._tutor_draw()
        return encode_home(tgt, term_a.mid, term_a.half_range)

    def _live_order(self):
        r = self._random
        if r is not None:
            return {"n": r["n"], "z": round(self._point_z, 3), "d0": r.get("d0"), "expected_s": r.get("expected_s"),
                    "order_s": r.get("order_s"), "reached_s": None if r["reached"] is None else round(r["reached"], 2)}
        return None

    def filter_action(self, action: torch.Tensor) -> torch.Tensor:
        """The action that really goes to the robot this tick: the policy's, unless the expert tutor is
        correcting an order's end (set_tutor_view). The viewer loop steps the env itself, so the driver
        calls this on what it returns; send_action (headless) calls it too."""
        tu = getattr(self, "_tutor", None)
        if tu is not None and tu["phase"] == 2 and action is not None:
            return self._tutor_action(action)
        return action

    def send_action(self, action: torch.Tensor):
        self._pin_command()
        return super().send_action(self.filter_action(action))

    def get_state(self):
        state = super().get_state()
        vx, vy = (float(v) for v in self._term().walk_velocity()[0])
        state.commands[:, 0] = vx
        state.commands[:, 1] = vy
        state.commands[:, 2] = 0.0
        return state


def adapter_for_env(env, robot_name: str = "robot") -> MjlabAdapter:
    """Picks the adapter class from the env's own command terms: a `twist`
    command means a velocity task (MjlabVelocityAdapter), anything else
    (e.g. the tracking task's `motion`) gets the plain MjlabAdapter."""
    terms = getattr(env.command_manager, "active_terms", None) or []
    if MjlabVelocityAdapter.COMMAND_TERM in terms:
        return MjlabVelocityAdapter(env, robot_name)
    if MjlabWalkTargetAdapter.COMMAND_TERM in terms and getattr(
            env.command_manager.get_term(MjlabWalkTargetAdapter.COMMAND_TERM).cfg, "walk_axis", False):
        return MjlabWalkTargetAdapter(env, robot_name)
    return MjlabAdapter(env, robot_name)
