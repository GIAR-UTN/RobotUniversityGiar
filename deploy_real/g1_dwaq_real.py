"""Run the DWAQ blind-stairs policy (policies/unitree_g1_29dof_velocity_stairs)
on GIAR's real G1-EDU-U8, on the robot's own Jetson.

Hardware bring-up tool, not part of the ControlService stack yet. It talks
DDS directly (rt/lowstate in, rt/lowcmd out) because the first goal is just
proving the policy's observation contract against real sensors. Folding it
into RealAdapter/ControlService (AGENTS.md rules 1-2) comes after that works.

Modes:
  shadow (default)  Read rt/lowstate, build the exact observation, run the
                    ONNX, log what it WOULD command. No publisher is
                    created at all, so nothing can reach the motors.
  --active          Publishes rt/lowcmd. Requires Unitree's motion service
                    released (remote L2+R2 debug mode, or --release) and the
                    robot on a harness. Gated by the remote, Unitree-deploy
                    style:
                      WAIT    publishes nothing (firmware damping holds)
                      START   3 s ramp from the current pose to the policy's
                              default pose, deploy.yaml gains
                      HOLD    holds the default pose
                      A       runs the policy
                    Any of SELECT, L2+B, tilt > --max-tilt-deg, NaN, a stale
                    lowstate (> 0.1 s) or Ctrl+C -> DAMPING (kp=0, kd only),
                    held for --damping-seconds, then the program exits.
                    Hands (motors 29-34) are never commanded.

The observation/action contract is a line-by-line port of GIAR's
deploy_mujoco2026 (deploy_mujoco_env.py), the code this policy was
validated with:
  obs (policy joint order, Isaac Lab) =
      base_ang_vel(3)        gyro, body frame
      projected_gravity(3)   R(q)^T @ [0, 0, -1], q = IMU quaternion wxyz
      velocity_commands(3)   clipped to deploy.yaml command ranges
      joint_pos_rel(29)      q[joint_ids_map] - default_joint_pos
      joint_vel_rel(29)      dq[joint_ids_map]
      last_action(29)        previous RAW policy output
      gait_phase(4)          [sinL, sinR, cosL, cosR], phase = (t % period) / period
  history = the same 7 terms, 5 frames each, term-major, oldest first.
  action: processed[i] = offset[i] + scale[i] * raw[i]  (policy order)
          target_q[joint_ids_map[i]] = processed[i]       (SDK order)
  PD gains stiffness/damping in deploy.yaml are already in SDK order.

Pure numpy + onnxruntime + yaml: no torch, Python 3.8 compatible (the
Jetson runs Ubuntu 20.04 / Python 3.8).
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time
from collections import deque
from typing import Dict, List, Optional, Sequence

import numpy as np

NUM_JOINTS = 29
TERM_ORDER = (
    "base_ang_vel",
    "projected_gravity",
    "velocity_commands",
    "joint_pos_rel",
    "joint_vel_rel",
    "last_action",
    "gait_phase",
)

DEFAULT_POLICY_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "policies",
    "unitree_g1_29dof_velocity_stairs",
)


def projected_gravity_b(quat_wxyz: Sequence[float]) -> np.ndarray:
    """World gravity [0, 0, -1] expressed in the body frame: R(q)^T @ g."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    # Third row of R(q) gives R^T @ e_z; gravity is -e_z.
    return -np.array(
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        dtype=np.float32,
    )


class DwaqContract:
    """Everything the policy needs from deploy.yaml, validated up front."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.joint_ids_map = np.asarray(cfg["joint_ids_map"], dtype=np.int64)
        if sorted(self.joint_ids_map.tolist()) != list(range(NUM_JOINTS)):
            raise ValueError("joint_ids_map must be a permutation of 0..28")
        self.step_dt = float(cfg["step_dt"])
        self.stiffness_sdk = np.asarray(cfg["stiffness"], dtype=np.float32)
        self.damping_sdk = np.asarray(cfg["damping"], dtype=np.float32)
        self.default_pos_policy = np.asarray(cfg["default_joint_pos"], dtype=np.float32)
        act = cfg["actions"]["JointPositionAction"]
        self.action_scale = np.asarray(act["scale"], dtype=np.float32)
        self.action_offset = np.asarray(act["offset"], dtype=np.float32)
        obs = cfg["observations"]
        missing = [t for t in TERM_ORDER if t not in obs]
        if missing or list(obs.keys()) != list(TERM_ORDER):
            raise ValueError(
                "deploy.yaml observation terms %s do not match the DWAQ contract %s"
                % (list(obs.keys()), list(TERM_ORDER))
            )
        self.history_length = int(obs["base_ang_vel"]["history_length"])
        self.gait_period = float(obs["gait_phase"]["params"]["period"])
        self.gait_offset = float(obs["gait_phase"]["params"].get("offset", 0.5))
        self.obs_scale = {
            t: np.asarray(obs[t].get("scale") or [1.0], dtype=np.float32) for t in TERM_ORDER
        }
        ranges = cfg["commands"]["base_velocity"]["ranges"]
        self.cmd_lo = np.array(
            [ranges["lin_vel_x"][0], ranges["lin_vel_y"][0], ranges["ang_vel_z"][0]], dtype=np.float32
        )
        self.cmd_hi = np.array(
            [ranges["lin_vel_x"][1], ranges["lin_vel_y"][1], ranges["ang_vel_z"][1]], dtype=np.float32
        )
        for name, arr in (
            ("stiffness", self.stiffness_sdk),
            ("damping", self.damping_sdk),
            ("default_joint_pos", self.default_pos_policy),
            ("action scale", self.action_scale),
            ("action offset", self.action_offset),
        ):
            if arr.shape != (NUM_JOINTS,):
                raise ValueError("%s must have %d entries, got %s" % (name, NUM_JOINTS, arr.shape))

    @classmethod
    def from_yaml(cls, path: str) -> "DwaqContract":
        import yaml

        with open(path) as f:
            return cls(yaml.safe_load(f))

    def default_pos_sdk(self) -> np.ndarray:
        out = np.zeros(NUM_JOINTS, dtype=np.float32)
        out[self.joint_ids_map] = self.default_pos_policy
        return out


class DwaqController:
    """Observation builder + ONNX call + action mapping, with no I/O.

    step() takes one SDK-order robot state and returns the SDK-order joint
    target the policy asks for. Kept free of DDS so it can be unit-tested
    against the sim wrapper (legged_gym/control/policy.py)."""

    def __init__(self, contract: DwaqContract, session):
        self.c = contract
        self.session = session
        names = [i.name for i in session.get_inputs()]
        if set(names) != {"history", "obs"}:
            raise ValueError("expected ONNX inputs {history, obs}, got %s" % names)
        self.action_name = session.get_outputs()[0].name
        self.raw_action = np.zeros(NUM_JOINTS, dtype=np.float32)
        self.episode_length = 0
        self._hist: Dict[str, deque] = {}

    def reset(self) -> None:
        self.raw_action[:] = 0.0
        self.episode_length = 0
        self._hist = {}

    def gait_phase(self) -> np.ndarray:
        t = self.episode_length * self.c.step_dt
        phase_l = (t % self.c.gait_period) / self.c.gait_period
        phase_r = (phase_l + self.c.gait_offset) % 1.0
        two_pi = 2.0 * math.pi
        return np.array(
            [
                math.sin(two_pi * phase_l),
                math.sin(two_pi * phase_r),
                math.cos(two_pi * phase_l),
                math.cos(two_pi * phase_r),
            ],
            dtype=np.float32,
        )

    def terms(self, q_sdk, dq_sdk, quat_wxyz, gyro, cmd) -> Dict[str, np.ndarray]:
        m = self.c.joint_ids_map
        q = np.asarray(q_sdk, dtype=np.float32)[m]
        dq = np.asarray(dq_sdk, dtype=np.float32)[m]
        cmd = np.clip(np.asarray(cmd, dtype=np.float32), self.c.cmd_lo, self.c.cmd_hi)
        raw = {
            "base_ang_vel": np.asarray(gyro, dtype=np.float32),
            "projected_gravity": projected_gravity_b(quat_wxyz),
            "velocity_commands": cmd,
            "joint_pos_rel": q - self.c.default_pos_policy,
            "joint_vel_rel": dq,
            "last_action": self.raw_action.copy(),
            "gait_phase": self.gait_phase(),
        }
        return {t: (raw[t] * self.c.obs_scale[t]).astype(np.float32) for t in TERM_ORDER}

    def step(self, q_sdk, dq_sdk, quat_wxyz, gyro, cmd) -> np.ndarray:
        cur = self.terms(q_sdk, dq_sdk, quat_wxyz, gyro, cmd)
        if not self._hist:
            self._hist = {t: deque([cur[t].copy()] * self.c.history_length,
                                   maxlen=self.c.history_length) for t in TERM_ORDER}
        else:
            for t in TERM_ORDER:
                self._hist[t].append(cur[t].copy())
        obs = np.concatenate([cur[t] for t in TERM_ORDER])[None, :]
        history = np.concatenate([np.concatenate(list(self._hist[t])) for t in TERM_ORDER])[None, :]
        (action,) = self.session.run([self.action_name], {"obs": obs, "history": history})
        self.raw_action = np.asarray(action, dtype=np.float32).reshape(-1)
        self.episode_length += 1
        return self.target_sdk()

    def target_sdk(self) -> np.ndarray:
        processed = self.c.action_offset + self.c.action_scale * self.raw_action
        out = np.zeros(NUM_JOINTS, dtype=np.float32)
        out[self.c.joint_ids_map] = processed
        return out


def load_controller(policy_dir: str = DEFAULT_POLICY_DIR):
    """DwaqController, or the velocity-height HeightController when the folder
    carries a LEAPP bundle (leapp.yaml) — both share one interface."""
    if os.path.exists(os.path.join(policy_dir, "leapp.yaml")):
        from deploy_real.g1_height_real import load_height_controller

        return load_height_controller(policy_dir)
    import onnxruntime

    contract = DwaqContract.from_yaml(os.path.join(policy_dir, "deploy.yaml"))
    session = onnxruntime.InferenceSession(
        os.path.join(policy_dir, "checkpoint.onnx"), providers=["CPUExecutionProvider"]
    )
    return DwaqController(contract, session)


# --------------------------------------------------------------------------
# DDS side (only imported on the robot)
# --------------------------------------------------------------------------

class LowStateReader:
    def __init__(self, iface: str):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

        ChannelFactoryInitialize(0, iface)
        self._lock = threading.Lock()
        self._msg = None
        self._count = 0
        self._sub = ChannelSubscriber("rt/lowstate", LowState_)
        self._sub.Init(self._on_msg, 10)

    def _on_msg(self, msg) -> None:
        with self._lock:
            self._msg = msg
            self._count += 1

    def latest(self):
        with self._lock:
            return self._msg, self._count


def state_from_lowstate(msg):
    q = np.array([msg.motor_state[i].q for i in range(NUM_JOINTS)], dtype=np.float32)
    dq = np.array([msg.motor_state[i].dq for i in range(NUM_JOINTS)], dtype=np.float32)
    quat = np.array(msg.imu_state.quaternion, dtype=np.float32)  # w, x, y, z
    gyro = np.array(msg.imu_state.gyroscope, dtype=np.float32)
    return q, dq, quat, gyro


def run_shadow(args) -> int:
    ctrl = load_controller(args.policy_dir)
    c = ctrl.c
    reader = LowStateReader(args.iface)
    t0 = time.time()
    while reader.latest()[0] is None:
        if time.time() - t0 > 5.0:
            print("no rt/lowstate within 5 s: is the robot powered and the battery charged?")
            return 2
        time.sleep(0.05)

    cmd = fixed_command(args, c)
    print("SHADOW mode: no publisher exists; nothing is sent to the robot.")
    print("command (clipped to the trained ranges):",
          np.clip(cmd, c.cmd_lo, c.cmd_hi).tolist(), " duration %.0fs" % args.seconds)
    default_sdk = c.default_pos_sdk()
    log: Dict[str, List[np.ndarray]] = {k: [] for k in ("t", "q", "dq", "quat", "gyro", "raw", "target", "dt")}
    n_steps = int(args.seconds / c.step_dt)
    next_tick = time.time()
    worst_dt = 0.0
    for k in range(n_steps):
        msg, _ = reader.latest()
        q, dq, quat, gyro = state_from_lowstate(msg)
        t_call = time.time()
        target = ctrl.step(q, dq, quat, gyro, cmd)
        call_dt = time.time() - t_call
        worst_dt = max(worst_dt, call_dt)
        if not np.all(np.isfinite(ctrl.raw_action)):
            print("NaN/inf in the policy output at step %d — aborting shadow run" % k)
            return 3
        for key, val in (("t", np.float32(time.time())), ("q", q), ("dq", dq), ("quat", quat),
                         ("gyro", gyro), ("raw", ctrl.raw_action.copy()), ("target", target),
                         ("dt", np.float32(call_dt))):
            log[key].append(val)
        if k % int(1.0 / c.step_dt) == 0:
            g = projected_gravity_b(quat)
            dev = target - q
            print(
                "t=%5.1fs  grav=[%+.2f %+.2f %+.2f]  |raw|max=%.2f  "
                "target-q: legs max %.2f rad, waist %.2f, arms %.2f  infer %.1f ms"
                % (k * c.step_dt, g[0], g[1], g[2], float(np.abs(ctrl.raw_action).max()),
                   float(np.abs(dev[:12]).max()), float(np.abs(dev[12:15]).max()),
                   float(np.abs(dev[15:]).max()), 1000 * call_dt),
                flush=True,
            )
        next_tick += c.step_dt
        sleep = next_tick - time.time()
        if sleep > 0:
            time.sleep(sleep)

    out = args.log or os.path.join(os.path.expanduser("~"), "rugiar_shadow_%d.npz" % int(time.time()))
    np.savez(out, default_sdk=default_sdk, kp=c.stiffness_sdk, kd=c.damping_sdk,
             **{k: np.stack(v) for k, v in log.items()})
    print("worst inference time %.1f ms (budget %.0f ms). log: %s" % (1000 * worst_dt, 1000 * c.step_dt, out))
    return 0


# --------------------------------------------------------------------------
# Active mode: a pure state machine (unit-tested) + the DDS loop around it
# --------------------------------------------------------------------------

WAIT, RAMP, HOLD, POLICY, DAMPING = "WAIT", "RAMP", "HOLD", "POLICY", "DAMPING"
DAMPING_KD = 8.0  # Unitree deploy_real's create_damping_cmd value


class Buttons:
    """The subset of the Unitree remote this program reacts to."""

    def __init__(self, start=False, a=False, select=False, l2=False, b=False):
        self.start, self.a, self.select, self.l2, self.b = start, a, select, l2, b

    @classmethod
    def from_remote(cls, rc) -> "Buttons":
        from deploy_real.common.remote_controller import KeyMap

        k = rc.button
        return cls(start=bool(k[KeyMap.start]), a=bool(k[KeyMap.A]), select=bool(k[KeyMap.select]),
                   l2=bool(k[KeyMap.L2]), b=bool(k[KeyMap.B]))


class ActiveSupervisor:
    """Decides, each tick, which phase we are in and what (q, kp, kd) to send.

    No I/O: tick() takes the measured state and the remote's buttons and
    returns (phase, q_cmd, kp, kd), or q_cmd=None for "publish nothing".
    Once DAMPING is entered it is never left — the program must be
    restarted, the same latch as SafetyGovernor's trip."""

    def __init__(self, contract: DwaqContract, ramp_seconds: float = 3.0,
                 max_tilt_deg: float = 40.0, stale_seconds: float = 0.1):
        self.c = contract
        self.ramp_seconds = ramp_seconds
        self.min_grav_z = -math.cos(math.radians(max_tilt_deg))
        self.stale_seconds = stale_seconds
        self.phase = WAIT
        self.reason = ""
        self._ramp_t0 = 0.0
        self._ramp_q0 = None
        self._default = contract.default_pos_sdk()

    def trip(self, reason: str) -> None:
        if self.phase != DAMPING:
            self.phase = DAMPING
            self.reason = reason

    def damping_cmd(self):
        zeros = np.zeros(NUM_JOINTS, dtype=np.float32)
        return zeros, zeros.copy(), np.full(NUM_JOINTS, DAMPING_KD, dtype=np.float32)

    def tick(self, now: float, q: np.ndarray, quat_wxyz, state_age: float, buttons: Buttons,
             policy_target: Optional[np.ndarray] = None):
        """policy_target: the controller's SDK-order target for this tick
        (only consulted in POLICY)."""
        if self.phase != DAMPING:
            if buttons.select or (buttons.l2 and buttons.b):
                self.trip("operator stop (SELECT / L2+B)")
            elif self.phase != WAIT and state_age > self.stale_seconds:
                self.trip("rt/lowstate stale for %.0f ms" % (1000 * state_age))
            elif not np.all(np.isfinite(q)):
                self.trip("non-finite joint state")
            elif self.phase != WAIT and projected_gravity_b(quat_wxyz)[2] > self.min_grav_z:
                self.trip("tilt limit exceeded")

        if self.phase == DAMPING:
            return (DAMPING,) + self.damping_cmd()

        if self.phase == WAIT:
            if buttons.start:
                self.phase = RAMP
                self._ramp_t0 = now
                self._ramp_q0 = np.asarray(q, dtype=np.float32).copy()
            else:
                return WAIT, None, None, None

        if self.phase == RAMP:
            alpha = min(1.0, (now - self._ramp_t0) / self.ramp_seconds)
            q_cmd = (1.0 - alpha) * self._ramp_q0 + alpha * self._default
            if alpha >= 1.0:
                self.phase = HOLD
            return RAMP, q_cmd.astype(np.float32), self.c.stiffness_sdk, self.c.damping_sdk

        if self.phase == HOLD:
            if buttons.a:
                self.phase = POLICY
            else:
                return HOLD, self._default.copy(), self.c.stiffness_sdk, self.c.damping_sdk

        # POLICY
        if policy_target is None or not np.all(np.isfinite(policy_target)):
            self.trip("policy produced no finite target")
            return (DAMPING,) + self.damping_cmd()
        return POLICY, np.asarray(policy_target, dtype=np.float32), self.c.stiffness_sdk, self.c.damping_sdk


def joystick_command(rc, max_vx: float, max_vy: float, max_wz: float) -> np.ndarray:
    """unitree_rl_gym convention: left stick ly -> vx, -lx -> vy, -rx -> wz."""
    return np.array([rc.ly * max_vx, -rc.lx * max_vy, -rc.rx * max_wz], dtype=np.float32)


def fixed_command(args, contract) -> np.ndarray:
    cmd = [args.vx, args.vy, args.wz]
    if len(contract.cmd_lo) == 4:
        cmd.append(args.height)
    return np.array(cmd, dtype=np.float32)


def stick_command(rc, args, contract) -> np.ndarray:
    cmd = joystick_command(rc, args.max_vx, args.max_vy, args.max_wz)
    if len(contract.cmd_lo) == 4:
        from deploy_real.g1_height_real import height_from_stick

        cmd = np.append(cmd, np.float32(height_from_stick(rc.ry)))
    return cmd


def run_active(args) -> int:
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
    from unitree_sdk2py.core.channel import ChannelPublisher
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
    from unitree_sdk2py.utils.crc import CRC

    from deploy_real.common.remote_controller import RemoteController

    import signal

    def _to_keyboard_interrupt(signum, frame):
        raise KeyboardInterrupt  # same damping path as Ctrl+C (lost SSH = SIGHUP, kill = SIGTERM)

    signal.signal(signal.SIGTERM, _to_keyboard_interrupt)
    signal.signal(signal.SIGHUP, _to_keyboard_interrupt)

    ctrl = load_controller(args.policy_dir)
    c = ctrl.c
    reader = LowStateReader(args.iface)  # also initialises the DDS channel factory

    msc = MotionSwitcherClient()
    msc.SetTimeout(5.0)
    msc.Init()
    _, mode = msc.CheckMode()
    if mode and mode.get("name"):
        if not args.release:
            print("Unitree's '%s' motion service is still active. Put the robot in debug mode "
                  "(remote: L2+R2) or rerun with --release. Nothing was sent." % mode["name"])
            return 4
        for _ in range(5):
            msc.ReleaseMode()
            time.sleep(1.0)
            _, mode = msc.CheckMode()
            if not (mode and mode.get("name")):
                break
        if mode and mode.get("name"):
            print("could not release '%s'; nothing was sent." % mode["name"])
            return 4

    t0 = time.time()
    while reader.latest()[0] is None:
        if time.time() - t0 > 5.0:
            print("no rt/lowstate within 5 s; nothing was sent.")
            return 2
        time.sleep(0.05)

    first, _ = reader.latest()
    low_cmd = unitree_hg_msg_dds__LowCmd_()
    low_cmd.mode_pr = 0
    low_cmd.mode_machine = first.mode_machine
    crc = CRC()
    pub = ChannelPublisher("rt/lowcmd", LowCmd_)
    pub.Init()

    sup = ActiveSupervisor(c, ramp_seconds=args.ramp_seconds, max_tilt_deg=args.max_tilt_deg)
    rc = RemoteController()
    fixed_cmd = fixed_command(args, c)
    print("ACTIVE. WAIT: publishing nothing. Remote: START = ramp to default pose, "
          "A = run policy, SELECT or L2+B = damping + exit.", flush=True)

    last_count, last_change = -1, time.time()
    damping_since = None
    last_phase = None
    log: Dict[str, List[np.ndarray]] = {k: [] for k in ("t", "phase", "q", "dq", "quat", "gyro", "cmd", "q_cmd", "tau")}
    next_tick = time.time()
    try:
        while True:
            now = time.time()
            msg, count = reader.latest()
            if count != last_count:
                last_count, last_change = count, now
            q, dq, quat, gyro = state_from_lowstate(msg)
            rc.set(bytes(msg.wireless_remote))
            buttons = Buttons.from_remote(rc)
            cmd = stick_command(rc, args, c) if args.joystick else fixed_cmd

            target = None
            if sup.phase == POLICY or (sup.phase == HOLD and buttons.a):
                if sup.phase == HOLD:
                    ctrl.reset()
                target = ctrl.step(q, dq, quat, gyro, cmd)
            phase, q_cmd, kp, kd = sup.tick(now, q, quat, now - last_change, buttons, target)

            if phase != last_phase:
                print("[%7.2fs] %s%s" % (now - t0, phase, (" — " + sup.reason) if phase == DAMPING else ""),
                      flush=True)
                last_phase = phase

            if q_cmd is not None:
                for i in range(NUM_JOINTS):
                    m = low_cmd.motor_cmd[i]
                    m.mode = 1
                    m.q = float(q_cmd[i])
                    m.dq = 0.0
                    m.kp = float(kp[i])
                    m.kd = float(kd[i])
                    m.tau = 0.0
                low_cmd.crc = crc.Crc(low_cmd)
                pub.Write(low_cmd)
                for key, val in (("t", np.float32(now)), ("phase", np.int8("WRHPD".index(phase[0]))),
                                 ("q", q), ("dq", dq), ("quat", quat), ("gyro", gyro), ("cmd", cmd),
                                 ("q_cmd", q_cmd),
                                 ("tau", np.array([msg.motor_state[i].tau_est for i in range(NUM_JOINTS)],
                                                  dtype=np.float32))):
                    log[key].append(val)

            if phase == DAMPING:
                damping_since = damping_since or now
                if now - damping_since >= args.damping_seconds:
                    break

            next_tick += c.step_dt
            sleep = next_tick - time.time()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_tick = time.time()
    except KeyboardInterrupt:
        sup.trip("Ctrl+C")
        end = time.time() + args.damping_seconds
        while time.time() < end:
            for i in range(NUM_JOINTS):
                m = low_cmd.motor_cmd[i]
                m.mode, m.q, m.dq, m.kp, m.kd, m.tau = 1, 0.0, 0.0, 0.0, DAMPING_KD, 0.0
            low_cmd.crc = crc.Crc(low_cmd)
            pub.Write(low_cmd)
            time.sleep(c.step_dt)
        print("DAMPING — Ctrl+C", flush=True)
    finally:
        # The robot is already in damping here; a late SIGTERM/SIGHUP must not
        # abort the log save (it did once: 2026-12-01, active_walk1 was lost).
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        if log["t"]:
            out = args.log or os.path.join(os.path.expanduser("~"), "rugiar_active_%d.npz" % int(time.time()))
            np.savez(out, **{k: np.stack(v) for k, v in log.items()})
            print("log:", out)
    return 0


def run_remote_test(args) -> int:
    """Read-only: print which remote buttons the robot reports, so the
    START / A / SELECT gating can be trusted before --active."""
    from deploy_real.common.remote_controller import KeyMap, RemoteController

    reader = LowStateReader(args.iface)
    rc = RemoteController()
    names = {v: k for k, v in vars(KeyMap).items() if not k.startswith("_")}
    print("REMOTE TEST (read-only) for %.0fs: press START, A, SELECT, L2+B..." % args.seconds, flush=True)
    end, last = time.time() + args.seconds, None
    while time.time() < end:
        msg, _ = reader.latest()
        if msg is not None:
            rc.set(bytes(msg.wireless_remote))
            pressed = tuple(names[i] for i in range(16) if rc.button[i])
            sticks = (round(rc.lx, 1), round(rc.ly, 1), round(rc.rx, 1), round(rc.ry, 1))
            if (pressed, sticks) != last:
                print("buttons=%s  sticks lx,ly,rx,ry=%s" % (list(pressed), sticks), flush=True)
                last = (pressed, sticks)
        time.sleep(0.02)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--iface", default="eth0", help="robot-network interface (Jetson: eth0)")
    p.add_argument("--policy-dir", default=DEFAULT_POLICY_DIR)
    p.add_argument("--seconds", type=float, default=10.0, help="shadow mode duration")
    p.add_argument("--vx", type=float, default=0.0)
    p.add_argument("--vy", type=float, default=0.0)
    p.add_argument("--wz", type=float, default=0.0)
    p.add_argument("--height", type=float, default=0.72,
                   help="velocity-height policy only: target pelvis height, 0.40-0.72 m")
    p.add_argument("--log", default=None, help="where to save the .npz log")
    p.add_argument("--active", action="store_true", help="publish rt/lowcmd (see module docstring)")
    p.add_argument("--remote-test", action="store_true", help="read-only: echo remote buttons for --seconds")
    p.add_argument("--release", action="store_true",
                   help="active only: release Unitree's motion service instead of requiring debug mode")
    p.add_argument("--joystick", action="store_true", help="active only: velocity from the remote's sticks")
    p.add_argument("--max-vx", type=float, default=0.5)
    p.add_argument("--max-vy", type=float, default=0.3)
    p.add_argument("--max-wz", type=float, default=0.8)
    p.add_argument("--ramp-seconds", type=float, default=3.0)
    p.add_argument("--max-tilt-deg", type=float, default=40.0)
    p.add_argument("--damping-seconds", type=float, default=3.0)
    args = p.parse_args(argv)
    if args.remote_test:
        return run_remote_test(args)
    return run_active(args) if args.active else run_shadow(args)


if __name__ == "__main__":
    sys.exit(main())
