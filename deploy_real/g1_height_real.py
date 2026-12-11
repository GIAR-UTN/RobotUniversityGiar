"""agile's velocity-height policy (policies/unitree_g1_velocity_height_history,
Javier's PR on branch rugiar-g1edu-velocity-height) for the real G1-EDU-U8.

Same interface as deploy_real/g1_dwaq_real.DwaqController, so the shadow /
remote-test / active loops and ActiveSupervisor in g1_dwaq_real.py run it
unchanged (select it with --policy-dir pointing at this policy's folder).

Contract (port of Javier's LeappHistoryObsPolicy, legged_gym/control/policy.py
on that branch, which was validated in mjlab):
  command      [vx, vy, wz, height]  height in [0.40, 0.72] m (0.72 = standing)
  inputs       base_velocity(4), robot_root_ang_vel_b(3),
               robot_root_quat_w(4, **xyzw**), robot_joint_pos(29, policy order,
               absolute), robot_joint_vel(29, policy order, raw), last_action_in(12)
               + six h_policy_*_in history buffers the graph rolls itself
               (fed back from the matching *_out outputs every step).
  output       joint_pos(12): ABSOLUTE leg targets in action order
               (action_joint_ids_map -> SDK index). The other 17 joints (waist,
               arms, wrists) hold the LEAPP default pose.
  gains        leapp.yaml agile default_joint_stiffness/damping (policy order),
               mapped to SDK order here. The graph also outputs leg kp/kd;
               tests/test_g1_height_real.py checks they equal these.
"""
from __future__ import annotations

import os
from typing import Dict

import numpy as np

from deploy_real.g1_dwaq_real import NUM_JOINTS

HISTORY_PREFIXES = (
    "h_policy_velocity_height_commands",
    "h_policy_base_ang_vel",
    "h_policy_projected_gravity",
    "h_policy_joint_pos",
    "h_policy_joint_vel",
    "h_policy_actions",
)

# From mjlab_tasks/velocity/g1_edu_height_env_cfg.py on Javier's branch
# (the envelope the policy was validated in); not carried by deploy.yaml.
CMD_LO = np.array([-0.5, -0.5, -1.0, 0.40], dtype=np.float32)
CMD_HI = np.array([1.5, 0.5, 1.0, 0.72], dtype=np.float32)
STANDING_HEIGHT = 0.72


def projected_gravity_xyzw(quat_xyzw: np.ndarray) -> np.ndarray:
    """Same math as the LEAPP graph's projected-gravity node (used only to seed
    the first history frame)."""
    qv = quat_xyzw[:, :3]
    qw = quat_xyzw[:, 3:4]
    g = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    cross = np.cross(qv, g)
    return (g - 2.0 * qw * cross + 2.0 * np.cross(qv, cross)).astype(np.float32)


class HeightContract:
    def __init__(self, deploy_cfg: dict, leapp_cfg: dict):
        leapp = deploy_cfg["leapp"]
        self.history_length = int(leapp["history_length"])
        self.joint_vel_scale = float(leapp["joint_vel_scale"])
        self.joint_ids_map = np.asarray(leapp["joint_ids_map"], dtype=np.int64)
        self.action_joint_ids_map = np.asarray(leapp["action_joint_ids_map"], dtype=np.int64)
        self.default_pos_policy = np.asarray(leapp["default_joint_pos"], dtype=np.float32)
        if sorted(self.joint_ids_map.tolist()) != list(range(NUM_JOINTS)):
            raise ValueError("joint_ids_map must be a permutation of 0..28")
        if len(set(self.action_joint_ids_map.tolist())) != 12:
            raise ValueError("action_joint_ids_map must name 12 distinct joints")
        robot = leapp_cfg["agile"]["articulations"]["robot"]
        kp_policy = np.asarray(robot["default_joint_stiffness"], dtype=np.float32)
        kd_policy = np.asarray(robot["default_joint_damping"], dtype=np.float32)
        for name, arr in (("default_joint_pos", self.default_pos_policy),
                          ("stiffness", kp_policy), ("damping", kd_policy)):
            if arr.shape != (NUM_JOINTS,):
                raise ValueError("%s must have %d entries, got %s" % (name, NUM_JOINTS, arr.shape))
        self.stiffness_sdk = np.zeros(NUM_JOINTS, dtype=np.float32)
        self.damping_sdk = np.zeros(NUM_JOINTS, dtype=np.float32)
        self.stiffness_sdk[self.joint_ids_map] = kp_policy
        self.damping_sdk[self.joint_ids_map] = kd_policy
        self.step_dt = 1.0 / float(leapp_cfg["pipeline"]["configs"]["frequency"])
        self.cmd_lo = CMD_LO.copy()
        self.cmd_hi = CMD_HI.copy()

    @classmethod
    def from_dir(cls, policy_dir: str) -> "HeightContract":
        import yaml

        with open(os.path.join(policy_dir, "deploy.yaml")) as f:
            deploy_cfg = yaml.safe_load(f)
        with open(os.path.join(policy_dir, "leapp.yaml")) as f:
            leapp_cfg = yaml.safe_load(f)
        return cls(deploy_cfg, leapp_cfg)

    def default_pos_sdk(self) -> np.ndarray:
        out = np.zeros(NUM_JOINTS, dtype=np.float32)
        out[self.joint_ids_map] = self.default_pos_policy
        return out


class HeightController:
    """step(q, dq, quat_wxyz, gyro, cmd4) -> 29-wide SDK-order joint target."""

    def __init__(self, contract: HeightContract, session):
        self.c = contract
        self.session = session
        self.input_names = [i.name for i in session.get_inputs()]
        self.output_names = [o.name for o in session.get_outputs()]
        for p in HISTORY_PREFIXES:
            if p + "_in" not in self.input_names or p + "_out" not in self.output_names:
                raise ValueError("LEAPP ONNX lacks the %s_in/_out history pair" % p)
        self.raw_action = np.zeros(12, dtype=np.float32)  # last leg target, for NaN checks / logs
        self.last_gains = None
        self._history: Dict[str, np.ndarray] = {}
        self._last_action = None

    def reset(self) -> None:
        self._history = {}
        self._last_action = None

    def step(self, q_sdk, dq_sdk, quat_wxyz, gyro, cmd) -> np.ndarray:
        m = self.c.joint_ids_map
        cmd = np.clip(np.asarray(cmd, dtype=np.float32).reshape(-1), self.c.cmd_lo, self.c.cmd_hi)[None, :]
        ang_vel = np.asarray(gyro, dtype=np.float32).reshape(1, 3)
        w, x, y, z = (float(v) for v in quat_wxyz)
        quat_xyzw = np.array([[x, y, z, w]], dtype=np.float32)
        jp = np.asarray(q_sdk, dtype=np.float32)[m][None, :]
        jv = np.asarray(dq_sdk, dtype=np.float32)[m][None, :]

        if self._last_action is None:
            seeds = {
                "h_policy_velocity_height_commands": cmd,
                "h_policy_base_ang_vel": ang_vel,
                "h_policy_projected_gravity": projected_gravity_xyzw(quat_xyzw),
                "h_policy_joint_pos": jp - self.c.default_pos_policy[None, :],
                "h_policy_joint_vel": jv * self.c.joint_vel_scale,
                "h_policy_actions": np.zeros((1, 12), dtype=np.float32),
            }
            self._history = {
                p + "_in": np.repeat(v[None, :, :], self.c.history_length, axis=0).astype(np.float32)
                for p, v in seeds.items()
            }
            self._last_action = np.zeros((1, 12), dtype=np.float32)

        feeds = {
            "base_velocity": cmd,
            "robot_root_ang_vel_b": ang_vel,
            "robot_root_quat_w": quat_xyzw,
            "robot_joint_pos": jp,
            "robot_joint_vel": jv,
            "last_action_in": self._last_action,
        }
        feeds.update(self._history)
        result = dict(zip(self.output_names, self.session.run(self.output_names, feeds)))
        for in_name in self._history:
            self._history[in_name] = result[in_name[:-3] + "_out"]
        self._last_action = result["last_action_out"]
        self.last_gains = (result.get("joint_pos_kp_gains"), result.get("joint_pos_kd_gains"))

        legs = np.asarray(result["joint_pos"], dtype=np.float32).reshape(-1)
        self.raw_action = legs.copy()
        target = self.c.default_pos_sdk()
        target[self.c.action_joint_ids_map] = legs
        return target


def load_height_controller(policy_dir: str) -> HeightController:
    import onnxruntime

    contract = HeightContract.from_dir(policy_dir)
    session = onnxruntime.InferenceSession(
        os.path.join(policy_dir, "checkpoint.onnx"), providers=["CPUExecutionProvider"]
    )
    return HeightController(contract, session)


def height_from_stick(ry: float) -> float:
    """Right stick vertical: centred (or pushed up) = standing 0.72 m, pulled
    fully down = 0.40 m crouch, linear in between."""
    down = min(0.0, max(-1.0, float(ry)))
    return STANDING_HEIGHT + down * (STANDING_HEIGHT - float(CMD_LO[3]))
