"""A policy's neural-network architecture, described for the web's policy
info dock (José, 2026-12-05: "quiero ver la red neuronal que tiene la
family ... y los nombres de las entradas y salidas para ver qué
representan").

The layer sizes are read from the policy's own weights (train_checkpoint.pt,
else checkpoint.onnx, else a TorchScript checkpoint.pt), so the drawing is
the real network, not a config's intention. Input and output NAMES come
from the live env when the policy belongs to the task this driver is
running: observation terms (name, width per frame, history), the joint
names behind joint terms, the command channels, and the action joints.
For a policy of another task the layers are still shown; the names are
not guessed.

Shape of the result: see describe(). Everything is plain JSON for the
WebSocket.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

# What each observation term means, in words, for the drawing's legend.
TERM_DOC = {
    "command": "Operator command (the joystick): forward and side speed, turn rate, body height, hand grips.",
    "base_ang_vel": "Pelvis IMU gyroscope: how fast the body is rotating (rad/s).",
    "projected_gravity": "Which way is down, seen from the pelvis: the body's tilt.",
    "joint_pos": "Joint angles from the encoders, relative to the home pose (rad).",
    "joint_vel": "Joint speeds from the encoders (rad/s x 0.1).",
    "actions": "The policy's own previous output (efference copy: it knows what it just ordered).",
    "targets": "Two hand targets, one block per hand: x, y, z (m, pelvis heading frame) and magnitude 0..1.",
    "pelvis_gyro": "Pelvis IMU gyroscope (rad/s).",
    "pelvis_acc": "Pelvis IMU accelerometer (in g).",
    "pelvis_gravity": "Which way is down, from the pelvis IMU.",
    "torso_gyro": "Torso IMU gyroscope (rad/s).",
    "torso_acc": "Torso IMU accelerometer (in g).",
    "torso_gravity": "Which way is down, from the torso IMU.",
    "joint_angles": "Joint angles, -1 at the lower limit, 0 mid-range, +1 at the upper limit.",
    "touch": "Fingertip pressure (Revo 2 Touch), 0 = no contact, ~1 = firm grasp.",
    "base_lin_vel": "Pelvis linear velocity (m/s).",
    "phase": "Gait clock (sin, cos).",
    "gait_phase": "Gait clock per leg (sin, cos).",
}
COMMAND_LABELS = {
    "twist": ("vx", "vy", "wz", "height", "grip_left", "grip_right"),
    "targets": ("left_x", "left_y", "left_z", "left_magnitude",
                "right_x", "right_y", "right_z", "right_magnitude"),
}
XYZ = ("x", "y", "z")


def read_layers(policy_dir: Path) -> tuple[list, str]:
    """[{"in", "out"}] in forward order for the ACTOR, and where they came from."""
    ckpt = policy_dir / "train_checkpoint.pt"
    if ckpt.is_file():
        import torch
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = sd.get("actor_state_dict") or sd.get("model_state_dict") or {}
        ws = [(k, v) for k, v in sd.items() if k.endswith(".weight") and getattr(v, "dim", lambda: 0)() == 2
              and not k.startswith("critic")]
        ws.sort(key=lambda kv: [int(p) if p.isdigit() else p for p in kv[0].split(".")])
        if ws:
            return [{"in": int(v.shape[1]), "out": int(v.shape[0])} for _, v in ws], "train_checkpoint.pt"
    onnx_path = policy_dir / "checkpoint.onnx"
    if onnx_path.is_file():
        import onnx
        from onnx import numpy_helper
        m = onnx.load(str(onnx_path), load_external_data=False)
        inits = {i.name: i for i in m.graph.initializer}
        layers = []
        for n in m.graph.node:
            if n.op_type not in ("Gemm", "MatMul"):
                continue
            w = next((inits[i] for i in n.input[1:] if i in inits and len(inits[i].dims) == 2), None)
            if w is None:
                continue
            a, b = int(w.dims[0]), int(w.dims[1])
            trans = n.op_type == "Gemm" and any(at.name == "transB" and at.i == 1 for at in n.attribute)
            layers.append({"in": b, "out": a} if trans else {"in": a, "out": b})
        if layers:
            return layers, "checkpoint.onnx"
    jit = policy_dir / "checkpoint.pt"
    if jit.is_file():
        import torch
        try:
            mod = torch.jit.load(str(jit), map_location="cpu")
            layers = [{"in": int(p.shape[1]), "out": int(p.shape[0])}
                      for n, p in mod.named_parameters() if p.dim() == 2 and "critic" not in n]
            if layers:
                return layers, "checkpoint.pt (TorchScript)"
        except Exception:
            pass
    return [], "none"


def _activation(task: Optional[str]) -> str:
    try:
        from mjlab.tasks.registry import load_rl_cfg
        return str(load_rl_cfg(task).actor.activation).upper()
    except Exception:
        return "ELU"


def _term_labels(name: str, dim: int, cfg, env, action_joints: list) -> list:
    params = getattr(cfg, "params", {}) or {}
    if name in ("command", "targets") or getattr(cfg.func, "__name__", "") == "generated_commands":
        labels = COMMAND_LABELS.get(params.get("command_name", ""), ())
        if len(labels) == dim:
            return list(labels)
    asset_cfg = params.get("asset_cfg")
    names = getattr(asset_cfg, "joint_names", None)
    if isinstance(names, (list, tuple)) and len(names) == dim and all("*" not in n for n in names):
        return list(names)
    if dim == len(action_joints):
        return list(action_joints)
    if dim == 2 * len(action_joints):
        return [f"{j} {m}" for j in action_joints for m in ("agonist", "antagonist")]
    sensors = params.get("sensor_names")
    if sensors and len(sensors) == dim:
        return list(sensors)
    if dim == 3:
        return list(XYZ)
    return []


def describe(policy_dir: Path, policy_task: Optional[str], env=None, env_task: Optional[str] = None) -> dict:
    layers, source = read_layers(policy_dir)
    out = {"layers": layers, "weights_from": source, "activation": _activation(policy_task),
           "task": policy_task, "inputs": [], "outputs": [], "action": None, "names_available": False}
    if env is None or policy_task is None or policy_task != env_task:
        out["names_note"] = ("Input/output names are read from the running task; this policy belongs to "
                             f"{policy_task or 'an unknown task'}, the driver runs {env_task}.")
        return out

    am = env.action_manager
    term = am.get_term(am.active_terms[0])
    action_joints = list(getattr(term, "joint_names", None) or getattr(term, "target_names", []))
    om = env.observation_manager
    group = "actor" if "actor" in om.active_terms else next(iter(om.active_terms))
    cfgs = om._group_obs_term_cfgs[group]
    offset = 0
    for name, shape, cfg in zip(om.active_terms[group], om.group_obs_term_dim[group], cfgs):
        total = 1
        for s in shape:
            total *= int(s)
        hist = int(getattr(cfg, "history_length", 0) or 0) or 1
        per = total // hist
        out["inputs"].append({
            "name": name, "per_frame": per, "history": hist, "total": total, "offset": offset,
            "doc": TERM_DOC.get(name, ""), "labels": _term_labels(name, per, cfg, env, action_joints),
        })
        offset += total

    kind = type(term).__name__
    if kind.startswith("Antagonist"):
        out["outputs"] = [f"{j} {m}" for j in action_joints for m in ("agonist", "antagonist")]
        out["action"] = ("Two muscles per joint. Each output goes through a sigmoid (activation 0..1); "
                         "the joint target is mid-range + half-range x (agonist - antagonist): equal "
                         "activations hold the joint in the middle of its travel.")
    else:
        out["outputs"] = action_joints
        out["action"] = ("One output per joint: target angle = home pose + scale x output; a PD "
                         "controller in each motor follows that target.")
    out["names_available"] = True
    return out
