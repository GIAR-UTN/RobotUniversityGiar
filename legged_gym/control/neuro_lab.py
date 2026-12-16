"""Neuro lab: the policy's neurons, live, and the limb-shaking experiment.

José, 2026-12-12: "quiero ver cómo se activan las neuronas ... le vamos a sacudir
la mano, vamos a observar qué neuronas se agitan ... y las vamos a tender a
juntar". The plan and the panel's rules are in docs/neuro_lab_plan.md.

How it works:
- Every policy trained with mjlab is a plain MLP whose weights are in
  ``train_checkpoint.pt``. ShadowMLP runs those same weights on the same
  observation as the live backend, for env 0, and keeps every layer. The
  shadow's output is compared with the backend's action, so the drawing is
  provably the network that is driving.
- NeuroLab.on_tick() is called by ControlService.tick() once per control step.
  It does nothing while no lab page is open: the page's lab_poll() renews a
  lease of a few seconds.
- Stimuli are external forces on a body (``xfrc_applied``, world frame), the
  physical equivalent of grabbing a hand and moving it. They come ONLY from an
  experiment's protocol (experiments/<id>/experiment.json): José, 2026-12-12,
  "no quiero que se pueda seleccionar clicks al azar ... lo que estamos
  visualizando es un experimento". The page shows the protocol and each trial
  as it happens; it never sets a force by hand. Each force is written right
  before env.step(), recorded in the frame, and drawn as an arrow on the robot
  in the 3D view.
- An experiment run is a list of trials (rest, shake one body part along one
  axis, recover). It is recorded at full rate, saved under experiments/, and
  analysed by analyse_run(): which neurons answer to which body part, and an
  order of each layer that groups the neurons that fire together.

Everything here runs on the sim thread (ControlService's rule 3).
"""
from __future__ import annotations

import base64
import json
import math
import random
import re
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_DIR = REPO_ROOT / "experiments"

# Body parts a stimulus can act on, and the body names that stand for them, first match wins.
BODY_PARTS = {
    "left_hand": ("left_wrist_yaw_link", "left_hand_link", "left_wrist_roll_link", "left_elbow_link"),
    "right_hand": ("right_wrist_yaw_link", "right_hand_link", "right_wrist_roll_link", "right_elbow_link"),
    "left_foot": ("left_ankle_roll_link", "left_ankle_pitch_link"),
    "right_foot": ("right_ankle_roll_link", "right_ankle_pitch_link"),
    "pelvis": ("pelvis",),
}
PART_ORDER = tuple(BODY_PARTS)
# Default shake amplitude per part (N): enough to move it, little enough not to throw the robot.
DEFAULT_AMPLITUDE = {"left_hand": 25.0, "right_hand": 25.0, "left_foot": 40.0, "right_foot": 40.0, "pelvis": 60.0}
MAX_FORCE = 250.0
AXES = ("x", "y", "z")
# An experiment's protocol: the only source of stimuli. The page shows it, it never edits it
# (experiments/<id>/experiment.json "protocol" overrides these defaults).
DEFAULT_PROTOCOL = {"parts": list(("left_hand", "right_hand", "left_foot", "right_foot", "pelvis")),
                    "axes": ["x", "y", "z"], "repeats": 2, "rest_s": 1.5, "shake_s": 2.0, "recover_s": 1.5,
                    "frequency": 2.5, "amplitudes": dict(DEFAULT_AMPLITUDE), "seed": 1,
                    # "push": a sine force on the body. "pin": the body is grabbed where it is (a spring
                    # to a point) and that point is moved along a sine, amplitude_m, with the robot still.
                    "stimulus": "push", "pin": {"amplitude_m": 0.08, "stiffness": 400.0, "damping": 30.0},
                    "still": False}
DEFAULT_EXPERIMENT = {"id": "limb-shaking", "title": "Limb shaking", "kind": "investigation",
                      "question": "Which neurons answer when one limb is shaken, and do they group into modules?"}
ARROW_M_PER_N = 0.02  # the force arrow drawn on the robot in the 3D view: 1 m per 50 N
LEASE_S = 10.0  # the page polls ~10x/s; a stalled tab keeps recording this long
RING_FRAMES = 3000  # 60 s at 50 Hz
MAX_FRAMES_PER_POLL = 400


def _act_fn(name: str):
    name = (name or "elu").lower()
    if name == "relu":
        return lambda x: np.maximum(x, 0.0)
    if name == "tanh":
        return np.tanh
    if name in ("identity", "none", "linear"):
        return lambda x: x
    return lambda x: np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))  # ELU, alpha 1


class ShadowMLP:
    """The actor MLP of a train_checkpoint.pt, in numpy, keeping every layer."""

    def __init__(self, path: Path, activation: str = "elu"):
        import torch
        sd = torch.load(path, map_location="cpu", weights_only=False)
        actor = sd.get("actor_state_dict") or sd.get("model_state_dict") or {}
        layers = []
        for key, val in actor.items():
            m = re.match(r"^(?:actor\.|mlp\.)?(\d+)\.weight$", key) or re.match(r"^(?:actor|mlp)\.(\d+)\.weight$", key)
            if m is None or getattr(val, "dim", lambda: 0)() != 2:
                continue
            bias = actor.get(key[:-len("weight")] + "bias")
            layers.append((int(m.group(1)), val.float().numpy(), None if bias is None else bias.float().numpy()))
        if not layers:
            raise ValueError(f"no actor MLP weights in {path}")
        layers.sort(key=lambda t: t[0])
        self.weights = [w for _, w, _ in layers]
        self.biases = [b if b is not None else np.zeros(w.shape[0], np.float32) for _, w, b in layers]
        mean = actor.get("obs_normalizer._mean") if "obs_normalizer._mean" in actor else actor.get("actor_obs_normalizer._mean")
        std = actor.get("obs_normalizer._std") if "obs_normalizer._std" in actor else actor.get("actor_obs_normalizer._std")
        self.norm = None
        if mean is not None and std is not None:
            self.norm = (mean.float().numpy().reshape(-1), std.float().numpy().reshape(-1) + 1e-2)
        self.act = _act_fn(activation)
        self.activation = activation.upper()
        self.sizes = [self.weights[0].shape[1]] + [w.shape[0] for w in self.weights]

    def forward(self, obs: np.ndarray) -> list:
        """[input, hidden_1 (after activation), ..., output] for one observation vector."""
        x = obs.astype(np.float32)
        out = [x]
        if self.norm is not None:
            x = (x - self.norm[0]) / self.norm[1]
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = w @ x + b
            if i < len(self.weights) - 1:
                x = self.act(x)
            out.append(x)
        return out


def _q8(vec: np.ndarray) -> tuple:
    """8-bit quantization with the vector's own scale: (base64 int8, scale)."""
    scale = float(np.max(np.abs(vec))) if vec.size else 0.0
    if not math.isfinite(scale) or scale <= 0:
        return base64.b64encode(np.zeros(vec.size, np.int8).tobytes()).decode(), 0.0
    q = np.clip(np.round(vec / scale * 127.0), -127, 127).astype(np.int8)
    return base64.b64encode(q.tobytes()).decode(), scale


def _q16(vec: np.ndarray) -> tuple:
    """The same in 16 bits: (base64 int16, scale, 16). For the sensors and the orders, drawn over
    time: one scale holds accelerations (10) and joint angles (0.1), and 8 bits made steps of those."""
    scale = float(np.max(np.abs(vec))) if vec.size else 0.0
    if not math.isfinite(scale):  # NaN is not JSON: the page would drop the whole answer
        vec, scale = np.zeros(vec.size), 0.0
    q = np.round(vec / (scale or 1.0) * 32767.0).astype("<i2")
    return base64.b64encode(q.tobytes()).decode(), scale, 16


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48] or "experiment"


def _folder_name(name: str) -> str:
    """A policy or an experiment named by a client, safe to join to a path."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", str(name or "")) or str(name).startswith("."):
        raise ValueError(f"bad name {name!r}")
    return str(name)


class NeuroLab:
    def __init__(self, service):
        self.service = service
        self.lease_until = 0.0
        self.k = 0
        self.frames: deque = deque(maxlen=RING_FRAMES)
        self._shadow: dict = {}
        self._shadow_err: dict = {}
        self._bodies: Optional[dict] = None
        self.viser = None               # the driver's viser server, for the force arrow (optional)
        self.viser_viewer = None        # mjlab's viewer: its scene (built in run()) shifts every body
        self._arrow_on = False
        self.sel_joint: Optional[int] = None  # joint picked in the page's network (index in the action order)
        self._can_handles: list = []
        self.shake: Optional[dict] = None
        self.experiment: Optional[dict] = None
        self.check = {"max_abs_err": None, "policy": None}
        self._last_ep_step = 0
        # the pulse: one instance of what a training env lives through (an order, an experiment trial,
        # an episode). The page's charts start at 0 with each pulse and clear when the next begins.
        self._pulse_key = None
        self._pulse_id = 0
        self._pulse_t0 = 0.0
        self._pulse_label = ""

    # ---- environment access ----
    @property
    def env(self):
        return getattr(self.service.adapter, "env", None)

    def step_dt(self) -> float:
        env = self.env
        return float(getattr(env, "step_dt", 0.02)) if env is not None else 0.02

    def _robot(self):
        env = self.env
        try:
            return env.scene["robot"]
        except Exception:  # noqa: BLE001
            return None

    def bodies(self) -> dict:
        """part -> (body index in the robot entity, body name), for the parts this robot has."""
        if self._bodies is None:
            self._bodies = {}
            robot = self._robot()
            names = list(getattr(robot, "body_names", ()) or ())
            for part, cands in BODY_PARTS.items():
                for c in cands:
                    if c in names:
                        self._bodies[part] = (names.index(c), c)
                        break
        return self._bodies

    def _heading(self) -> float:
        robot = self._robot()
        try:
            q = robot.data.root_link_quat_w[0].detach().cpu().numpy()  # w, x, y, z
            w, x, y, z = (float(v) for v in q)
            return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        except Exception:  # noqa: BLE001
            return 0.0

    # ---- the policy's shadow network ----
    def shadow(self, name: str) -> Optional[ShadowMLP]:
        path = REPO_ROOT / "policies" / _folder_name(name) / "train_checkpoint.pt"
        at = path.stat().st_mtime if path.is_file() else None
        if name in self._shadow and self._shadow[name][0] == at:
            return self._shadow[name][1]
        while len(self._shadow) >= 8:
            self._shadow.pop(next(iter(self._shadow)))
        net = None
        if path.is_file():
            try:
                from legged_gym.control.architecture import _activation
                task = None
                meta = path.parent / "meta.json"
                if meta.is_file():
                    task = json.loads(meta.read_text()).get("task")
                net = ShadowMLP(path, _activation(task))
            except Exception as e:  # noqa: BLE001
                self._shadow_err[name] = str(e)
        else:
            self._shadow_err[name] = "no train_checkpoint.pt (an ONNX-only or imported policy has no readable layers)"
        self._shadow[name] = (at, net)
        return net

    # ---- per control step ----
    def active(self) -> bool:
        return time.time() < self.lease_until or self.experiment is not None and self.experiment.get("state") == "running"

    def on_tick(self, obs, action, policy_name: str) -> None:
        self.k += 1
        if not self.active():
            if self.shake:
                self.shake = None
                self._write_forces({})
            if self._can_handles:  # nobody looks any more: the can does not stay behind in the air
                self._remove_can()
            return
        dt = self.step_dt()
        t = self.k * dt
        env = self.env
        ep_step = int(env.episode_length_buf[0]) if env is not None and hasattr(env, "episode_length_buf") else 0
        reset = ep_step < self._last_ep_step
        self._last_ep_step = ep_step

        if self.experiment is not None and self.experiment.get("state") == "running":
            self._experiment_tick(t, reset)
        self._pulse_tick(t, reset)
        forces, stim = self._forces(t)
        self._write_forces(forces)
        self._draw_can()

        layers = None
        net = self.shadow(policy_name)
        if net is not None and obs is not None:
            o = obs[0].detach().float().cpu().numpy()
            if o.size == net.sizes[0]:
                layers = net.forward(o)
                if action is not None:
                    a = action[0].detach().float().cpu().numpy()
                    if a.size == layers[-1].size:
                        err = float(np.max(np.abs(a - layers[-1])))
                        c = self.check
                        c["policy"] = policy_name
                        c["max_abs_err"] = err if c["max_abs_err"] is None else 0.98 * c["max_abs_err"] + 0.02 * err

        rew = {}
        rm = getattr(env, "reward_manager", None)
        if rm is not None and hasattr(rm, "get_active_iterable_terms"):
            try:
                for name, vals in rm.get_active_iterable_terms(0):
                    rew[name] = round(float(vals[0]), 5)
            except Exception:  # noqa: BLE001
                pass
        cmd = None
        if hasattr(self.service.adapter, "command"):
            try:
                cmd = [round(float(v), 4) for v in self.service.adapter.command]
            except Exception:  # noqa: BLE001
                cmd = None
        frame = {"k": self.k, "t": round(t, 4), "ep": round(ep_step * dt, 3), "reset": reset,
                 "pulse": self._pulse_id, "pt": round(t - self._pulse_t0, 4), "pl": self._pulse_label,
                 "policy": policy_name, "rew": rew, "cmd": cmd, "stim": stim, "layers": layers}
        self.frames.append(frame)
        exp = self.experiment
        if exp is not None and exp.get("state") == "running" and layers is not None:
            exp["_rec"].append((t, ep_step * dt, [x.astype(np.float16) for x in layers], rew, stim))

    def _pulse_tick(self, t: float, reset: bool) -> None:
        e = self.experiment
        key, label = None, ""
        if e is not None and e.get("state") == "running":
            i = min(e["i"], len(e["trials"]) - 1)
            key = ("trial", e["run_id"], e["i"])
            label = f"trial {e['i'] + 1}/{len(e['trials'])} · {e['trials'][i]['label']}"
        else:
            r = getattr(self.service.adapter, "_random", None)
            if isinstance(r, dict) and r.get("n") is not None:
                key, label = ("order", r["n"]), f"point {r['n']}"
        if reset or key != self._pulse_key or self._pulse_id == 0:
            self._pulse_id += 1
            self._pulse_t0 = t
            self._pulse_key = key
            self._pulse_label = label or "episode"

    # ---- stimuli ----
    def _forces(self, t: float) -> tuple:
        """{part: world force xyz} for this step, and the stimulus record for the frame."""
        heading = self._heading()
        ch, sh = math.cos(heading), math.sin(heading)
        local = {}
        label = None
        s = self.shake
        if s is not None:
            if t < s["t0"]:
                pass
            elif t > s["t0"] + s["dur"]:
                self.shake = None
            elif s.get("mode") == "pin":
                f = self._pin_force(s, t, ch, sh)
                if f is not None:
                    local[s["part"]] = f
                    label = s["label"]
            else:
                v = s["amp"] * math.sin(2 * math.pi * s["freq"] * (t - s["t0"]))
                f = local.get(s["part"], [0.0, 0.0, 0.0])
                f[AXES.index(s["axis"])] += v
                local[s["part"]] = f
                label = s["label"]
        forces = {}
        stim = None
        for part, (fx, fy, fz) in local.items():
            forces[part] = (ch * fx - sh * fy, sh * fx + ch * fy, fz)
        if local:
            stim = {"label": label, "f": {p: [round(v, 2) for v in f] for p, f in local.items()}}
        return forces, stim

    def _pin_force(self, s: dict, t: float, ch: float, sh: float):
        """The hand is pinned where it was when the trial began and that pin moves along a sine:
        a spring-damper pulls the body to the moving pin. Returns the force in the robot's
        heading frame (x ahead, y left, z up), or None if the body can't be read."""
        robot = self._robot()
        try:
            bi = self.bodies()[s["part"]][0]
            pos = robot.data.body_link_pos_w[0, bi].detach().cpu().numpy().astype(np.float64)
            vel = robot.data.body_link_lin_vel_w[0, bi].detach().cpu().numpy().astype(np.float64)
        except Exception:  # noqa: BLE001
            return None
        if s.get("anchor") is None:
            s["anchor"] = pos.copy()
        d_local = np.zeros(3)
        d_local[AXES.index(s["axis"])] = s["pin_amp"] * math.sin(2 * math.pi * s["freq"] * (t - s["t0"]))
        d_world = np.array([ch * d_local[0] - sh * d_local[1], sh * d_local[0] + ch * d_local[1], d_local[2]])
        f = s["k"] * (s["anchor"] + d_world - pos) - s["c"] * vel
        n = float(np.linalg.norm(f))
        if n > MAX_FORCE:
            f *= MAX_FORCE / n
        return [ch * f[0] + sh * f[1], -sh * f[0] + ch * f[1], float(f[2])]  # back to the heading frame

    def _write_forces(self, forces: dict) -> None:
        robot = self._robot()
        bodies = self.bodies()
        if robot is None or not bodies:
            return
        self._draw_arrow(robot, bodies, forces)
        import torch
        ids = [bodies[p][0] for p in PART_ORDER if p in bodies]
        parts = [p for p in PART_ORDER if p in bodies]
        dev = robot.data.root_link_quat_w.device
        f = torch.zeros((1, len(ids), 3), device=dev)
        for i, p in enumerate(parts):
            if p in forces:
                f[0, i] = torch.tensor(forces[p], device=dev)
        try:
            robot.write_external_wrench_to_sim(f, torch.zeros_like(f), env_ids=torch.tensor([0], device=dev), body_ids=ids)
        except Exception:  # noqa: BLE001 - a viewer aid must never break the sim loop
            pass

    def start_shake(self, part: str, axis: str = "x", amplitude: Optional[float] = None,
                    frequency: float = 2.5, duration: float = 2.0, label: Optional[str] = None,
                    pin: Optional[dict] = None) -> dict:
        if part not in self.bodies():
            raise ValueError(f"unknown body part {part!r}; this robot has {sorted(self.bodies())}")
        if axis not in AXES:
            raise ValueError("axis must be x, y or z")
        amp = DEFAULT_AMPLITUDE.get(part, 30.0) if amplitude is None else max(0.0, min(MAX_FORCE, float(amplitude)))
        t0 = (self.k + 1) * self.step_dt()
        self.shake = {"part": part, "axis": axis, "amp": amp, "freq": float(frequency), "dur": float(duration),
                      "t0": t0, "label": label or f"{part} {axis}"}
        if pin is not None:
            self.shake.update(mode="pin", anchor=None, pin_amp=float(pin.get("amplitude_m", 0.08)),
                              k=float(pin.get("stiffness", 400.0)), c=float(pin.get("damping", 30.0)))
        return {k: v for k, v in self.shake.items() if k != "anchor"}

    def _draw_arrow(self, robot, bodies: dict, forces: dict) -> None:
        """The stimulus, drawn where it acts: an arrow from the pushed body, in the 3D view."""
        if self.viser is None:
            return
        try:
            if not forces:
                if self._arrow_on:
                    self.viser.scene.add_arrows("/neuro_lab/force", points=np.zeros((1, 2, 3), np.float32),
                                                colors=(255, 122, 61), visible=False)
                    self._arrow_on = False
                return
            if self.k % 2:  # 25 Hz is plenty for the eye
                return
            pos = robot.data.body_link_pos_w[0].detach().cpu().numpy()
            offset = getattr(getattr(self.viser_viewer, "_scene", None), "_scene_offset", None)
            if offset is not None:
                pos = pos + np.asarray(offset, np.float32).reshape(1, 3)
            segs = []
            for part, f in forces.items():
                p0 = pos[bodies[part][0]]
                segs.append([p0, p0 + np.asarray(f) * ARROW_M_PER_N])
            self.viser.scene.add_arrows("/neuro_lab/force", points=np.asarray(segs, np.float32),
                                        colors=(255, 122, 61), shaft_radius=0.018, head_radius=0.05,
                                        head_length=0.09)
            self._arrow_on = True
        except Exception as e:  # noqa: BLE001 - a viewer aid must never break the sim loop
            print(f"[neuro_lab] force arrow disabled: {type(e).__name__}: {e}", flush=True)
            self.viser = None

    # ---- one joint, shown as a can on the robot ----
    def _action_term(self):
        am = getattr(self.env, "action_manager", None)
        if am is None:
            return None
        for n in list(getattr(am, "active_terms", []) or []):
            term = am.get_term(n)
            if hasattr(term, "joint_ids"):
                return term
        return None

    def joints(self) -> dict:
        """The action's joints in policy order, and whether each joint has two muscles."""
        term = self._action_term()
        robot = self._robot()
        if term is None or robot is None:
            return {"joints": [], "antagonist": False}
        names = list(getattr(term, "joint_names", None) or [robot.joint_names[int(i)] for i in term.joint_ids])
        return {"joints": names, "antagonist": hasattr(term, "activations")}

    def select_joint(self, joint: Optional[int]) -> dict:
        n = len(self.joints()["joints"])
        self.sel_joint = None if joint is None or not (0 <= int(joint) < n) else int(joint)
        if self.sel_joint is None:
            self._remove_can()
        return {"joint": self.sel_joint, **self.joint_state()}

    def joint_state(self) -> dict:
        """The selected joint's muscle activations (agonist, antagonist) and position in its range."""
        if self.sel_joint is None:
            return {}
        term = self._action_term()
        robot = self._robot()
        j = self.sel_joint
        info = self.joints()
        out = {"index": j, "name": info["joints"][j], "antagonist": info["antagonist"]}
        try:
            if info["antagonist"]:
                a = term.activations[0, j].detach().float().cpu().numpy()
                out["agonist"], out["antagonist_act"] = float(a[0]), float(a[1])
            jid = int(term.joint_ids[j])
            lim = robot.data.soft_joint_pos_limits[0, jid].detach().float().cpu().numpy()
            q = float(robot.data.joint_pos[0, jid])
            out["pos"], out["lower"], out["upper"] = q, float(lim[0]), float(lim[1])
            out["pos_frac"] = float((q - lim[0]) / max(1e-6, lim[1] - lim[0]))
        except Exception:  # noqa: BLE001
            pass
        return out

    def _joint_frame(self, name: str):
        """World anchor and axis of a joint (mujoco xanchor/xaxis), or None."""
        env = self.env
        model = env.sim.mj_model
        jid = None
        for cand in (name, f"robot/{name}"):
            try:
                jid = model.joint(cand).id
                break
            except Exception:  # noqa: BLE001
                continue
        if jid is None:
            for i in range(model.njnt):
                if model.joint(i).name.endswith(name):
                    jid = i
                    break
        if jid is None:
            return None
        data = env.sim.data
        anchor = np.asarray(data.xanchor[0, jid].cpu().numpy(), np.float64)
        axis = np.asarray(data.xaxis[0, jid].cpu().numpy(), np.float64)
        return anchor, axis / max(1e-9, float(np.linalg.norm(axis)))

    def _remove_can(self) -> None:
        for h in self._can_handles:
            try:
                h.remove()
            except Exception:  # noqa: BLE001
                pass
        self._can_handles = []

    @staticmethod
    def _wedge_mesh(a0: float, a1: float, R: float, H: float):
        """A pie wedge from angle a0 to a1, extruded along local z from -H/2 to H/2."""
        n = max(2, int(np.ceil(abs(a1 - a0) / (2 * np.pi) * 48)) + 1)
        ang = np.linspace(a0, a1, n)
        ring = np.stack([R * np.cos(ang), R * np.sin(ang)], 1)
        bot = np.concatenate([[[0.0, 0.0]], ring])
        verts = np.concatenate([np.c_[bot, np.full(n + 1, -H / 2)], np.c_[bot, np.full(n + 1, H / 2)]])
        m = n + 1
        f = []
        for i in range(1, n):
            f += [[0, i + 1, i], [m, m + i, m + i + 1]]               # bottom, top caps
            f += [[i, i + 1, m + i + 1], [i, m + i + 1, m + i]]       # outer wall
        f += [[0, 1, m + 1], [0, m + 1, m], [0, m, m + n], [0, m + n, n]]  # the two cut faces
        return verts.astype(np.float32), np.asarray(f, np.int32)

    def _draw_can(self) -> None:
        """A can on the joint, along its axis, cut like an extruded pie chart: the green wedge
        is the agonist's share of the two muscles' activation (pulls toward the upper limit),
        the red wedge the antagonist's (toward the lower), a white ribbon between them.
        A one-motor joint shows where it sits in its range instead."""
        if self.viser is None or self.sel_joint is None or self.k % 4:
            return
        try:
            st = self.joint_state()
            fr = self._joint_frame(st["name"])
            if fr is None:
                return
            anchor, axis = fr
            offset = getattr(getattr(self.viser_viewer, "_scene", None), "_scene_offset", None)
            if offset is not None:
                anchor = anchor + np.asarray(offset, np.float64).reshape(3)
            if st.get("antagonist") and "agonist" in st:
                ag, an = st["agonist"], st["antagonist_act"]
                green = ag / max(1e-6, ag + an)
            else:
                green = min(1.0, max(0.0, st.get("pos_frac", 0.5)))
            green = min(1.0, max(0.0, float(green)))
            H, R = 0.12, 0.05
            # local frame: z = joint axis, x = the world-up direction projected off the axis
            z = axis
            ref = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            x = ref - np.dot(ref, z) * z
            x /= max(1e-9, float(np.linalg.norm(x)))
            y = np.cross(z, x)
            rot = np.stack([x, y, z], 1)  # columns
            w = 1.0 + rot[0, 0] + rot[1, 1] + rot[2, 2]
            if w > 1e-6:
                qw = np.sqrt(w) / 2
                q = np.array([qw, (rot[2, 1] - rot[1, 2]) / (4 * qw), (rot[0, 2] - rot[2, 0]) / (4 * qw),
                              (rot[1, 0] - rot[0, 1]) / (4 * qw)])
            else:  # 180 degree turn: fall back through scipy-free branch
                i = int(np.argmax(np.diag(rot)))
                j, k = (i + 1) % 3, (i + 2) % 3
                sq = np.sqrt(max(1e-12, 1.0 + rot[i, i] - rot[j, j] - rot[k, k])) * 2
                qv = np.zeros(3)
                qv[i] = sq / 4
                qv[j] = (rot[j, i] + rot[i, j]) / sq
                qv[k] = (rot[k, i] + rot[i, k]) / sq
                q = np.array([(rot[k, j] - rot[j, k]) / sq, *qv])
            wxyz = tuple(float(v) for v in q / np.linalg.norm(q))
            pos = tuple(float(v) for v in anchor)
            ga = 2 * np.pi * green
            sc = self.viser.scene
            self._remove_can()
            hs = []
            if green > 1e-3:
                vg, fg = self._wedge_mesh(0.0, ga, R, H)
                hs.append(sc.add_mesh_simple("/neuro_lab/can_green", vg, fg, color=(60, 200, 90),
                                             flat_shading=True, side="double", wxyz=wxyz, position=pos))
            if green < 1 - 1e-3:
                vr, frd = self._wedge_mesh(ga, 2 * np.pi, R, H)
                hs.append(sc.add_mesh_simple("/neuro_lab/can_red", vr, frd, color=(225, 60, 50),
                                             flat_shading=True, side="double", wxyz=wxyz, position=pos))
            if 1e-3 < green < 1 - 1e-3:  # the ribbon: two white sheets on the cuts, a bit proud
                rr, hh = R * 1.06, H * 1.04
                rv, rf = [], []
                for ang in (0.0, ga):
                    c, s_ = np.cos(ang) * rr, np.sin(ang) * rr
                    b = len(rv)
                    rv += [[0, 0, -hh / 2], [c, s_, -hh / 2], [c, s_, hh / 2], [0, 0, hh / 2]]
                    rf += [[b, b + 1, b + 2], [b, b + 2, b + 3]]
                hs.append(sc.add_mesh_simple("/neuro_lab/can_ribbon", np.asarray(rv, np.float32),
                                             np.asarray(rf, np.int32), color=(245, 245, 245),
                                             side="double", wxyz=wxyz, position=pos))
            short = st["name"].replace("_joint", "")
            hs.append(sc.add_label("/neuro_lab/can_label", f"{short} {round(100 * green)}%",
                                   position=tuple(float(v) for v in anchor + np.array([0.0, 0.0, 0.12]))))
            self._can_handles = hs
        except Exception as e:  # noqa: BLE001 - a viewer aid must never break the sim loop
            print(f"[neuro_lab] joint can disabled: {type(e).__name__}: {e}", flush=True)
            self.sel_joint = None

    @staticmethod
    def describe_rewards(terms) -> list:
        """(name, term config) pairs, of the running task or of a stage about to be trained, as
        the page shows them."""
        out = []
        for n, cfg in terms:
            func = getattr(cfg, "func", None)
            params = getattr(cfg, "params", None) or {}
            inner = params.get("func")  # wrappers such as unless_pointing(func=...)
            doc = (getattr(inner, "__doc__", None) or getattr(func, "__doc__", None) or "").strip()
            first = " ".join(doc.split("\n\n")[0].split()) if doc else ""
            if inner is not None and getattr(func, "__name__", ""):
                first += f" (only while {func.__name__.replace('_', ' ')})" if func.__name__.startswith("unless") else ""
            out.append({"name": n, "weight": float(getattr(cfg, "weight", 0.0) or 0.0),
                        "func": getattr(inner or func, "__name__", None),
                        "params": {k: v for k, v in params.items() if isinstance(v, (int, float, str, bool))},
                        "doc": first})
        return out

    # ---- the page's calls ----
    def poll(self, since: int = 0) -> dict:
        self.lease_until = time.time() + LEASE_S
        out = []
        for fr in self.frames:
            if fr["k"] <= since:
                continue
            enc = None
            if fr["layers"] is not None:
                ends = (0, len(fr["layers"]) - 1)
                enc = [_q16(x) if i in ends else _q8(x) for i, x in enumerate(fr["layers"])]
            out.append({**{k: v for k, v in fr.items() if k != "layers"}, "layers": enc})
            if len(out) >= MAX_FRAMES_PER_POLL:
                break
        return {"frames": out, "k": self.k, "dt": self.step_dt(), "check": dict(self.check),
                "joint": self.joint_state() if self.sel_joint is not None else None,
                "experiment": self.experiment_status(brief=True)}

    def info(self, name: str) -> dict:
        net = self.shadow(name)
        arch = None
        try:
            arch = self.service.get_policy_architecture(name)
        except Exception:  # noqa: BLE001
            arch = None
        return {
            "name": name, "available": net is not None, "reason": self._shadow_err.get(name),
            "sizes": net.sizes if net else [], "activation": net.activation if net else None,
            "dt": self.step_dt(), "parts": [p for p in PART_ORDER if p in self.bodies()],
            "part_bodies": {p: b[1] for p, b in self.bodies().items()},
            "default_amplitude": DEFAULT_AMPLITUDE, "max_force": MAX_FORCE, "arch": arch,
            "active": getattr(self.service.supervisor, "active_name", None),
            **self.joints(),
        }

    def weights(self, name: str) -> Optional[dict]:
        """Every weight matrix, int8 with one scale per row (out x in), for the page's messages."""
        net = self.shadow(name)
        if net is None:
            return None
        layers = []
        for w in net.weights:
            scale = np.max(np.abs(w), axis=1)
            scale[scale <= 0] = 1.0
            q = np.clip(np.round(w / scale[:, None] * 127.0), -127, 127).astype(np.int8)
            layers.append({"out": int(w.shape[0]), "in": int(w.shape[1]),
                           "q": base64.b64encode(q.tobytes()).decode(),
                           "scale": [round(float(s), 6) for s in scale]})
        return {"sizes": net.sizes, "layers": layers}

    # ---- experiments ----
    def definition(self, experiment_id: Optional[str] = None) -> dict:
        """The experiment as the page shows it: question, protocol and the planned trial schedule."""
        doc = load_definition(experiment_id or DEFAULT_EXPERIMENT["id"])
        proto = doc["protocol"]
        proto["parts"] = [p for p in proto["parts"] if p in self.bodies()] or proto["parts"]
        return {**doc, "schedule": plan_trials(proto)}

    def start_experiment(self, experiment_id: Optional[str] = None, **overrides) -> dict:
        """Run the experiment's own protocol (experiment.json). `overrides` exist for scripts and
        tests; the page never sends any."""
        policy = getattr(self.service.supervisor, "active_name", None)
        if self.shadow(policy) is None:
            raise ValueError(f"policy {policy!r} has no readable layers: {self._shadow_err.get(policy)}")
        if self.experiment is not None and self.experiment.get("state") == "running":
            raise ValueError("an experiment is already running")
        doc = self.definition(experiment_id)
        proto = {**doc["protocol"], **{k: v for k, v in overrides.items() if k in DEFAULT_PROTOCOL}}
        proto["parts"] = [p for p in proto["parts"] if p in self.bodies()]
        proto["axes"] = [a for a in proto["axes"] if a in AXES]
        if not proto["parts"] or not proto["axes"]:
            raise ValueError("no body part or axis to shake")
        if proto.get("still"):
            self._hold_still()
        now = datetime.now()
        self.lease_until = time.time() + LEASE_S
        self.experiment = {
            "id": doc["id"], "title": doc["title"], "question": doc.get("question", ""), "policy": policy,
            "task": self.service.task_name, "state": "running",
            "run_id": now.strftime("%Y%m%d-%H%M%S"), "started": now.isoformat(timespec="seconds"),
            "protocol": proto,
            "trials": [{"part": tr["part"], "axis": tr["axis"], "label": tr["label"], "valid": True}
                       for tr in plan_trials(proto)],
            "i": 0, "phase": "rest", "phase_t0": None, "_rec": [], "result": None,
        }
        return self.experiment_status()

    def _hold_still(self) -> None:
        """The robot stands still for the whole run: no random points, no hand orders, no velocity."""
        svc = self.service
        for call in (lambda: svc.set_random_points(False), lambda: svc.set_hand_point("both"),
                     lambda: svc.set_command(0.0, 0.0, 0.0)):
            try:
                call()
            except Exception:  # noqa: BLE001 - not every family has these
                pass

    def stop_all(self) -> None:
        """No protocol, no force on the robot."""
        self.stop_experiment()
        if self.shake:
            self.shake = None
            self._write_forces({})

    def stop_experiment(self) -> dict:
        if self.experiment is not None and self.experiment.get("state") == "running":
            self.experiment["state"] = "stopped"
            self.shake = None
            self._finish(save=len(self.experiment["_rec"]) > 0)
        return self.experiment_status()

    def _experiment_tick(self, t: float, reset: bool) -> None:
        e = self.experiment
        p = e["protocol"]
        if e["phase_t0"] is None:
            e["phase_t0"] = t
        tr = e["trials"][e["i"]]
        if reset and e["phase"] != "rest":
            tr["valid"] = False
            tr["note"] = "episode reset (fall or timeout) during the trial"
        elapsed = t - e["phase_t0"]
        if e["phase"] == "rest" and elapsed >= p["rest_s"]:
            tr["rest"] = [e["phase_t0"], t]
            e["phase"], e["phase_t0"] = "shake", t
            self.start_shake(tr["part"], tr["axis"], p["amplitudes"].get(tr["part"]), p["frequency"],
                             p["shake_s"], label=tr["label"], pin=p.get("pin") if p.get("stimulus") == "pin" else None)
        elif e["phase"] == "shake" and elapsed >= p["shake_s"]:
            tr["shake"] = [e["phase_t0"], t]
            e["phase"], e["phase_t0"] = "recover", t
        elif e["phase"] == "recover" and elapsed >= p["recover_s"]:
            tr["recover"] = [e["phase_t0"], t]
            e["i"] += 1
            e["phase"], e["phase_t0"] = "rest", t
            if e["i"] >= len(e["trials"]):
                e["state"] = "done"
                self._finish(save=True)

    def _finish(self, save: bool) -> None:
        e = self.experiment
        rec = e.pop("_rec")
        e["_rec"] = []
        e["ended"] = datetime.now().isoformat(timespec="seconds")
        if not save or not rec:
            return
        t = np.array([r[0] for r in rec], np.float64)
        n_layers = len(rec[0][2])
        layers = [np.stack([r[2][i] for r in rec]) for i in range(n_layers)]
        trials = [tr for tr in e["trials"] if "shake" in tr]
        result = analyse_run(t, layers, trials, e["protocol"]["parts"])
        exp_dir = EXPERIMENTS_DIR / e["id"]
        run_dir = exp_dir / "runs"
        run_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(run_dir / f"{e['run_id']}.npz", t=t, ep=np.array([r[1] for r in rec], np.float32),
                            **{f"layer_{i}": x for i, x in enumerate(layers)},
                            reward_terms=np.array(json.dumps([r[3] for r in rec])),
                            stim=np.array(json.dumps([r[4] for r in rec])))
        (run_dir / f"{e['run_id']}.json").write_text(json.dumps(
            {k: v for k, v in e.items() if not k.startswith("_") and k != "result"} | {"result": result}, indent=1))
        e["result"] = result
        self._update_experiment_file(exp_dir, e)

    def _update_experiment_file(self, exp_dir: Path, e: dict) -> None:
        path = exp_dir / "experiment.json"
        doc = json.loads(path.read_text()) if path.is_file() else {
            "id": e["id"], "title": e["title"], "kind": "investigation", "family": e["task"],
            "question": e.get("question") or "Which neurons answer when one limb is shaken, and do they group?",
            "created": e["started"], "protocol": e["protocol"], "runs": [], "labels": {},
        }
        doc["updated"] = e["ended"]
        doc.setdefault("policies", [])
        if e["policy"] not in doc["policies"]:
            doc["policies"].append(e["policy"])
        valid = sum(1 for tr in e["trials"] if tr.get("valid") and "shake" in tr)
        doc["runs"].append({"run_id": e["run_id"], "policy": e["policy"], "state": e["state"],
                            "trials": len(e["trials"]), "valid_trials": valid,
                            "file": f"runs/{e['run_id']}.npz", "protocol": e["protocol"]})
        path.write_text(json.dumps(doc, indent=1))

    def experiment_status(self, brief: bool = False) -> Optional[dict]:
        e = self.experiment
        if e is None:
            return None
        out = {k: v for k, v in e.items() if not k.startswith("_") and (not brief or k not in ("result", "trials"))}
        out["n_trials"] = len(e["trials"])
        out["phase_elapsed"] = None if e.get("phase_t0") is None else round(self.k * self.step_dt() - e["phase_t0"], 3)
        if brief and e.get("result") is not None:
            out["has_result"] = True
        return out


def plan_trials(proto: dict) -> list:
    """The trial order and the nominal start of each phase, seconds from the run's start. The same
    seed always gives the same order, so the page can show the schedule before the run."""
    trials = [(p, a) for p in proto["parts"] for a in proto["axes"]] * max(1, min(50, int(proto["repeats"])))
    random.Random(proto.get("seed")).shuffle(trials)
    period = proto["rest_s"] + proto["shake_s"] + proto["recover_s"]
    amps = proto.get("amplitudes", {})
    return [{"part": p, "axis": a, "label": f"{p} {a}", "amplitude": amps.get(p, DEFAULT_AMPLITUDE.get(p, 30.0)),
             "t_rest": round(i * period, 3), "t_shake": round(i * period + proto["rest_s"], 3),
             "t_recover": round(i * period + proto["rest_s"] + proto["shake_s"], 3)}
            for i, (p, a) in enumerate(trials)]


def load_definition(exp_id: str) -> dict:
    """experiments/<id>/experiment.json with its protocol filled in from the defaults."""
    path = EXPERIMENTS_DIR / _folder_name(exp_id) / "experiment.json"
    doc = json.loads(path.read_text()) if path.is_file() else dict(DEFAULT_EXPERIMENT, id=exp_id)
    proto = {**DEFAULT_PROTOCOL, **(doc.get("protocol") or {})}
    proto["amplitudes"] = {**DEFAULT_AMPLITUDE, **(proto.get("amplitudes") or {})}
    out = {k: v for k, v in doc.items() if k != "runs"}
    out["protocol"] = proto
    out["n_runs"] = len(doc.get("runs") or [])
    return out


def list_experiments() -> list:
    out = []
    if EXPERIMENTS_DIR.is_dir():
        for p in sorted(EXPERIMENTS_DIR.glob("*/experiment.json")):
            try:
                doc = json.loads(p.read_text())
            except Exception:  # noqa: BLE001
                continue
            # The experiment's own explanation, free HTML (José, 2026-12-13: no parametrised card,
            # each one explains itself): experiments/<id>/card.html, shown in the Training tab.
            card = p.parent / "card.html"
            if card.is_file():
                doc["card_html"] = card.read_text()
            out.append(doc)
    return out


def load_run_result(exp_id: str, run_id: str) -> Optional[dict]:
    p = EXPERIMENTS_DIR / _folder_name(exp_id) / "runs" / f"{_folder_name(run_id)}.json"
    return json.loads(p.read_text()) if p.is_file() else None


def analyse_run(t: np.ndarray, layers: list, trials: list, parts: list, z_min: float = 2.0,
                ratio_min: float = 1.5) -> dict:
    """Which neurons answer to which body part, and an order of each layer that groups them.

    Response of a neuron to a trial = mean |a - its mean during that trial's rest| over the
    shake, divided by the neuron's pooled rest spread (a z-score). A neuron is labelled with a
    part when its mean response to that part is >= z_min and >= ratio_min x its second best;
    "integration" when it answers (>= z_min) to several; "quiet" otherwise. Inside each label,
    neurons are ordered by hierarchical clustering on the correlation of their whole time series
    (temporal co-activation)."""
    valid = [tr for tr in trials if tr.get("valid", True) and "rest" in tr and "shake" in tr]
    out = {"parts": list(parts), "n_valid_trials": len(valid), "layers": []}
    if not valid:
        out["note"] = "no valid trial"
        return out
    masks = [((t >= tr["rest"][0]) & (t < tr["rest"][1]), (t >= tr["shake"][0]) & (t < tr["shake"][1])) for tr in valid]
    label_order = list(parts) + ["integration", "quiet"]
    for li, x in enumerate(layers):
        x = x.astype(np.float32)
        n = x.shape[1]
        rest_all = np.zeros(x.shape[0], bool)
        for rm, _ in masks:
            rest_all |= rm
        sd = x[rest_all].std(axis=0) if rest_all.any() else x.std(axis=0)
        sd = np.maximum(sd, 1e-3 * (np.abs(x).mean() + 1e-6))
        resp = np.zeros((len(parts), n), np.float32)
        counts = np.zeros(len(parts), np.float32)
        for tr, (rm, sm) in zip(valid, masks):
            if not rm.any() or not sm.any():
                continue
            base = x[rm].mean(axis=0)
            r = np.abs(x[sm] - base).mean(axis=0) / sd
            pi = parts.index(tr["part"])
            resp[pi] += r
            counts[pi] += 1
        resp = resp / np.maximum(counts, 1)[:, None]
        top = np.sort(resp, axis=0)
        best = resp.argmax(axis=0)
        first = top[-1]
        second = top[-2] if len(parts) > 1 else np.zeros(n)
        labels = []
        for j in range(n):
            if first[j] >= z_min and first[j] >= ratio_min * max(second[j], 1e-6):
                labels.append(parts[best[j]])
            elif first[j] >= z_min:
                labels.append("integration")
            else:
                labels.append("quiet")
        order = []
        for lab in label_order:
            idx = [j for j in range(n) if labels[j] == lab]
            order.extend(_cluster_order(x[:, idx], idx, resp[:, idx]))
        out["layers"].append({
            "layer": li, "size": n, "labels": labels, "order": order,
            "response": np.round(resp.T, 2).tolist(),  # neurons x parts
            "counts": {lab: labels.count(lab) for lab in label_order},
        })
    return out


def _cluster_order(series: np.ndarray, idx: list, resp: np.ndarray) -> list:
    if len(idx) <= 2:
        return list(idx)
    try:
        from scipy.cluster.hierarchy import leaves_list, linkage
        from scipy.spatial.distance import squareform
        c = np.corrcoef(series.T)
        c = np.nan_to_num(c, nan=0.0)
        d = np.clip(1.0 - c, 0.0, 2.0)
        np.fill_diagonal(d, 0.0)
        leaves = leaves_list(linkage(squareform(d, checks=False), "average"))
        return [idx[i] for i in leaves]
    except Exception:  # noqa: BLE001 - no scipy: strongest responders first
        strength = resp.max(axis=0)
        return [idx[i] for i in np.argsort(-strength)]


def permute_mlp(weights: list, biases: list, perms: dict) -> tuple:
    """Reorder hidden neurons without changing the function the MLP computes.

    perms: {hidden layer index h (1 = first hidden): permutation of its neurons}. Hidden layer h is
    the output of weights[h-1] and the input of weights[h]: its rows there and its columns here are
    permuted together, so every neuron keeps its incoming and outgoing synapses."""
    W = [w.copy() for w in weights]
    B = [b.copy() for b in biases]
    for h, perm in perms.items():
        perm = np.asarray(perm)
        if not 1 <= h < len(W):
            raise ValueError(f"layer {h} is not a hidden layer")
        if sorted(perm.tolist()) != list(range(W[h - 1].shape[0])):
            raise ValueError(f"not a permutation of layer {h}")
        W[h - 1] = W[h - 1][perm]
        B[h - 1] = B[h - 1][perm]
        W[h] = W[h][:, perm]
    return W, B
