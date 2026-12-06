"""Motion-quality / hardware-care metrics for comparing policies on the same
scenario (José, 2026-12-05: "cuánto impacto tuvo contra el piso el
zapateo, cuánto torque total, qué desgaste").

Sampled on EVERY physics substep (not only every policy step), so short
impact peaks at touchdown are not missed. Accumulated per env only while
that env's attempt is running (``active`` mask).

Per attempt:

  Impacts against the floor
    impact_excess_Ns     integral of max(0, total foot force - m g) dt:
                         dynamic load beyond carrying the body, the
                         "stomping". Lower = softer gait.
    touchdown_peak_bw    mean peak foot force in the 0.1 s after each
                         touchdown, in body weights.
    peak_foot_force_bw   the single worst foot force, in body weights.
    touchdowns           foot strikes (a foot going from air to ground).
  Effort and heat
    torque_integral_Nms  integral of sum |tau| dt over all motors.
    motor_heat_index     integral of sum (tau / tau_max)^2 dt: copper
                         losses go with current^2 ~ torque^2, normalised
                         per motor so a finger counts like a knee.
    energy_J             mechanical work, integral of sum |tau * qdot| dt.
    cost_of_transport    energy_J / (m g distance): dimensionless, the
                         standard efficiency figure for legged robots.
    peak_torque_ratio    worst |tau| / tau_max over the run.
    time_above_80pct_s   time with any motor above 80 % of its limit.
  Wear
    joint_travel_rad     integral of sum |qdot| dt: total gearbox rotation.
    torque_rate_kNm      sum over substeps of sum |delta tau| (kN m):
                         load reversals that fatigue gears and bearings.
    foot_slip_m          distance the feet slide while on the ground.

Per-meter versions (``*_per_m``) make attempts of different length
comparable.
"""
from __future__ import annotations

import numpy as np
import torch

FOOT_SITES = ("left_foot", "right_foot")
TOUCHDOWN_WINDOW_S = 0.1


class QualityMeter:
    def __init__(self, env, asset_name: str = "robot", contact_sensor: str = "feet_ground_contact"):
        self.env = env
        self.n = env.num_envs
        self.dt = env.physics_dt
        rob = env.scene[asset_name]
        self.rob = rob
        self.sensor = env.scene[contact_sensor]
        m = env.sim.mj_model
        ctrl = rob.indexing.ctrl_ids
        ctrl = ctrl.cpu().numpy() if hasattr(ctrl, "cpu") else np.asarray(ctrl)
        self.ctrl = torch.as_tensor(ctrl, dtype=torch.long)
        jnt = m.actuator_trnid[ctrl, 0]
        self.dof = torch.as_tensor(m.jnt_dofadr[jnt], dtype=torch.long)
        self.tau_max = torch.as_tensor(m.actuator_forcerange[ctrl, 1], dtype=torch.float32).clamp(min=1e-3)
        root = int(rob.indexing.root_body_id) if hasattr(rob.indexing, "root_body_id") else int(rob.indexing.body_ids[0])
        self.mass = float(m.body_subtreemass[root])
        self.weight = self.mass * 9.81
        site_ids, _ = rob.find_sites(FOOT_SITES, preserve_order=True)
        self.foot_sites = torch.as_tensor(site_ids, dtype=torch.long)

        z = lambda *s: torch.zeros(self.n, *s)  # noqa: E731
        self.acc = {k: z() for k in ("impact_excess_Ns", "torque_integral_Nms", "motor_heat_index", "energy_J",
                                     "time_above_80pct_s", "joint_travel_rad", "torque_rate_kNm", "foot_slip_m",
                                     "touchdowns", "touchdown_peak_sum", "peak_foot_force_bw",
                                     "peak_torque_ratio")}
        self.prev_tau = None
        self.prev_contact = None
        self.window = z(2)       # time left in each foot's touchdown window
        self.window_peak = z(2)  # peak force inside it
        self.active = torch.zeros(self.n, dtype=torch.bool)
        self._orig_update = env.scene.update

        def update(*a, **k):
            out = self._orig_update(*a, **k)
            self._sample()
            return out

        env.scene.update = update

    def set_active(self, active) -> None:
        self.active = torch.as_tensor(np.asarray(active), dtype=torch.bool)

    def _sample(self) -> None:
        d = self.env.sim.data
        tau = _t(self.rob.data.actuator_force).float()
        qvel = _t(d.qvel)[:, self.dof].float()
        a = self.active.float()
        dt = self.dt
        acc = self.acc

        ratio = tau.abs() / self.tau_max
        acc["torque_integral_Nms"] += a * tau.abs().sum(-1) * dt
        acc["motor_heat_index"] += a * ratio.square().sum(-1) * dt
        acc["energy_J"] += a * (tau * qvel).abs().sum(-1) * dt
        acc["time_above_80pct_s"] += a * (ratio.max(-1).values > 0.8).float() * dt
        acc["peak_torque_ratio"] = torch.where(self.active, torch.maximum(acc["peak_torque_ratio"], ratio.max(-1).values),
                                               acc["peak_torque_ratio"])
        acc["joint_travel_rad"] += a * qvel.abs().sum(-1) * dt
        if self.prev_tau is not None:
            acc["torque_rate_kNm"] += a * (tau - self.prev_tau).abs().sum(-1) / 1000.0
        self.prev_tau = tau.clone()

        force = _t(self.sensor.data.force).float()  # [N, 2, 3] net force per foot
        fn = force.norm(dim=-1)                      # [N, 2]
        contact = _t(self.sensor.data.found).reshape(self.n, -1)[:, :2] > 0
        acc["impact_excess_Ns"] += a * (fn.sum(-1) - self.weight).clamp(min=0.0) * dt
        acc["peak_foot_force_bw"] = torch.where(self.active, torch.maximum(acc["peak_foot_force_bw"],
                                                fn.max(-1).values / self.weight), acc["peak_foot_force_bw"])
        if self.prev_contact is not None:
            td = contact & ~self.prev_contact & self.active.unsqueeze(-1)
            # a window still open when a new strike lands is closed first
            closing = td & (self.window > 0)
            acc["touchdown_peak_sum"] += (self.window_peak * closing).sum(-1)
            self.window = torch.where(td, torch.full_like(self.window, TOUCHDOWN_WINDOW_S), self.window)
            self.window_peak = torch.where(td, torch.zeros_like(self.window_peak), self.window_peak)
            acc["touchdowns"] += td.float().sum(-1)
        open_ = self.window > 0
        self.window_peak = torch.where(open_, torch.maximum(self.window_peak, fn / self.weight), self.window_peak)
        self.window = (self.window - dt).clamp(min=0.0)
        just_closed = open_ & (self.window <= 0)
        acc["touchdown_peak_sum"] += (self.window_peak * just_closed).sum(-1)
        self.prev_contact = contact.clone()

        v = _t(self.rob.data.site_lin_vel_w)[:, self.foot_sites, :2].float().norm(dim=-1)
        acc["foot_slip_m"] += a * (v * contact.float()).sum(-1) * dt

    def results(self, e: int, distance_m: float) -> dict:
        acc = {k: float(v[e]) for k, v in self.acc.items()}
        td = max(acc.pop("touchdowns"), 1.0)
        out = {
            "impact_excess_Ns": acc["impact_excess_Ns"],
            "touchdown_peak_bw": acc.pop("touchdown_peak_sum") / td,
            "peak_foot_force_bw": acc["peak_foot_force_bw"],
            "touchdowns": int(td),
            "torque_integral_Nms": acc["torque_integral_Nms"],
            "motor_heat_index": acc["motor_heat_index"],
            "energy_J": acc["energy_J"],
            "cost_of_transport": acc["energy_J"] / (self.weight * max(distance_m, 0.1)),
            "peak_torque_ratio": acc["peak_torque_ratio"],
            "time_above_80pct_s": acc["time_above_80pct_s"],
            "joint_travel_rad": acc["joint_travel_rad"],
            "torque_rate_kNm": acc["torque_rate_kNm"],
            "foot_slip_m": acc["foot_slip_m"],
        }
        dist = max(distance_m, 0.1)
        for k in ("impact_excess_Ns", "torque_integral_Nms", "motor_heat_index", "joint_travel_rad",
                  "torque_rate_kNm", "foot_slip_m"):
            out[k + "_per_m"] = out[k] / dist
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def _t(x):
    """mjlab/warp arrays as torch tensors (zero-copy on the CPU)."""
    x = getattr(x, "_tensor", x)
    return x if isinstance(x, torch.Tensor) else torch.as_tensor(np.asarray(x))


# Lower is better for every metric except none; the comparison table prints
# these, in this order, as means over the attempts that finished.
SUMMARY = (
    ("impact_excess_Ns_per_m", "impacto N·s/m"),
    ("touchdown_peak_bw", "pico pisada ×peso"),
    ("peak_foot_force_bw", "peor pisada ×peso"),
    ("torque_integral_Nms_per_m", "torque N·m·s/m"),
    ("motor_heat_index_per_m", "calor/m"),
    ("cost_of_transport", "CoT"),
    ("peak_torque_ratio", "torque pico"),
    ("time_above_80pct_s", "s >80%"),
    ("joint_travel_rad_per_m", "recorrido rad/m"),
    ("torque_rate_kNm_per_m", "vaivén kN·m/m"),
    ("foot_slip_m_per_m", "resbalón m/m"),
)
