"""Native-MuJoCo engine for choreo_eval.py: the same rollout, ~20x faster
physics on a Mac.

Why: on the M1 Pro, mjlab's mujoco_warp runs on the CPU (it needs CUDA) and
was 98-99 % of choreo_eval's time. For 32 envs the physics of one policy step
took ~100 ms; plain MuJoCo (C) on the same compiled model took 24 ms on one
thread and ~4 ms on 8. Nothing runs this MJCF on the Apple GPU (MJX lacks
cylinder-mesh collisions; jax-metal is abandoned), so threads are the way.

How it stays faithful to mjlab:
  * mjlab builds the env once with the same number of envs: we take its
    compiled MjModel, every per-env randomised field (startup events: foot
    friction, COM offset; plus masses, damping, armature, gains), and the
    reset states (base pose, yaw). Each env gets its own MjModel copy.
  * Actions: target = raw * scale + default - encoder bias (JointPositionAction), written
    to ctrl for the 41 position actuators, held for `decimation` substeps.
  * Actor observation, rebuilt term by term in mjlab's order, each with
    5 steps of history (oldest first, filled with the first value at
    reset): command [vx vy wz h gl gr], gyro sensor robot/imu_ang_vel,
    projected gravity in the pelvis frame, joint_pos - default,
    0.1 * joint_vel, last raw action.
  * Commands: the choreography played exactly like ChoreographyCommand in
    eval mode (env i plays case i % n_cases, from step 0, holding the last step).
  * Terminations: fell_over (tilt > 70 deg) and physics_blowup.
check_parity() compares this against mjlab, observation for observation;
run it after changing the task's observations or actions.
"""
from __future__ import annotations

import copy
import os
import sys
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(REPO)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

TASK = "Rugiar-G1Edu-Hands"
HIST = 5
RANDOMISED = ("geom_friction", "body_ipos", "body_mass", "dof_damping", "dof_armature",
              "actuator_gainprm", "actuator_biasprm")


def _quat_rotate_inv(q, v):
    """v expressed in the frame of unit quaternion q (w, x, y, z)."""
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R.T @ v


class NativeChoreo:
    def __init__(self, n_envs: int, split: str = "validation", dur_scale: float = 1.0, threads: int = 8):
        import torch
        import mjlab_tasks  # noqa: F401
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.tasks.registry import load_env_cfg
        from mjlab_tasks.velocity import mdp
        from mjlab_tasks.velocity.choreography import DEFAULT_STEP_S, load_cases

        cfg = load_env_cfg(TASK, play=True)
        cfg.scene.num_envs = n_envs
        tw = cfg.commands["twist"]
        tw.choreo_eval, tw.choreo_split, tw.choreo_dur_scale = True, split, (dur_scale, dur_scale)
        env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
        obs, _ = env.reset()
        self.mjlab_obs0 = obs["actor"].numpy().copy()
        rob = env.scene["robot"]
        am = env.action_manager.get_term("joint_pos")
        self.decimation = env.cfg.decimation
        self.step_dt = env.step_dt
        base = env.sim.mj_model
        self.models = []
        for i in range(n_envs):
            m = copy.deepcopy(base)
            for f in RANDOMISED:
                getattr(m, f)[:] = getattr(env.sim.model, f)[i].numpy()
            self.models.append(m)
        self.datas = [mujoco.MjData(m) for m in self.models]
        self.q0, self.v0 = env.sim.data.qpos.numpy().copy(), env.sim.data.qvel.numpy().copy()
        # Index maps (policy order == obs order == action order).
        names = cfg.observations["actor"].terms["joint_pos"].params["asset_cfg"].joint_names
        act_names = list(cfg.actions["joint_pos"].actuator_names)
        assert act_names == list(names), "action order must equal the joint_pos obs order"
        # Which ctrl slot each action lands in: ask mjlab itself (write a
        # distinct target per action, read back where each value appears).
        probe = torch.arange(1, len(names) + 1, dtype=torch.float32).repeat(n_envs, 1) * 1e-3
        am.process_actions(probe)
        am.apply_actions()
        env.scene.write_data_to_sim()
        ctrl = env.sim.data.ctrl[0].numpy()
        want = (probe[0] * am._scale[0] + am._offset[0]
                - rob.data.encoder_bias[0, am._target_ids]).numpy()
        self.ctrl_ids = np.array([int(np.argmin(np.abs(ctrl - w))) for w in want])
        assert len(set(self.ctrl_ids.tolist())) == len(names), "ambiguous ctrl mapping"
        am.process_actions(torch.zeros_like(probe))
        am.apply_actions()
        env.scene.write_data_to_sim()
        self.qadr = np.array([base.jnt_qposadr[mujoco.mj_name2id(base, mujoco.mjtObj.mjOBJ_JOINT, "robot/" + n)] for n in names])
        self.dadr = np.array([base.jnt_dofadr[mujoco.mj_name2id(base, mujoco.mjtObj.mjOBJ_JOINT, "robot/" + n)] for n in names])
        ent_ids, _ = rob.find_joints(names, preserve_order=True)
        self.default_q = rob.data.default_joint_pos[0].numpy()[ent_ids].copy()
        self.scale = am._scale[0].numpy().copy()
        self.offset = am._offset[0].numpy().copy()
        # JointPositionAction subtracts each env's encoder bias (startup event
        # encoder_bias, +-0.015 rad) from the target it writes to ctrl.
        self.bias = rob.data.encoder_bias[:, am._target_ids].numpy().copy()
        self.root = mujoco.mj_name2id(base, mujoco.mjtObj.mjOBJ_BODY, "robot/pelvis")
        gyro = mujoco.mj_name2id(base, mujoco.mjtObj.mjOBJ_SENSOR, "robot/imu_ang_vel")
        self.gyro = slice(base.sensor_adr[gyro], base.sensor_adr[gyro] + 3)
        self.feet = [mujoco.mj_name2id(base, mujoco.mjtObj.mjOBJ_BODY, "robot/" + b) for b in mdp.FOOT_BODIES]
        self.lim = base.actuator_forcerange[self.ctrl_ids, 1]
        # Choreography tables (same as ChoreographyCommand, eval mode).
        self.cases = load_cases(split)
        self.case_of = np.arange(n_envs) % len(self.cases)
        self.steps = [[(np.array(s["cmd"], float), np.array(s.get("grip", [0, 0]), float),
                        max(s.get("dur", DEFAULT_STEP_S) * dur_scale, tw.choreo_min_step_s)) for s in c["steps"]]
                      for c in self.cases]
        self.env_ref = env  # kept for check_parity(); close() releases it
        self.n = n_envs
        self.pool = ThreadPoolExecutor(threads)
        self.step_id = np.zeros(n_envs, int)
        self.step_time = np.zeros(n_envs)
        self.last_action = np.zeros((n_envs, len(names)))
        self.hist = None
        self.fell = np.zeros(n_envs, bool)
        self.was_on = np.zeros((n_envs, len(self.feet)), bool)
        torch.set_num_threads(1)
        self.reset()

    def reset(self):
        """Back to the very same start: every policy compared on one
        NativeChoreo sees identical friction, COM offsets and start poses."""
        self.was_on[:] = True   # standing at reset: not a landing
        for i, (m, d) in enumerate(zip(self.models, self.datas)):
            mujoco.mj_resetData(m, d)
            d.qpos[:], d.qvel[:] = self.q0[i], self.v0[i]
            mujoco.mj_forward(m, d)
        self.step_id[:] = 0
        self.step_time[:] = 0.0
        self.last_action[:] = 0.0
        self.hist = None
        self.fell[:] = False

    def close(self):
        self.pool.shutdown()
        if self.env_ref is not None:
            self.env_ref.close()
            self.env_ref = None

    # -- command -----------------------------------------------------------
    def command(self):
        out = np.zeros((self.n, 6))
        for i in range(self.n):
            cmd, grip, _ = self.steps[self.case_of[i]][self.step_id[i]]
            out[i, :4], out[i, 4:] = cmd, grip
        return out

    def _advance_commands(self):
        self.step_time += self.step_dt
        for i in range(self.n):
            dur = self.steps[self.case_of[i]][self.step_id[i]][2]
            if self.step_time[i] >= dur - 1e-9 and self.step_id[i] < len(self.steps[self.case_of[i]]) - 1:
                self.step_id[i] += 1
                self.step_time[i] = 0.0

    # -- observation -------------------------------------------------------
    def _terms(self, cmd):
        g = np.array([0.0, 0.0, -1.0])
        rows = []
        for i, d in enumerate(self.datas):
            pg = _quat_rotate_inv(d.xquat[self.root], g)
            rows.append(np.concatenate([
                cmd[i], d.sensordata[self.gyro], pg,
                d.qpos[self.qadr] - self.default_q, 0.1 * d.qvel[self.dadr], self.last_action[i]]))
        return np.array(rows)

    def observe(self, cmd):
        t = self._terms(cmd)
        sizes = [6, 3, 3, len(self.qadr), len(self.qadr), len(self.qadr)]
        cuts = np.cumsum([0] + sizes)
        parts = [t[:, cuts[k]:cuts[k + 1]] for k in range(len(sizes))]
        if self.hist is None:
            self.hist = [np.repeat(p[:, None], HIST, 1) for p in parts]
        else:
            self.hist = [np.concatenate([h[:, 1:], p[:, None]], 1) for h, p in zip(self.hist, parts)]
        return np.concatenate([h.reshape(self.n, -1) for h in self.hist], 1).astype(np.float32)

    # -- physics -----------------------------------------------------------
    def _substeps(self, i):
        m, d = self.models[i], self.datas[i]
        for _ in range(self.decimation):
            mujoco.mj_step(m, d)
        # mj_step evaluates sensors BEFORE integrating; mjlab refreshes the
        # derived quantities after the last substep, so the gyro (and xquat,
        # contacts) must describe the state the policy is about to see.
        mujoco.mj_forward(m, d)

    def step(self, actions):
        actions = np.asarray(actions, float)
        target = actions * self.scale + self.offset - self.bias
        for i, d in enumerate(self.datas):
            if not self.fell[i]:
                d.ctrl[self.ctrl_ids] = target[i]
        live = [i for i in range(self.n) if not self.fell[i]]
        list(self.pool.map(self._substeps, live))
        self.last_action = actions
        self._advance_commands()
        g = np.array([0.0, 0.0, -1.0])
        for i in live:
            d = self.datas[i]
            pg = _quat_rotate_inv(d.xquat[self.root], g)
            jv = d.qvel[self.dadr]
            bad = (np.arccos(np.clip(-pg[2], -1, 1)) > 1.2217304763960306
                   or not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all()
                   or np.abs(jv).max() > 100.0 or np.linalg.norm(d.qvel[:3]) > 15.0)
            self.fell[i] |= bool(bad)

    # -- metrics row (same columns as choreo_eval.run_policy) ---------------
    def record(self, cmd):
        rows = np.zeros((self.n, 18))
        vel = np.zeros(6)
        fvel = np.zeros(6)
        cf = np.zeros(6)
        for i, d in enumerate(self.datas):
            m = self.models[i]
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.root, vel, 1)
            tilt_sum, n_on, slip_sum, landing = 0.0, 0, 0.0, 0.0
            for fi, b in enumerate(self.feet):
                force = 0.0
                on = False
                for ci, c in enumerate(d.contact[:d.ncon]):
                    b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
                    if b not in (b1, b2):
                        continue
                    if not (b1 == 0 or b2 == 0 or m.body_rootid[b1] != m.body_rootid[b2]):
                        continue   # self-contact
                    on = True
                    mujoco.mj_contactForce(m, d, ci, cf)
                    force += abs(cf[0])
                if on:
                    gz = _quat_rotate_inv(d.xquat[b], np.array([0.0, 0.0, -1.0]))
                    tilt_sum += np.degrees(np.arcsin(min(1.0, np.hypot(gz[0], gz[1]))))
                    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, fvel, 0)
                    slip_sum += np.hypot(fvel[3], fvel[4])
                    n_on += 1
                    if not self.was_on[i, fi]:
                        landing += force
                self.was_on[i, fi] = on
            f = np.abs(d.actuator_force[self.ctrl_ids]) / self.lim
            acc = np.sqrt(np.mean(d.qacc[self.dadr] ** 2))
            rows[i] = [self.case_of[i], self.step_id[i], self.step_time[i], vel[3], vel[4], vel[2], d.qpos[2],
                       *cmd[i, :4], f.max(), tilt_sum / max(n_on, 1), self.fell[i], acc, f.mean(),
                       slip_sum / n_on if n_on else np.nan, landing if landing > 0 else np.nan]
        return rows


def make_sim(split: str, dur_scale: float = 1.0, reps: int = 4, threads: int = 8) -> NativeChoreo:
    from mjlab_tasks.velocity.choreography import load_cases
    sim = NativeChoreo(len(load_cases(split)) * reps, split, dur_scale, threads)
    sim.env_ref.close()
    sim.env_ref = None
    return sim


def run_policy_native(onnx_path: str, sim: NativeChoreo):
    import onnxruntime as ort
    sim.reset()
    cases = sim.cases
    sess = ort.InferenceSession(onnx_path)
    iname = sess.get_inputs()[0].name
    total = max(sum(s[2] for s in st) for st in sim.steps)
    log = []
    cmd = sim.command()
    obs = sim.observe(cmd)
    for _ in range(int(total / sim.step_dt) + 2):
        a = np.concatenate([sess.run(None, {iname: obs[i:i + 1]})[0] for i in range(sim.n)])
        sim.step(a)
        cmd = sim.command()
        obs = sim.observe(cmd)
        log.append(sim.record(cmd))
        if sim.fell.all():
            break
    return cases, np.stack(log)


def check_parity(onnx_path: str, n_steps: int = 50, verbose: bool = True) -> list[float]:
    """Same reset, same policy: compare our observation with mjlab's, step by
    step, for one env, both engines stepping their own physics."""
    import onnxruntime as ort
    import torch
    sim = NativeChoreo(1, "validation", 1.0, 1)
    env = sim.env_ref
    sess = ort.InferenceSession(onnx_path)
    iname = sess.get_inputs()[0].name
    mj_obs = env.observation_manager.compute()["actor"].numpy()
    our = sim.observe(sim.command())
    diffs = [float(np.abs(mj_obs - our).max())]
    if verbose:
        print(f"step 0: max |obs diff| {diffs[0]:.2e}")
    for k in range(n_steps):
        a = sess.run(None, {iname: our})[0]
        mj_obs = env.step(torch.as_tensor(sess.run(None, {iname: mj_obs.astype(np.float32)})[0]))[0]["actor"].numpy()
        sim.step(a)
        our = sim.observe(sim.command())
        diffs.append(float(np.abs(mj_obs - our).max()))
        if verbose and k in (0, 1, 4, 9, 24, n_steps - 1):
            dq = np.abs(env.sim.data.qpos[0].numpy() - sim.datas[0].qpos).max()
            diff = np.abs(mj_obs - our)[0]
            n = len(sim.qadr)
            sizes = {"command": 6, "gyro": 3, "gravity": 3, "joint_pos": n, "joint_vel": n, "actions": n}
            per, at = {}, 0
            for name, size in sizes.items():
                per[name] = diff[at:at + size * HIST].max()
                at += size * HIST
            worst = max(per, key=per.get)
            print(f"step {k + 1}: max |obs diff| {diff.max():.2e} (worst term {worst})  max |qpos diff| {dq:.2e}")
    sim.close()
    return diffs


if __name__ == "__main__":
    check_parity(sys.argv[1])
