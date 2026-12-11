"""Graft a hands-family actor (g1edu_hands_v6.8) into the antagonist family,
so its first policy starts from everything v6.8 learned instead of from
random weights (José, 2026-12-05).

The two families do not share an input or output space, so a plain copy is
impossible. Two steps:

1. SURGERY -- function-approximating weight transplant. The hidden layers
   (512-256-128) are copied unchanged. The first and last layers absorb the
   change of units:

   * Input: every v6.8 observation is written as an affine function of the
     new observation, x_old ~= A x_new + c, and the first layer becomes
     W0 A with bias W0 c + b0:
       command            -> constant "stand still" (no velocity command here)
       base_ang_vel       -> pelvis gyro            (same sensor)
       projected_gravity  -> pelvis gravity         (same quantity)
       joint_pos - default = half * angle_norm + (mid - default)   (exact)
       joint_vel * 0.1    ~= 0.1 * half * (angle_norm[t] - angle_norm[t-1]) / dt
                             (finite difference over the angle history)
       last action         = (mid + half (a_ag - a_ant) - default) / scale,
                             from the muscle activations    (exact)
     New inputs (targets, torso IMU, accelerometers, touch) get zero
     columns: at step 0 the student ignores them.
   * Output: v6.8 outputs a (target = default + scale * a). Each joint's
     muscle pair becomes (b + k a, -b - k a), with b the home-pose bias and
     k = scale / (2 half sigmoid'(b)): exact at the home pose, first-order
     elsewhere.

2. DISTILLATION -- DAgger with v6.8 as the teacher, to fix what the
   first-order surgery gets wrong (the sigmoid's curvature, the velocity
   estimate). The student acts in the antagonist env; at every state the
   teacher sees its own observation, rebuilt from the same robot state, with
   a velocity command derived from the hand targets (walk towards a target
   out of reach, crouch for a low one, stand otherwise). The loss is the
   difference between the joint targets each one commands, in units of
   v6.8's action scale. So the student inherits v6.8's standing, walking,
   turning and crouching, now driven by targets instead of a joystick;
   reaching with the hands is left to RL.

    python -m mjlab_tasks.antagonist.graft_policy \
        --teacher policies/g1edu_hands_v6_8/train_checkpoint.pt \
        --out policies/g1edu_antagonist_v0 --iterations 300
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict

import torch
import torch.nn.functional as F

HISTORY = 5
OLD_TERMS = ("command", "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions")
STAND_COMMAND = (0.0, 0.0, 0.0, 0.72, 0.0, 0.0)  # vx, vy, wz, height, grip_l, grip_r


# ----------------------------------------------------------------- the teacher


def _elu_mlp(sd: dict, x: torch.Tensor) -> torch.Tensor:
    h = x
    for i in (0, 2, 4):
        h = F.elu(h @ sd[f"mlp.{i}.weight"].T + sd[f"mlp.{i}.bias"])
    return h @ sd["mlp.6.weight"].T + sd["mlp.6.bias"]


class Layout:
    """Index bookkeeping between the two families, read from a live
    antagonist env (same robot, same joints)."""

    def __init__(self, env):
        from mjlab.utils.lab_api.string import resolve_matching_names_values

        from ..velocity.g1_edu_hands_env_cfg import ACTION_SCALE, POLICY_JOINTS
        from . import mdp

        robot = env.scene["robot"]
        term = env.action_manager.get_term(mdp.ACTION_TERM)
        self.term = term
        self.policy_joints = list(term.joint_names)  # new obs + muscle order
        assert self.policy_joints == list(POLICY_JOINTS)
        # v6.8's action order: entity order of actuated joints (mjlab's
        # find_joints_by_actuator_names ignores preserve_order).
        old_ids, self.old_action_names = robot.find_joints_by_actuator_names(list(POLICY_JOINTS))
        self.old_action_ids = torch.as_tensor(old_ids)
        pj = {n: i for i, n in enumerate(self.policy_joints)}
        self.old_act_to_pj = torch.tensor([pj[n] for n in self.old_action_names])  # old action i -> pj index
        idx, _, vals = resolve_matching_names_values(ACTION_SCALE, self.old_action_names)
        scale = torch.ones(len(self.old_action_names))
        scale[idx] = torch.tensor(vals)
        self.old_scale = scale  # old action order
        self.default_pj = robot.data.default_joint_pos[0, term.joint_ids].cpu()
        self.mid = term.mid[0].cpu()
        self.half = term.half_range[0].cpu()
        self.home_raw = term.home_raw_bias().cpu()  # [82], pj order, interleaved
        self.dt = env.step_dt
        self.n = len(self.policy_joints)

        # New actor obs layout (term-major, history-major inside a term).
        om = env.observation_manager
        names = om.active_terms["actor"]
        dims = [int(math.prod(d)) // HISTORY for d in om.group_obs_term_dim["actor"]]
        self.new_off, self.new_dim, off = {}, {}, 0
        for name, d in zip(names, dims):
            self.new_off[name], self.new_dim[name] = off, d
            off += d * HISTORY
        self.new_total = off
        self.old_dim = {"command": 6, "base_ang_vel": 3, "projected_gravity": 3,
                        "joint_pos": self.n, "joint_vel": self.n, "actions": self.n}
        self.old_off, off = {}, 0
        for t in OLD_TERMS:
            self.old_off[t] = off
            off += self.old_dim[t] * HISTORY
        self.old_total = off

    def new_col(self, term: str, frame: int, i: int) -> int:
        return self.new_off[term] + frame * self.new_dim[term] + i

    def old_col(self, term: str, frame: int, i: int) -> int:
        return self.old_off[term] + frame * self.old_dim[term] + i


class Teacher:
    """v6.8 on its own observation, rebuilt from the antagonist env's state."""

    def __init__(self, sd: dict, lay: Layout, env, device):
        self.sd = {k: v.to(device) for k, v in sd.items() if k.startswith("mlp.")}
        self.lay, self.env, self.device = lay, env, device
        self.buf = {t: torch.zeros(env.num_envs, HISTORY, lay.old_dim[t], device=device) for t in OLD_TERMS}
        self.pj_ids = lay.term.joint_ids
        self.default = env.scene["robot"].data.default_joint_pos[:, self.pj_ids]
        self.scale_pj = torch.empty(lay.n, device=device)
        self.scale_pj[lay.old_act_to_pj.to(device)] = lay.old_scale.to(device)

    def command(self) -> torch.Tensor:
        """Velocity-height command derived from the hand targets."""
        from . import mdp

        term = self.env.command_manager.get_term(mdp.COMMAND)
        if term.cfg.walk_axis:  # the commanded velocity, never turning
            out = torch.zeros(self.env.num_envs, 6, device=self.device)
            out[:, 3] = 0.72
            out[:, :2] = term.walk_velocity()
            return out
        c = self.env.command_manager.get_command(mdp.COMMAND).view(-1, 2, 4)
        m = c[..., 3]
        w = m / m.sum(-1, keepdim=True).clamp(min=1e-6)
        goal = (c[..., :3] * w.unsqueeze(-1)).sum(1)
        dist = goal[:, :2].norm(dim=-1)
        theta = torch.atan2(goal[:, 1], goal[:, 0])
        far = (dist > mdp.REACH_RADIUS) & (m.sum(-1) > 0)
        out = torch.zeros(self.env.num_envs, 6, device=self.device)
        out[:, 3] = 0.72
        speed = (0.8 * (dist - 0.4)).clamp(0.0, 1.0) * theta.cos().clamp(min=0.0)
        out[:, 0] = torch.where(far, speed, out[:, 0])
        out[:, 1] = torch.where(far & (theta.abs() < 0.6), (0.5 * goal[:, 1]).clamp(-0.4, 0.4), out[:, 1])
        out[:, 2] = torch.where(far, (1.5 * theta).clamp(-1.0, 1.0), out[:, 2])
        low = (~far) & (m.sum(-1) > 0) & (goal[:, 2] < -0.2)
        out[:, 3] = torch.where(low, (0.72 + 0.6 * (goal[:, 2] + 0.2)).clamp(0.45, 0.72), out[:, 3])
        return out

    def push(self, executed_targets_pj: torch.Tensor, reset_ids: torch.Tensor | None = None) -> None:
        robot = self.env.scene["robot"]
        q = robot.data.joint_pos[:, self.pj_ids]
        frame = {
            "command": self.command(),
            "base_ang_vel": self.env.scene["robot/imu_ang_vel"].data,
            "projected_gravity": robot.data.projected_gravity_b,
            "joint_pos": q - self.default,
            "joint_vel": robot.data.joint_vel[:, self.pj_ids] * 0.1,
            # last action in v6.8's units and order
            "actions": ((executed_targets_pj - self.default) / self.scale_pj)[:, self.lay.old_act_to_pj.to(self.device)],
        }
        for t in OLD_TERMS:
            b = self.buf[t]
            b[:, :-1] = b[:, 1:].clone()
            b[:, -1] = frame[t]
            if reset_ids is not None and len(reset_ids):
                b[reset_ids] = frame[t][reset_ids].unsqueeze(1)

    def targets_pj(self) -> torch.Tensor:
        x = torch.cat([self.buf[t].reshape(self.env.num_envs, -1) for t in OLD_TERMS], -1)
        a = _elu_mlp(self.sd, x)  # old action order
        a_pj = torch.empty_like(a)
        a_pj[:, self.lay.old_act_to_pj.to(self.device)] = a
        return self.default + self.scale_pj * a_pj


# --------------------------------------------------------------------- surgery


def home_terms(lay: Layout):
    """(agonist home bias b [n], sigmoid'(b) [n], decoded home pose [n])."""
    b_home = lay.home_raw.view(lay.n, 2)[:, 0]  # antagonist = -b
    sig_p = torch.sigmoid(b_home) * (1 - torch.sigmoid(b_home))
    home = lay.mid + lay.half * (torch.sigmoid(b_home) - torch.sigmoid(-b_home))
    return b_home, sig_p, home


def affine_map(lay: Layout) -> tuple[torch.Tensor, torch.Tensor]:
    """(A, c) with x_old ~= A x_new + c."""
    A = torch.zeros(lay.old_total, lay.new_total)
    c = torch.zeros(lay.old_total)
    n = lay.n
    mid, half, default = lay.mid, lay.half, lay.default_pj
    b_home, sig_p, home = home_terms(lay)
    pj_of_old = lay.old_act_to_pj
    scale_old = lay.old_scale

    for f in range(HISTORY):
        for i, v in enumerate(STAND_COMMAND):
            c[lay.old_col("command", f, i)] = v
        for i in range(3):
            A[lay.old_col("base_ang_vel", f, i), lay.new_col("pelvis_gyro", f, i)] = 1.0
            A[lay.old_col("projected_gravity", f, i), lay.new_col("pelvis_gravity", f, i)] = 1.0
        for j in range(n):  # joint_pos / joint_vel are in policy-joint order in both
            A[lay.old_col("joint_pos", f, j), lay.new_col("joint_angles", f, j)] = half[j]
            c[lay.old_col("joint_pos", f, j)] = mid[j] - default[j]
            f0, f1 = (f - 1, f) if f > 0 else (0, 1)  # oldest frame: forward difference
            g = 0.1 * half[j] / lay.dt
            A[lay.old_col("joint_vel", f, j), lay.new_col("joint_angles", f1, j)] += g
            A[lay.old_col("joint_vel", f, j), lay.new_col("joint_angles", f0, j)] -= g
        for i_old in range(n):  # last action, from the muscle activations (exact)
            j = int(pj_of_old[i_old])
            gain = half[j] / scale_old[i_old]
            A[lay.old_col("actions", f, i_old), lay.new_col("actions", f, 2 * j)] = gain
            A[lay.old_col("actions", f, i_old), lay.new_col("actions", f, 2 * j + 1)] = -gain
            c[lay.old_col("actions", f, i_old)] = (mid[j] - default[j]) / scale_old[i_old]
    return A, c


def matched_std(old_sd: dict, lay: Layout) -> torch.Tensor:
    """Per-muscle exploration std that gives every JOINT the same target
    noise the teacher explored with (its std x its action scale, rad).

    A flat std on the raw muscle outputs turned into ~2.5x v6.8's noise on
    the short-range ankles and hips, and RL episodes ended in falls almost
    every time while the deterministic policy never fell (2026-12-06).
    Linearised at the home co-contraction: target noise of joint j is
    half_j * sqrt(s'(a)^2 + s'(b)^2) * std, with s' the sigmoid's slope.
    """
    term = lay.term
    old_std = old_sd["distribution.std_param"].detach().cpu().float()
    want = torch.empty(lay.n)
    want[lay.old_act_to_pj] = old_std * lay.old_scale.cpu().float()  # rad, policy-joint order
    raw = term.home_raw_bias().detach().cpu().float().view(-1, 2)
    slope = torch.sigmoid(raw) * (1 - torch.sigmoid(raw))
    gain = term.half_range[0].detach().cpu().float() * slope.square().sum(-1).sqrt()
    per_joint = (want / gain.clamp(min=1e-4)).clamp(0.03, 0.3)
    return per_joint.repeat_interleave(2)


def surgery(old_sd: dict, new_sd: dict, lay: Layout, std: float = 0.3) -> dict:
    sd = {k: v.clone() for k, v in new_sd.items()}
    W0, b0 = old_sd["mlp.0.weight"].float(), old_sd["mlp.0.bias"].float()
    A, c = affine_map(lay)
    n, half, default = lay.n, lay.half, lay.default_pj
    b_home, sig_p, home = home_terms(lay)
    pj_of_old, scale_old = lay.old_act_to_pj, lay.old_scale
    sd["mlp.0.weight"] = W0 @ A
    sd["mlp.0.bias"] = W0 @ c + b0
    for k in ("mlp.2.weight", "mlp.2.bias", "mlp.4.weight", "mlp.4.bias"):
        sd[k] = old_sd[k].float().clone()

    W3, b3 = old_sd["mlp.6.weight"].float(), old_sd["mlp.6.bias"].float()
    out_w = torch.zeros(2 * n, W3.shape[1])
    out_b = torch.zeros(2 * n)
    for i_old in range(n):
        j = int(pj_of_old[i_old])
        # target ~= home + 2 half sig'(b) k a  ==  default + scale a  (home == default unless clamped)
        k = scale_old[i_old] / (2 * half[j] * sig_p[j])
        off = (default[j] - home[j]) / (2 * half[j] * sig_p[j])
        out_w[2 * j], out_w[2 * j + 1] = k * W3[i_old], -k * W3[i_old]
        out_b[2 * j] = b_home[j] + k * b3[i_old] + off
        out_b[2 * j + 1] = -b_home[j] - k * b3[i_old] - off
    sd["mlp.6.weight"], sd["mlp.6.bias"] = out_w, out_b
    if "distribution.std_param" in sd:
        sd["distribution.std_param"] = matched_std(old_sd, lay).to(sd["distribution.std_param"])
    return sd


# ---------------------------------------------------------------- distillation


def build(num_envs: int, device: str, native_threads: int | None, task: str = "Rugiar-G1Edu-Antagonist",
          stage: str | None = None):
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    import mjlab_tasks  # noqa: F401

    cfg = load_env_cfg(task)
    if stage is not None:
        from .g1_edu_antagonist_env_cfg import rugiar_g1_edu_antagonist_env_cfg
        cfg = rugiar_g1_edu_antagonist_env_cfg(stage=stage)
    cfg.scene.num_envs = num_envs
    rl = load_rl_cfg(task)
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    if native_threads:
        from mjlab_tasks.native_physics import enable_native_physics
        enable_native_physics(env, native_threads)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=rl.clip_actions)
    runner = MjlabOnPolicyRunner(wrapped, asdict(rl), None, device)
    return env, wrapped, runner


def rollout_eval(env, wrapped, actor_fn, teacher: Teacher, steps: int) -> dict:
    """Run ``actor_fn(obs) -> raw`` for ``steps``; report falls and the
    student-vs-teacher joint-target error (in v6.8 action units)."""
    from . import mdp

    term = env.action_manager.get_term(mdp.ACTION_TERM)
    obs = wrapped.get_observations()
    teacher.push(term.targets, torch.arange(env.num_envs, device=env.device))
    falls, err, n = 0, 0.0, 0
    for _ in range(steps):
        with torch.no_grad():
            raw = actor_fn(obs)
            t_targets = teacher.targets_pj()
            from .antagonist_action import decode
            s_targets = decode(raw, term.mid, term.half_range)
            err += (((s_targets - t_targets) / teacher.scale_pj) ** 2).mean().item()
            n += 1
        obs, _, dones, extras = wrapped.step(raw)
        to = extras.get("time_outs", torch.zeros_like(dones))
        falls += int((dones.bool() & ~to.bool()).sum())
        teacher.push(term.targets, dones.nonzero().flatten())
    return {"falls": falls, "target_rmse": math.sqrt(err / max(n, 1))}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--teacher", default="policies/g1edu_hands_v6_8/train_checkpoint.pt")
    p.add_argument("--out", default="policies/g1edu_antagonist_v0")
    p.add_argument("--num_envs", type=int, default=128)
    p.add_argument("--iterations", type=int, default=300, help="DAgger iterations of --steps steps")
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--native_threads", type=int, default=4)
    p.add_argument("--eval_steps", type=int, default=500)
    p.add_argument("--surgery_only", action="store_true")
    p.add_argument("--task", default="Rugiar-G1Edu-Antagonist")
    a = p.parse_args()

    from . import mdp
    from .antagonist_action import decode, encode_home

    device = "cpu"
    env, wrapped, runner = build(a.num_envs, device, a.native_threads, a.task)
    lay = Layout(env)
    old = torch.load(a.teacher, map_location="cpu", weights_only=False)["actor_state_dict"]
    actor = runner.alg.actor
    actor.load_state_dict(surgery(old, actor.state_dict(), lay))
    teacher = Teacher(old, lay, env, device)
    term = env.action_manager.get_term(mdp.ACTION_TERM)
    mlp = actor.mlp

    def student(obs):
        return mlp(obs["actor"])

    def teacher_raw(_obs):  # v6.8 acting through the muscles (exact inverse decode)
        return encode_home(teacher.targets_pj(), term.mid, term.half_range)

    report = {"teacher": a.teacher, "created_at": time.time()}
    env.reset()
    report["teacher_eval"] = rollout_eval(env, wrapped, teacher_raw, teacher, a.eval_steps)
    print("teacher acting through muscles:", report["teacher_eval"], flush=True)
    env.reset()
    report["surgery_eval"] = rollout_eval(env, wrapped, student, teacher, a.eval_steps)
    print("after surgery:", report["surgery_eval"], flush=True)

    if not a.surgery_only:
        opt = torch.optim.Adam(mlp.parameters(), lr=a.lr)
        env.reset()
        obs = wrapped.get_observations()
        teacher.push(term.targets, torch.arange(env.num_envs))
        t0 = time.time()
        best = (float("inf"), -1, None)
        for it in range(a.iterations):
            beta = max(0.0, 1.0 - it / (0.3 * a.iterations))  # teacher drives early on
            X, Y = [], []
            for _ in range(a.steps):
                with torch.no_grad():
                    y = teacher.targets_pj()
                    raw_s = mlp(obs["actor"])
                    use_t = (torch.rand(env.num_envs, 1) < beta)
                    raw = torch.where(use_t, encode_home(y, term.mid, term.half_range), raw_s)
                    raw = raw + 0.05 * torch.randn_like(raw)  # state diversity
                X.append(obs["actor"].clone())
                Y.append(y)
                obs, _, dones, _ = wrapped.step(raw)
                teacher.push(term.targets, dones.nonzero().flatten())
            X, Y = torch.cat(X), torch.cat(Y)
            # Drop samples from a physics blowup: a non-finite or absurd
            # observation, or a teacher target far outside the joint range.
            # One such batch once took the loss from 0.02 to 1000 and wrecked
            # the student (walk graft, 2026-12-05).
            # (In v6.8 action units: it routinely asks the short-range ankles
            # for a bit past their limits, so a joint-range test is too strict.)
            a_t = (Y - teacher.default[:1]) / teacher.scale_pj
            ok = (torch.isfinite(X).all(-1) & (X.abs() < 100).all(-1) & torch.isfinite(a_t).all(-1)
                  & (a_t.abs() < 10).all(-1))
            X, Y = X[ok], Y[ok]
            for _ in range(4):
                perm = torch.randperm(len(X))
                for mb in perm.split(len(X) // 4):
                    r = mlp(X[mb])
                    tgt = decode(r, term.mid[:1], term.half_range[:1])
                    loss = (((tgt - Y[mb]) / teacher.scale_pj) ** 2).mean()
                    cc = r.view(len(mb), -1, 2).sum(-1)  # keep co-contraction near symmetric
                    loss = loss + 1e-3 * (cc ** 2).mean()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mlp.parameters(), 1.0)
                    opt.step()
            # Keep the best weights seen once the student drives alone.
            if beta == 0.0 and loss.item() < best[0]:
                best = (loss.item(), it, {k: v.clone() for k, v in mlp.state_dict().items()})
            if it % 10 == 0 or it == a.iterations - 1:
                print(f"it {it:4d} beta {beta:.2f} loss {loss.item():.4f} kept {int(ok.sum())}/{len(ok)} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        # Final weights unless the run blew up at the end (one minibatch's
        # loss is noisy: picking its minimum chose a worse student once).
        if best[2] is not None and loss.item() > 10 * max(best[0], 1e-3):
            mlp.load_state_dict(best[2])
            report["best_iteration"] = best[1]
            print(f"keeping iteration {best[1]} (loss {best[0]:.4f})", flush=True)
        env.reset()
        report["distilled_eval"] = rollout_eval(env, wrapped, student, teacher, a.eval_steps)
        print("after distillation:", report["distilled_eval"], flush=True)

    os.makedirs(a.out, exist_ok=True)
    runner.save(os.path.join(a.out, "train_checkpoint.pt"))
    from mjlab.rl import MjlabOnPolicyRunner
    MjlabOnPolicyRunner.export_policy_to_onnx(runner, a.out, "checkpoint.onnx")
    meta = {"task": a.task, "simulator": "mjlab", "category": "g1edu-mjlab-antagonist",
            "base_policy": os.path.basename(os.path.dirname(a.teacher)),
            "trained_via": "graft_policy.py: weight surgery + DAgger distillation from the teacher",
            "graft": report}
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
