"""Grow a trained policy into a bigger family: agile's velocity-height actor
(12 leg actions, 29 joints observed) -> Rugiar-G1Edu-Hands (41 actions).

Function-preserving expansion (Net2Net-style, applied to the input and output
layers only; the hidden layers 512-256-128 are copied unchanged):

  * first layer: every old observation column is copied to the column that
    holds the same quantity in the new layout (same term, same history
    frame, same joint/command name). Every new column (hand joints,
    new-joint last actions, grip command) starts at exactly 0, so at step 0
    the new actor ignores them;
  * output layer: the 12 leg rows are copied; every new row (waist, arms,
    wrists, fingers) starts at exactly 0, so those joints start at their
    default pose (target = default + scale*a). Zero rows still learn: their
    gradient is the hidden activation, which is not zero (GradMax 2022);
  * leg action scale/offset are identical in both tasks (checked), so the
    leg joint targets the new actor commands are the agile ones;
  * per-joint exploration std is set fresh (the ONNX does not carry agile's).

The critic is not in the ONNX export, so it starts from scratch.

    python -m mjlab_tasks.velocity.expand_policy \
        --onnx policies/unitree_g1_velocity_height_history \
        --out logs/rsl_rl/rugiar_g1_edu_hands/expanded/model_0.pt

then train with legged_gym/scripts/mjlab_train.py --from_checkpoint <out>.
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

import numpy as np
import torch

HISTORY = 5
# agile's term order and per-frame widths (its ONNX 'cat' node).
OLD_TERMS = ("command", "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions")


@dataclass
class AgileActor:
    weights: list  # [(W, b)] x 4, torch layout (out, in)
    joint_names: list  # 29, policy order
    action_names: list  # 12
    action_scale: np.ndarray
    action_offset: np.ndarray

    def term_dims(self) -> dict:
        return {"command": 4, "base_ang_vel": 3, "projected_gravity": 3,
                "joint_pos": 29, "joint_vel": 29, "actions": 12}

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = x
        for i, (w, b) in enumerate(self.weights):
            h = h @ w.T + b
            if i < 3:
                h = np.where(h > 0, h, np.expm1(np.minimum(h, 0.0)))  # ELU(alpha=1)
        return h


def load_agile_actor(policy_dir: str) -> AgileActor:
    import onnx
    import yaml
    from onnx import numpy_helper

    model = onnx.load(os.path.join(policy_dir, "checkpoint.onnx"))
    inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    gemms = [n for n in model.graph.node if n.op_type == "Gemm"]
    if len(gemms) != 4:
        raise ValueError("expected a 4-layer MLP actor, found %d Gemm nodes" % len(gemms))
    weights = [(inits[g.input[1]].astype(np.float32), inits[g.input[2]].astype(np.float32)) for g in gemms]
    scale = offset = None
    for n in model.graph.node:  # joint_pos = clip(a * scale + offset)
        if n.op_type == "Mul" and n.input[0] == gemms[-1].output[0]:
            scale = inits[n.input[1]].reshape(-1)
            mul_out = n.output[0]
    for n in model.graph.node:
        if n.op_type == "Add" and scale is not None and n.input[0] == mul_out:
            offset = inits[n.input[1]].reshape(-1)
    with open(os.path.join(policy_dir, "leapp.yaml")) as f:
        names = yaml.safe_load(f)["agile"]["articulations"]["robot"]["joint_names"]
    with open(os.path.join(policy_dir, "deploy.yaml")) as f:
        leapp = yaml.safe_load(f)["leapp"]
    sdk_names = [None] * 29
    for policy_i, sdk_i in enumerate(leapp["joint_ids_map"]):
        sdk_names[sdk_i] = names[policy_i]
    action_names = [sdk_names[i] for i in leapp["action_joint_ids_map"]]
    return AgileActor(weights, list(names), action_names, scale, offset)


def column_map(old_dims: dict, old_names: dict, new_dims: dict, new_names: dict) -> list:
    """[(old_col, new_col)] for every old observation column, matching term,
    history frame (oldest first) and element name."""
    pairs = []
    old_off = new_off = 0
    off_old, off_new = {}, {}
    for t in OLD_TERMS:
        off_old[t] = old_off
        old_off += old_dims[t] * HISTORY
    for t in new_dims:
        off_new[t] = new_off
        new_off += new_dims[t] * HISTORY
    for t in OLD_TERMS:
        new_index = {n: i for i, n in enumerate(new_names[t])}
        for f in range(HISTORY):
            for i_old, name in enumerate(old_names[t]):
                i_new = new_index[name]
                pairs.append((off_old[t] + f * old_dims[t] + i_old, off_new[t] + f * new_dims[t] + i_new))
    return pairs


def expand_state_dict(agile: AgileActor, template: dict, obs_joint_names: list, action_names: list,
                      command_dim: int, std_legs: float = 0.25, std_upper: float = 0.2,
                      std_fingers: float = 0.4) -> dict:
    """Return a copy of ``template`` (the new actor's state_dict) with agile's
    function embedded."""
    sd = {k: v.clone() for k, v in template.items()}
    n_act = len(action_names)
    new_dims = {"command": command_dim, "base_ang_vel": 3, "projected_gravity": 3,
                "joint_pos": len(obs_joint_names), "joint_vel": len(obs_joint_names), "actions": n_act}
    old_names = {"command": [f"c{i}" for i in range(4)], "base_ang_vel": ["x", "y", "z"],
                 "projected_gravity": ["x", "y", "z"], "joint_pos": agile.joint_names,
                 "joint_vel": agile.joint_names, "actions": agile.action_names}
    new_names = {"command": [f"c{i}" for i in range(command_dim)], "base_ang_vel": ["x", "y", "z"],
                 "projected_gravity": ["x", "y", "z"], "joint_pos": list(obs_joint_names),
                 "joint_vel": list(obs_joint_names), "actions": list(action_names)}
    (w0, b0), (w1, b1), (w2, b2), (w3, b3) = [(torch.from_numpy(w), torch.from_numpy(b)) for w, b in agile.weights]
    first = torch.zeros_like(sd["mlp.0.weight"])
    for old_c, new_c in column_map(agile.term_dims(), old_names, new_dims, new_names):
        first[:, new_c] = w0[:, old_c]
    sd["mlp.0.weight"], sd["mlp.0.bias"] = first, b0.clone()
    sd["mlp.2.weight"], sd["mlp.2.bias"] = w1.clone(), b1.clone()
    sd["mlp.4.weight"], sd["mlp.4.bias"] = w2.clone(), b2.clone()
    out_w = torch.zeros_like(sd["mlp.6.weight"])
    out_b = torch.zeros(n_act)
    index = {n: i for i, n in enumerate(action_names)}
    for i_old, name in enumerate(agile.action_names):
        out_w[index[name]] = w3[i_old]
        out_b[index[name]] = b3[i_old]
    sd["mlp.6.weight"], sd["mlp.6.bias"] = out_w, out_b
    std = torch.full((n_act,), std_upper)
    for name, i in index.items():
        if name in agile.action_names:
            std[i] = std_legs
        elif any(f in name for f in ("thumb", "index", "middle", "ring", "pinky")):
            std[i] = std_fingers
    if "distribution.std_param" in sd:
        sd["distribution.std_param"] = std
    return sd


def check_leg_scales(agile: AgileActor, action_names: list, scale: torch.Tensor, offset: torch.Tensor) -> None:
    index = {n: i for i, n in enumerate(action_names)}
    for i_old, name in enumerate(agile.action_names):
        j = index[name]
        if abs(float(scale[j]) - float(agile.action_scale[i_old])) > 1e-4:
            raise ValueError(f"{name}: scale {float(scale[j])} != agile {agile.action_scale[i_old]}")
        if abs(float(offset[j]) - float(agile.action_offset[i_old])) > 1e-4:
            raise ValueError(f"{name}: offset {float(offset[j])} != agile {agile.action_offset[i_old]}")


def build_runner(num_envs: int = 1, device: str = "cpu"):
    from dataclasses import asdict

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    import mjlab_tasks  # noqa: F401  (registers the tasks)

    cfg = load_env_cfg("Rugiar-G1Edu-Hands")
    cfg.scene.num_envs = num_envs
    rl = load_rl_cfg("Rugiar-G1Edu-Hands")
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device), clip_actions=rl.clip_actions)
    runner = MjlabOnPolicyRunner(env, asdict(rl), None, device)
    return env, runner


def expand_into_runner(runner, env, agile: AgileActor) -> None:
    from .g1_edu_hands_env_cfg import POLICY_JOINTS

    term = env.unwrapped.action_manager.get_term("joint_pos")
    action_names = list(term.target_names)
    check_leg_scales(agile, action_names, term._scale[0], term._offset[0])
    command_dim = env.unwrapped.command_manager.get_command("twist").shape[-1]
    sd = expand_state_dict(agile, runner.alg.actor.state_dict(), POLICY_JOINTS, action_names, command_dim)
    runner.alg.actor.load_state_dict(sd)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx", default="policies/unitree_g1_velocity_height_history")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    agile = load_agile_actor(a.onnx)
    env, runner = build_runner()
    expand_into_runner(runner, env, agile)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    runner.save(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
