"""Rugiar-G1Edu-Hands: G1 + Revo 2 asset, and growing agile's actor into it.

Run with .venv-mjlab (conftest.py handles sys.path):
    SIMULATOR=mjlab .venv-mjlab/bin/python -m pytest tests/test_g1_edu_hands.py
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("SIMULATOR", "mjlab")

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

mjlab = pytest.importorskip("mjlab")
import mujoco  # noqa: E402
import torch  # noqa: E402

AGILE = Path(__file__).resolve().parents[1] / "policies" / "unitree_g1_velocity_height_history"


def test_asset_has_41_actuated_dof_and_coupled_fingers():
    from mjlab_tasks.assets.g1_revo2 import ACTUATED_HAND_JOINTS, COUPLED_HAND_JOINTS, get_spec

    m = get_spec().compile()
    names = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt)}
    assert m.njnt == 1 + 29 + 22
    assert set(ACTUATED_HAND_JOINTS) <= names and set(COUPLED_HAND_JOINTS) <= names
    assert len(ACTUATED_HAND_JOINTS) == 12 and m.neq == 10
    assert 33.5 < m.body_mass.sum() < 35.5  # ~35 kg with battery per spec
    d = mujoco.MjData(m)
    prox, dist = m.joint("right_index_proximal_joint"), m.joint("right_index_distal_joint")
    for _ in range(400):
        d.qpos[prox.qposadr] = 1.0
        d.qvel[:] = 0
        mujoco.mj_step(m, d)
    ratio = d.qpos[dist.qposadr][0] / d.qpos[prox.qposadr][0]
    assert 1.05 < ratio < 1.25  # URDF mimic multiplier 1.155


needs_agile = pytest.mark.skipif(not AGILE.exists(), reason="agile policy (PR #30) not present")


@needs_agile
def test_numpy_actor_matches_onnx():
    import onnxruntime as ort

    from mjlab_tasks.velocity.expand_policy import OLD_TERMS, load_agile_actor

    agile = load_agile_actor(str(AGILE))
    sess = ort.InferenceSession(str(AGILE / "checkpoint.onnx"), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    feeds = {}
    for i in sess.get_inputs():
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in i.shape]
        feeds[i.name] = rng.normal(size=shape).astype(np.float32) * 0.3
    q = rng.normal(size=4).astype(np.float32)
    feeds["robot_root_quat_w"] = (q / np.linalg.norm(q))[None]
    out = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, feeds)))
    prefix = {"command": "velocity_height_commands", "base_ang_vel": "base_ang_vel",
              "projected_gravity": "projected_gravity", "joint_pos": "joint_pos",
              "joint_vel": "joint_vel", "actions": "actions"}
    x = np.concatenate([out[f"h_policy_{prefix[t]}_out"].transpose(1, 0, 2).reshape(1, -1) for t in OLD_TERMS], -1)
    np.testing.assert_allclose(agile.forward(x), out["last_action_out"], atol=1e-4)
    np.testing.assert_allclose(
        np.clip(out["last_action_out"] * agile.action_scale + agile.action_offset, -6, 6),
        out["joint_pos"], atol=1e-5)


@needs_agile
def test_expansion_preserves_agile_on_old_columns():
    from mjlab_tasks.velocity.expand_policy import column_map, expand_state_dict, load_agile_actor
    from mjlab_tasks.velocity.g1_edu_hands_env_cfg import POLICY_JOINTS

    agile = load_agile_actor(str(AGILE))
    rng = np.random.default_rng(1)
    action_names = list(reversed(POLICY_JOINTS))  # any order must work
    template = {"mlp.0.weight": torch.zeros(512, 675), "mlp.0.bias": torch.zeros(512),
                "mlp.2.weight": torch.zeros(256, 512), "mlp.2.bias": torch.zeros(256),
                "mlp.4.weight": torch.zeros(128, 256), "mlp.4.bias": torch.zeros(128),
                "mlp.6.weight": torch.zeros(41, 128), "mlp.6.bias": torch.zeros(41),
                "distribution.std_param": torch.ones(41)}
    sd = expand_state_dict(agile, template, POLICY_JOINTS, action_names, command_dim=6)
    x_new = rng.normal(size=(8, 675)).astype(np.float32)  # new columns random on purpose
    old_names = {"command": [f"c{i}" for i in range(4)], "base_ang_vel": list("xyz"),
                 "projected_gravity": list("xyz"), "joint_pos": agile.joint_names,
                 "joint_vel": agile.joint_names, "actions": agile.action_names}
    new_names = {"command": [f"c{i}" for i in range(6)], "base_ang_vel": list("xyz"),
                 "projected_gravity": list("xyz"), "joint_pos": list(POLICY_JOINTS),
                 "joint_vel": list(POLICY_JOINTS), "actions": action_names}
    dims_new = {"command": 6, "base_ang_vel": 3, "projected_gravity": 3, "joint_pos": 41,
                "joint_vel": 41, "actions": 41}
    pairs = column_map(agile.term_dims(), old_names, dims_new, new_names)
    assert len(pairs) == 400
    x_old = np.zeros((8, 400), np.float32)
    for o, n in pairs:
        x_old[:, o] = x_new[:, n]
    h = torch.from_numpy(x_new)
    for i in (0, 2, 4, 6):
        h = h @ sd[f"mlp.{i}.weight"].T + sd[f"mlp.{i}.bias"]
        if i < 6:
            h = torch.nn.functional.elu(h)
    legs = [action_names.index(n) for n in agile.action_names]
    np.testing.assert_allclose(h[:, legs].numpy(), agile.forward(x_old), atol=1e-4)
    others = [i for i in range(41) if i not in legs]
    assert h[:, others].abs().max() == 0  # new joints start exactly at their default pose


@needs_agile
def test_expanded_policy_stands_in_the_hands_env():
    from mjlab_tasks.velocity.expand_policy import build_runner, expand_into_runner, load_agile_actor

    env, runner = build_runner(num_envs=2)
    expand_into_runner(runner, env, load_agile_actor(str(AGILE)))
    policy = runner.get_inference_policy("cpu")
    cmd = env.unwrapped.command_manager.get_term("twist")
    obs = env.get_observations()
    z = []
    for _ in range(150):  # 3 s
        cmd.vel_command_b[:] = 0.0
        cmd.height_command[:] = 0.72
        cmd.grip_command[:] = 0.0
        with torch.no_grad():
            obs, _, dones, _ = env.step(policy(obs))
        z.append(env.unwrapped.scene["robot"].data.root_link_pos_w[:, 2].clone())
        assert not dones.any(), "expanded agile policy fell"
    assert torch.stack(z)[-50:].min() > 0.6


def test_web_grip_command_reaches_the_env():
    """set_command(grip=...) from the control web pins the env's grip
    command, is clamped to the trained range, and shows up in status()."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    from legged_gym.control.mjlab_adapter import MjlabVelocityAdapter, adapter_for_env
    from legged_gym.control.service import ControlService

    cfg = load_env_cfg("Rugiar-G1Edu-Hands", play=True)
    cfg.scene.num_envs = 1
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        adapter = adapter_for_env(env)
        assert isinstance(adapter, MjlabVelocityAdapter)
        assert adapter.grip == [0.0, 0.0]
        svc = ControlService.__new__(ControlService)
        svc.adapter = adapter
        svc.set_command(0.0, 0.0, 0.0, height=0.6, grip=[0.7, 1.4])
        term = env.command_manager.get_term("twist")
        assert adapter.grip == [0.7, 1.0]
        assert torch.allclose(term.grip_command[0], torch.tensor([0.7, 1.0]))
        assert torch.allclose(term.command[0, 3:], torch.tensor([0.6, 0.7, 1.0]))
    finally:
        env.close()


def test_v3_hand_leg_terms_fire_only_when_a_hand_reaches_a_leg():
    """Home pose: no clearance penalty, no contact. A left arm folded into
    the crouched left thigh (found by search, ~3 cm of overlap): both terms
    fire. Also pins the v3 command envelope (no mjlab curriculum override)."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    import mjlab_tasks  # noqa: F401
    from mjlab_tasks.velocity import mdp
    from mjlab_tasks.velocity.g1_edu_hands_env_cfg import POLICY_JOINTS

    cfg = load_env_cfg("Rugiar-G1Edu-Hands", play=True)
    cfg.scene.num_envs = 1
    assert cfg.curriculum == {}
    tw = cfg.commands["twist"]
    assert tw.ranges.lin_vel_x == (-0.6, 1.2) and tw.ranges.ang_vel_z == (-1.0, 1.0)
    assert tw.rel_crouch_envs == 0.5
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        env.reset()
        sensors = ("hand_left_leg_contact", "hand_right_leg_contact")
        env.step(torch.zeros(1, 41))
        assert float(mdp.hand_leg_clearance(env, 0.18)[0]) == 0.0
        assert float(mdp.contact_count(env, sensors)[0]) == 0.0

        rob = env.scene["robot"]
        pose = {"left_shoulder_pitch_joint": -0.989, "left_shoulder_roll_joint": 1.146,
                "left_shoulder_yaw_joint": -1.888, "left_elbow_joint": -0.514,
                "left_wrist_pitch_joint": 0.880, "left_hip_pitch_joint": -1.832,
                "left_hip_roll_joint": -0.175}
        names = list(rob.joint_names)
        q = rob.data.joint_pos.clone()
        scale = env.action_manager.get_term("joint_pos")._scale
        a = torch.zeros(1, 41)
        for k, v in pose.items():
            q[0, names.index(k)] = v
            i = POLICY_JOINTS.index(k)
            a[0, i] = (v - float(rob.data.default_joint_pos[0, names.index(k)])) / float(scale[0, i])
        rob.write_joint_state_to_sim(q, torch.zeros_like(q))
        env.step(a)
        assert float(mdp.hand_leg_clearance(env, 0.18)[0]) > 0.3
        assert float(mdp.contact_count(env, sensors)[0]) >= 1.0
    finally:
        env.close()
