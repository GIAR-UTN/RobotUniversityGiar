"""deploy_real/g1_dwaq_real.py must feed the DWAQ ONNX exactly what the sim
path does (legged_gym/control/policy.py's OnnxHistoryObsPolicy, which was
validated against GIAR's deploy_mujoco2026). No robot, no DDS needed."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# legged_gym/__init__ insists on a simulator; this test only needs the ONNX wrapper.
os.environ.setdefault("SIMULATOR", "genesis")

onnxruntime = pytest.importorskip("onnxruntime")
torch = pytest.importorskip("torch")

from deploy_real.g1_dwaq_real import (  # noqa: E402
    DEFAULT_POLICY_DIR,
    NUM_JOINTS,
    DwaqContract,
    DwaqController,
    load_controller,
    projected_gravity_b,
)
from legged_gym.control.policy import load_onnx_backend  # noqa: E402

ONNX = os.path.join(DEFAULT_POLICY_DIR, "checkpoint.onnx")


def _random_quat(rng):
    q = rng.normal(size=4)
    return (q / np.linalg.norm(q)).astype(np.float32)


def test_projected_gravity_matches_scipy():
    Rotation = pytest.importorskip("scipy.spatial.transform").Rotation
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = _random_quat(rng)
        ref = Rotation.from_quat(np.roll(q, -1)).inv().apply([0.0, 0.0, -1.0])
        np.testing.assert_allclose(projected_gravity_b(q), ref, atol=1e-5)
    np.testing.assert_allclose(projected_gravity_b([1, 0, 0, 0]), [0, 0, -1], atol=1e-7)


def test_contract_rejects_bad_joint_map():
    import yaml

    with open(os.path.join(DEFAULT_POLICY_DIR, "deploy.yaml")) as f:
        cfg = yaml.safe_load(f)
    cfg["joint_ids_map"] = list(range(28)) + [0]
    with pytest.raises(ValueError):
        DwaqContract(cfg)


def test_default_pose_gives_default_target_for_zero_action():
    ctrl = load_controller()
    np.testing.assert_allclose(ctrl.target_sdk(), ctrl.c.default_pos_sdk(), atol=1e-7)


def test_matches_sim_wrapper_over_several_steps():
    ctrl = load_controller()
    c = ctrl.c
    sim = load_onnx_backend(ONNX, num_envs=1, num_obs=100)
    default_sdk = c.default_pos_sdk()
    rng = np.random.default_rng(1)
    last_action_sdk = np.zeros(NUM_JOINTS, dtype=np.float32)
    cmd = np.array([0.4, 0.0, 0.2], dtype=np.float32)

    for step in range(12):
        q = default_sdk + rng.normal(scale=0.1, size=NUM_JOINTS).astype(np.float32)
        dq = rng.normal(scale=0.5, size=NUM_JOINTS).astype(np.float32)
        quat = _random_quat(rng) if step % 4 == 3 else np.array([0.99, 0.05, -0.03, 0.1], np.float32)
        quat = quat / np.linalg.norm(quat)
        gyro = rng.normal(scale=0.3, size=3).astype(np.float32)

        gait = ctrl.gait_phase()  # phase for THIS step, before step() advances it
        sim_obs = np.concatenate([
            gyro, projected_gravity_b(quat), cmd,
            q - default_sdk, dq, last_action_sdk, gait,
        ]).astype(np.float32)[None, :]
        sim_action_sdk = sim.step(torch.from_numpy(sim_obs)).numpy().reshape(-1)

        ctrl.step(q, dq, quat, gyro, cmd)
        real_action_sdk = np.zeros(NUM_JOINTS, dtype=np.float32)
        real_action_sdk[c.joint_ids_map] = ctrl.raw_action

        np.testing.assert_allclose(real_action_sdk, sim_action_sdk, atol=1e-5,
                                   err_msg="step %d diverged from the sim wrapper" % step)
        last_action_sdk = sim_action_sdk.astype(np.float32)


def test_command_is_clipped_to_trained_range():
    ctrl = load_controller()
    terms = ctrl.terms(ctrl.c.default_pos_sdk(), np.zeros(NUM_JOINTS), [1, 0, 0, 0], [0, 0, 0],
                       [5.0, -5.0, 9.0])
    np.testing.assert_allclose(terms["velocity_commands"], [1.0, -0.4, 1.57], atol=1e-6)


# ---------------------------------------------------------------- active-mode supervisor
from deploy_real.g1_dwaq_real import (  # noqa: E402
    DAMPING, DAMPING_KD, HOLD, POLICY, RAMP, WAIT, ActiveSupervisor, Buttons,
)

UPRIGHT = [1.0, 0.0, 0.0, 0.0]


def _sup():
    ctrl = load_controller()
    return ActiveSupervisor(ctrl.c, ramp_seconds=3.0, max_tilt_deg=40.0), ctrl.c


def test_wait_publishes_nothing_until_start():
    sup, c = _sup()
    q = np.zeros(NUM_JOINTS, np.float32)
    for t in range(5):
        phase, q_cmd, kp, kd = sup.tick(float(t), q, UPRIGHT, 0.0, Buttons())
        assert phase == WAIT and q_cmd is None
    # a stale state or a tilted (hanging, swinging) robot must not trip WAIT
    phase, q_cmd, _, _ = sup.tick(5.0, q, [0.7, 0.7, 0, 0], 5.0, Buttons())
    assert phase == WAIT and q_cmd is None


def test_ramp_interpolates_then_holds_default():
    sup, c = _sup()
    q0 = np.full(NUM_JOINTS, 0.5, np.float32)
    phase, q_cmd, kp, kd = sup.tick(10.0, q0, UPRIGHT, 0.0, Buttons(start=True))
    assert phase == RAMP
    np.testing.assert_allclose(q_cmd, q0, atol=1e-6)
    np.testing.assert_allclose(kp, c.stiffness_sdk)
    _, q_mid, _, _ = sup.tick(11.5, q0, UPRIGHT, 0.0, Buttons())
    np.testing.assert_allclose(q_mid, 0.5 * q0 + 0.5 * c.default_pos_sdk(), atol=1e-6)
    sup.tick(13.0, q0, UPRIGHT, 0.0, Buttons())
    phase, q_cmd, _, _ = sup.tick(13.1, q0, UPRIGHT, 0.0, Buttons())
    assert phase == HOLD
    np.testing.assert_allclose(q_cmd, c.default_pos_sdk(), atol=1e-6)


def _to_hold(sup):
    q = np.zeros(NUM_JOINTS, np.float32)
    sup.tick(0.0, q, UPRIGHT, 0.0, Buttons(start=True))
    sup.tick(3.0, q, UPRIGHT, 0.0, Buttons())
    assert sup.phase == HOLD
    return q


def test_policy_only_after_a_and_uses_policy_target():
    sup, c = _sup()
    q = _to_hold(sup)
    target = c.default_pos_sdk() + 0.1
    phase, q_cmd, _, _ = sup.tick(3.1, q, UPRIGHT, 0.0, Buttons(), target)
    assert phase == HOLD  # target ignored without A
    phase, q_cmd, _, _ = sup.tick(3.2, q, UPRIGHT, 0.0, Buttons(a=True), target)
    assert phase == POLICY
    np.testing.assert_allclose(q_cmd, target)


@pytest.mark.parametrize("kwargs,reason", [
    (dict(buttons=Buttons(select=True)), "operator"),
    (dict(buttons=Buttons(l2=True, b=True)), "operator"),
    (dict(age=0.5), "stale"),
    (dict(quat=[0.85, 0.53, 0.0, 0.0]), "tilt"),  # ~64 deg roll
    (dict(target=np.full(NUM_JOINTS, np.nan, np.float32)), "finite"),
])
def test_every_trip_latches_damping(kwargs, reason):
    sup, c = _sup()
    q = _to_hold(sup)
    sup.tick(3.2, q, UPRIGHT, 0.0, Buttons(a=True), c.default_pos_sdk())
    assert sup.phase == POLICY
    phase, q_cmd, kp, kd = sup.tick(
        3.3, q, kwargs.get("quat", UPRIGHT), kwargs.get("age", 0.0),
        kwargs.get("buttons", Buttons()), kwargs.get("target", c.default_pos_sdk()))
    assert phase == DAMPING and reason in sup.reason
    np.testing.assert_allclose(kp, 0.0)
    np.testing.assert_allclose(kd, DAMPING_KD)
    # latched: pressing A / START again never leaves DAMPING
    phase, _, kp, _ = sup.tick(4.0, q, UPRIGHT, 0.0, Buttons(a=True, start=True), c.default_pos_sdk())
    assert phase == DAMPING and np.all(kp == 0.0)


def test_tilt_within_limit_does_not_trip():
    sup, c = _sup()
    q = _to_hold(sup)
    phase, _, _, _ = sup.tick(3.1, q, [0.96, 0.28, 0.0, 0.0], 0.0, Buttons())  # ~33 deg
    assert phase == HOLD
