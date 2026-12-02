"""deploy_real/g1_height_real.py — agile's velocity-height LEAPP policy on the
real G1. No robot or DDS needed."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("SIMULATOR", "genesis")

pytest.importorskip("onnxruntime")

from deploy_real.g1_dwaq_real import (  # noqa: E402
    HOLD, NUM_JOINTS, POLICY, ActiveSupervisor, Buttons, load_controller,
)
from deploy_real.g1_height_real import (  # noqa: E402
    STANDING_HEIGHT, HeightController, height_from_stick,
)

POLICY_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "policies", "unitree_g1_velocity_height_history")
pytestmark = pytest.mark.skipif(not os.path.isdir(POLICY_DIR),
                                reason="height policy not present (Javier's PR not merged)")


def _ctrl():
    ctrl = load_controller(POLICY_DIR)
    assert isinstance(ctrl, HeightController)
    return ctrl


def test_onnx_leg_gains_match_leapp_yaml_gains():
    ctrl = _ctrl()
    c = ctrl.c
    ctrl.step(c.default_pos_sdk(), np.zeros(NUM_JOINTS), [1, 0, 0, 0], [0, 0, 0], [0, 0, 0, 0.72])
    kp, kd = ctrl.last_gains
    np.testing.assert_allclose(np.asarray(kp).reshape(-1), c.stiffness_sdk[c.action_joint_ids_map], rtol=1e-5)
    np.testing.assert_allclose(np.asarray(kd).reshape(-1), c.damping_sdk[c.action_joint_ids_map], rtol=1e-5)


def test_upper_body_holds_default_pose():
    ctrl = _ctrl()
    c = ctrl.c
    rng = np.random.default_rng(0)
    q = c.default_pos_sdk() + rng.normal(scale=0.05, size=NUM_JOINTS).astype(np.float32)
    target = ctrl.step(q, np.zeros(NUM_JOINTS), [1, 0, 0, 0], [0, 0, 0], [0, 0, 0, 0.72])
    upper = np.setdiff1d(np.arange(NUM_JOINTS), c.action_joint_ids_map)
    np.testing.assert_allclose(target[upper], c.default_pos_sdk()[upper])
    assert np.all(np.isfinite(target))


def test_crouch_command_bends_knees_more_than_standing():
    """Open-loop sanity: from the same standing state, a 0.40 m command asks for
    more knee flexion than 0.72 m (knees are SDK 3 and 9)."""
    targets = {}
    for h in (0.72, 0.40):
        ctrl = _ctrl()
        q = ctrl.c.default_pos_sdk()
        for _ in range(25):
            t = ctrl.step(q, np.zeros(NUM_JOINTS), [1, 0, 0, 0], [0, 0, 0], [0, 0, 0, h])
        targets[h] = t
    assert targets[0.40][[3, 9]].mean() > targets[0.72][[3, 9]].mean() + 0.1


def test_height_stick_mapping():
    assert height_from_stick(0.0) == pytest.approx(STANDING_HEIGHT)
    assert height_from_stick(1.0) == pytest.approx(STANDING_HEIGHT)  # pushing up never exceeds standing
    assert height_from_stick(-1.0) == pytest.approx(0.40)
    assert height_from_stick(-0.5) == pytest.approx(0.56)


def test_command_clipped_to_envelope():
    ctrl = _ctrl()
    c = ctrl.c
    ctrl.step(c.default_pos_sdk(), np.zeros(NUM_JOINTS), [1, 0, 0, 0], [0, 0, 0], [9, -9, 9, 0.1])
    hist = ctrl._history["h_policy_velocity_height_commands_in"]
    np.testing.assert_allclose(hist[-1].reshape(-1), [1.5, -0.5, 1.0, 0.40], atol=1e-6)


def test_supervisor_runs_height_contract():
    ctrl = _ctrl()
    sup = ActiveSupervisor(ctrl.c)
    q = np.zeros(NUM_JOINTS, np.float32)
    sup.tick(0.0, q, [1, 0, 0, 0], 0.0, Buttons(start=True))
    sup.tick(3.0, q, [1, 0, 0, 0], 0.0, Buttons())
    assert sup.phase == HOLD
    target = ctrl.step(q, np.zeros(NUM_JOINTS), [1, 0, 0, 0], [0, 0, 0], [0, 0, 0, 0.72])
    phase, q_cmd, kp, _ = sup.tick(3.1, q, [1, 0, 0, 0], 0.0, Buttons(a=True), target)
    assert phase == POLICY
    assert kp[12] == pytest.approx(300.0)  # waist yaw: LEAPP gain, not DWAQ's
