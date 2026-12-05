"""Choreography command (mjlab_tasks/velocity/choreography.py): cases load,
eval mode plays case i on env i from step 0 and advances after each step's
duration, and train mode honours rel_choreo_envs. Needs SIMULATOR=mjlab."""
import os

import pytest

pytest.importorskip("mjlab")
os.environ.setdefault("SIMULATOR", "mjlab")

import torch  # noqa: E402

import mjlab_tasks  # noqa: F401,E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402
from mjlab_tasks.velocity.choreography import DEFAULT_STEP_S, load_cases, min_step_s  # noqa: E402


def test_cases_are_well_formed():
    for split in ("train", "validation"):
        cases = load_cases(split)
        assert cases
        for c in cases:
            # A case loops (train mode draws the next case from its first
            # step), so the first step comes from a stop: start/stop timing.
            prev = None
            for i, s in enumerate(c["steps"]):
                assert len(s["cmd"]) == 4
                assert 0.4 <= s["cmd"][3] <= 0.72
                need = min_step_s(prev, s["cmd"])
                assert s.get("dur", DEFAULT_STEP_S) >= need - 1e-6, (
                    f"{c['name']} step {i}: {s.get('dur', DEFAULT_STEP_S)} s leaves no time to stabilize "
                    f"after the transition (needs {need:.1f} s)")
                prev = s["cmd"]
    names = [c["name"] for c in load_cases("all")]
    assert len(names) == len(set(names))


def _env(**twist):
    cfg = load_env_cfg("Rugiar-G1Edu-Hands", play=True)
    cases = load_cases(twist.get("choreo_split", "validation"))
    cfg.scene.num_envs = len(cases)
    for k, v in twist.items():
        setattr(cfg.commands["twist"], k, v)
    return ManagerBasedRlEnv(cfg=cfg, device="cpu"), cases


def test_eval_mode_plays_each_case_in_order():
    env, cases = _env(choreo_eval=True, choreo_split="validation")
    try:
        env.reset()
        term = env.command_manager.get_term("twist")
        assert term.case_id.tolist() == list(range(len(cases)))
        first = cases[0]["steps"]
        assert torch.allclose(term.command[0, :4], torch.tensor(first[0]["cmd"], dtype=torch.float32))
        # Advance the command timers directly (no physics: a robot driven
        # by zero actions falls and resets, which would restart the case).
        term.compute(float(first[0].get("dur", DEFAULT_STEP_S)) + 0.01)
        assert int(term.step_id[0]) == 1
        assert torch.allclose(term.command[0, :4], torch.tensor(first[1]["cmd"], dtype=torch.float32))
        last = len(first) - 1
        for _ in range(last + 2):  # past the end: eval mode holds the last step
            term.compute(10.0)
        assert int(term.step_id[0]) == last
    finally:
        env.close()


def test_train_mode_off_by_default_and_on_when_asked():
    env, _ = _env()
    try:
        env.reset()
        assert not env.command_manager.get_term("twist").in_choreo.any()
    finally:
        env.close()
    env, _ = _env(rel_choreo_envs=1.0, choreo_split="train")
    try:
        env.reset()
        assert env.command_manager.get_term("twist").in_choreo.all()
    finally:
        env.close()


def test_native_engine_matches_mjlab():
    """choreo_native.py re-implements the actor observation, the action
    mapping (finger joints are interleaved with passive ones) and the physics
    loop on plain MuJoCo. Same reset, same policy: it must track mjlab to
    float precision for the first steps (measured 1e-5 at step 10)."""
    import sys
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    sys.path.append(os.path.join(repo, "legged_gym", "scripts"))
    from choreo_native import check_parity
    diffs = check_parity(os.path.join(repo, "policies", "g1edu_hands_v5", "checkpoint.onnx"), n_steps=10, verbose=False)
    assert diffs[0] < 1e-6
    assert max(diffs) < 1e-3, diffs
