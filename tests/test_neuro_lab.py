"""Neuro lab: the shadow network is the real one, a permutation changes nothing, and the
analysis finds neurons planted to answer to one body part."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from legged_gym.control.neuro_lab import ShadowMLP, analyse_run, permute_mlp  # noqa: E402


def _actor(tmp_path, sizes=(12, 16, 8, 4)):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [torch.nn.Linear(a, b), torch.nn.ELU()]
    mlp = torch.nn.Sequential(*layers[:-1])
    sd = {f"mlp.{k}": v for k, v in mlp.state_dict().items()}
    sd["distribution.std_param"] = torch.ones(sizes[-1])
    path = tmp_path / "train_checkpoint.pt"
    torch.save({"actor_state_dict": sd}, path)
    return mlp, path


def test_shadow_matches_torch(tmp_path):
    mlp, path = _actor(tmp_path)
    net = ShadowMLP(path, "elu")
    assert net.sizes == [12, 16, 8, 4]
    x = torch.randn(12)
    layers = net.forward(x.numpy())
    assert len(layers) == 4
    np.testing.assert_allclose(layers[-1], mlp(x).detach().numpy(), atol=1e-5)


def test_permutation_keeps_the_function(tmp_path):
    mlp, path = _actor(tmp_path)
    net = ShadowMLP(path, "elu")
    rng = np.random.default_rng(0)
    perms = {1: rng.permutation(16), 2: rng.permutation(8)}
    W, B = permute_mlp(net.weights, net.biases, perms)
    x = rng.normal(size=12).astype(np.float32)
    h = x
    for i, (w, b) in enumerate(zip(W, B)):
        h = w @ h + b
        if i < len(W) - 1:
            h = np.where(h > 0, h, np.expm1(np.minimum(h, 0)))
    np.testing.assert_allclose(h, net.forward(x)[-1], atol=1e-5)
    # Neuron j of the permuted layer is neuron perm[j] of the original one.
    hidden = net.forward(x)[1]
    pre = W[0] @ x + B[0]
    np.testing.assert_allclose(hidden[perms[1]], np.where(pre > 0, pre, np.expm1(np.minimum(pre, 0))), atol=1e-5)
    with pytest.raises(ValueError):
        permute_mlp(net.weights, net.biases, {1: [0, 0, 1]})


def test_analysis_finds_planted_modules():
    rng = np.random.default_rng(1)
    dt, parts = 0.02, ["left_hand", "right_hand"]
    trials, t0 = [], 0.0
    for rep in range(3):
        for p in parts:
            trials.append({"part": p, "rest": [t0, t0 + 1.0], "shake": [t0 + 1.0, t0 + 2.0], "valid": True})
            t0 += 3.0
    t = np.arange(0, t0, dt)
    x = rng.normal(0, 0.1, size=(t.size, 10)).astype(np.float32)
    for tr in trials:
        m = (t >= tr["shake"][0]) & (t < tr["shake"][1])
        wave = np.sin(2 * np.pi * 2.5 * t[m])
        cols = [0, 1, 2] if tr["part"] == "left_hand" else [3, 4]
        x[np.ix_(m, cols)] += 2.0 * wave[:, None]
        x[m, 5] += 2.0 * wave  # answers to both: integration
    res = analyse_run(t, [x], trials, parts)
    labels = res["layers"][0]["labels"]
    assert labels[:3] == ["left_hand"] * 3
    assert labels[3:5] == ["right_hand"] * 2
    assert labels[5] == "integration"
    assert set(labels[6:]) == {"quiet"}
    order = res["layers"][0]["order"]
    assert sorted(order) == list(range(10))
    assert set(order[:3]) == {0, 1, 2} and set(order[3:5]) == {3, 4}


def test_protocol_schedule_is_fixed_by_its_seed():
    """The page draws the schedule before the run, so the run must follow the same order."""
    from legged_gym.control.neuro_lab import DEFAULT_PROTOCOL, plan_trials
    proto = dict(DEFAULT_PROTOCOL, repeats=1)
    a, b = plan_trials(proto), plan_trials(dict(proto))
    assert [t["label"] for t in a] == [t["label"] for t in b]
    assert len(a) == len(proto["parts"]) * len(proto["axes"])
    period = proto["rest_s"] + proto["shake_s"] + proto["recover_s"]
    assert a[1]["t_rest"] == period and a[0]["t_shake"] == proto["rest_s"]


def test_hand_pinch_protocol_is_a_still_pin_on_the_hands():
    from legged_gym.control.neuro_lab import load_definition, plan_trials
    d = load_definition("hand-pinch")
    p = d["protocol"]
    assert p["stimulus"] == "pin" and p["still"] is True
    assert set(p["parts"]) == {"left_hand", "right_hand"}
    sched = plan_trials(p)
    assert len(sched) == 2 * 3 * p["repeats"]
    assert sched == plan_trials(p)
