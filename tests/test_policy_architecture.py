"""legged_gym/control/architecture.py: layer sizes read from a policy's own
weights, and the no-env fallback (no names guessed for another task)."""
import os

import pytest

torch = pytest.importorskip("torch")
os.environ.setdefault("SIMULATOR", "mjlab")

from legged_gym.control.architecture import describe, read_layers  # noqa: E402


def _save_actor(tmp_path, dims):
    sd = {}
    for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
        sd[f"mlp.{2 * i}.weight"] = torch.zeros(b, a)
        sd[f"mlp.{2 * i}.bias"] = torch.zeros(b)
    sd["distribution.std_param"] = torch.zeros(dims[-1])
    torch.save({"actor_state_dict": sd, "critic_state_dict": {"mlp.0.weight": torch.zeros(1, 9)}},
               tmp_path / "train_checkpoint.pt")


def test_layers_in_forward_order(tmp_path):
    # 12 layers would sort "mlp.10" before "mlp.2" as strings; must be numeric.
    dims = [20, 16, 12, 10, 8, 7, 6, 5, 4]
    _save_actor(tmp_path, dims)
    layers, src = read_layers(tmp_path)
    assert src == "train_checkpoint.pt"
    assert [l["in"] for l in layers] == dims[:-1]
    assert [l["out"] for l in layers] == dims[1:]


def test_other_task_shows_layers_without_names(tmp_path):
    _save_actor(tmp_path, [675, 512, 256, 128, 41])
    d = describe(tmp_path, "Rugiar-G1Edu-Hands", env=None, env_task="Rugiar-G1Edu-Velocity")
    assert [l["out"] for l in d["layers"]] == [512, 256, 128, 41]
    assert d["names_available"] is False and d["inputs"] == [] and "names_note" in d


def test_missing_weights(tmp_path):
    assert read_layers(tmp_path) == ([], "none")
