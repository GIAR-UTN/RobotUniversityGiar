"""Every method the web or an experiment's scene calls exists on the server (transport.METHODS)."""
import json
import re
from pathlib import Path

from legged_gym.control.transport import METHODS

ROOT = Path(__file__).resolve().parents[1]
CALL = re.compile(r"\b(?:send|call)\(\s*'([a-z_]+)'")


def test_web_calls_only_known_methods():
    used = set()
    for js in (ROOT / "web").glob("*.js"):
        used |= set(CALL.findall(js.read_text()))
    assert used, "no calls found: the pattern is stale"
    assert not used - METHODS, f"web calls unknown methods: {sorted(used - METHODS)}"


def test_experiment_scenes_call_known_methods():
    for p in (ROOT / "experiments").glob("*/experiment.json"):
        watch = json.loads(p.read_text()).get("watch") or {}
        for st in (watch.get("start") or []) + (watch.get("stop") or []):
            assert st["method"] in METHODS, f"{p.parent.name}: unknown method {st['method']}"


def test_docs_page_loads_lazily():
    html = (ROOT / "web" / "index.html").read_text()
    assert 'src="/docs/index.html"' not in html.replace('data-src="/docs/index.html"', "")


def test_every_panel_can_fold():
    """web/fold.js gives the button to a panel whose title comes first: none may lack it."""
    html = (ROOT / "web" / "index.html").read_text()
    assert html.index("/fold.js") < html.index("/app.js")
    for tag, body in re.findall(r'<section class="((?:panel-section|lab-sec)[^>]*)>\s*(.{0,60})', html, re.S):
        assert re.match(r'<div class="section-head"|<h3|<div [^>]*data-fold-head|<button[^>]*id="lab-layers"', body), tag


def test_a_hands_sensors_are_the_light_version_of_its_colour():
    """José, 2026-12-15: left hand blue, right hand orange, and their pressure sensors the same, lighter."""
    puppet = (ROOT / "web/puppet.js").read_text()
    assert "lighten(COLORS[e.part], e.tip != null ? SENSOR" in puppet
    assert "TOUCH" not in puppet


def test_picked_lines_sit_between_the_network_and_the_rewards():
    page = (ROOT / "web/index.html").read_text()
    at = [page.index(f'id="{i}"') for i in ("lab-sec-net", "lab-sec-wires", "lab-sec-strip")]
    assert at == sorted(at)


def test_the_ends_of_the_network_travel_in_16_bits():
    import base64

    import numpy as np

    from legged_gym.control.neuro_lab import _q16
    x = np.array([9.81, 0.1, -0.02, 0.0], np.float32)
    b64, scale, bits = _q16(x)
    back = np.frombuffer(base64.b64decode(b64), "<i2") / 32767 * scale
    assert bits == 16 and np.allclose(back, x, atol=1e-3)


def test_training_only_looks_and_operation_drives():
    """José, 2026-12-16: the options beside the ellipse are the experiment's; WATCH shows it, nothing to set."""
    page = (ROOT / "web/index.html").read_text()
    lab = page[page.index('id="lab-sec-top"'):]
    for option in ("random-points", "order-a", "stick-zone", "sticks-clear", "chk-local-control", "speed-limit-slider"):
        assert page.count(f'id="{option}"') == 1 and f'id="{option}"' not in lab, option
    assert 'id="lab-ctl-map"' in lab
