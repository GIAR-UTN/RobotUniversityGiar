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
