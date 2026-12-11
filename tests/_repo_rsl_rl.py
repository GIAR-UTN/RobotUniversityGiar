"""Guard for tests that need THIS repo's rsl_rl (rsl_rl/ at the root, the Genesis-side fork with
ActorCritic, runner_registry, ...). In the mjlab job, an mjlab test collected earlier (any import of
mjlab_tasks) loads mjlab's own rsl_rl package from site-packages, and Python's module cache then
serves that one to everybody: these tests would fail on a name that package doesn't have. Swapping
modules in sys.modules mid-session is not safe (both packages keep being used, some imports are
lazy), so such a test module skips itself there; the Genesis job runs it in full."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def require_repo_rsl_rl():
    mod = sys.modules.get("rsl_rl")
    # compare with ROOT/rsl_rl itself: in CI the venvs live INSIDE the repo (ROOT/.venv-mjlab/...)
    if mod is not None and not str(getattr(mod, "__file__", "") or "").startswith(str(ROOT / "rsl_rl")):
        pytest.skip(f"another rsl_rl ({mod.__file__}) is already loaded in this session; "
                    "covered by the Genesis job", allow_module_level=True)
