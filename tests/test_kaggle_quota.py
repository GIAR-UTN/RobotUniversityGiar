"""Kaggle weekly-quota meter: parsing Kaggle's response and never blocking the
sim thread (ControlService.kaggle_quota runs there). No network: the fetch is
monkeypatched."""
import threading
import time

from legged_gym.control.backends import kaggle as kb
from legged_gym.control.transport import METHODS

# Recorded from api.kaggle.com on 2026-12-04 (numbers only, no credentials).
RAW = {
    "quotaRefreshTime": "2026-12-05T00:00:00Z",
    "gpuQuota": {"timeUsed": "22683.197s", "timeReserved": "0s",
                 "totalTimeAllowed": "108000s", "minimumTimeAllowed": "108000s",
                 "hasEverRun": True},
    "tpuQuota": {"timeUsed": "0s", "timeReserved": "0s",
                 "totalTimeAllowed": "72000s", "minimumTimeAllowed": "72000s"},
}


def test_parse_quota_response():
    q = kb.parse_quota_response(RAW)
    assert q["resets_at"] == "2026-12-05T00:00:00Z"
    assert q["gpu"]["allowed_h"] == 30.0
    assert q["gpu"]["used_h"] == 6.3
    assert abs(q["gpu"]["remaining_s"] - (108000 - 22683.197)) < 1e-6
    assert q["tpu"]["remaining_h"] == 20.0


def test_reserved_time_counts_against_remaining():
    raw = {"gpuQuota": {"timeUsed": "3600s", "timeReserved": "1800s", "totalTimeAllowed": "7200s"}}
    assert kb.parse_quota_response(raw)["gpu"]["remaining_s"] == 1800


def test_kaggle_quota_is_non_blocking(monkeypatch):
    gate = threading.Event()

    def slow_fetch():
        gate.wait(5)
        return kb.parse_quota_response(RAW)

    monkeypatch.setattr(kb, "kaggle_credentials_available", lambda: True)
    monkeypatch.setattr(kb, "_fetch_quota_blocking", slow_fetch)
    monkeypatch.setattr(kb, "_quota_state",
                        {"data": None, "error": None, "fetched_at": 0.0, "inflight": False})

    t0 = time.time()
    first = kb.kaggle_quota()
    assert time.time() - t0 < 0.5          # answered without waiting on the network
    assert first["state"] == "loading"
    assert kb.kaggle_quota()["state"] == "loading"   # no second fetch thread piles up
    gate.set()
    for _ in range(50):
        if kb.kaggle_quota()["state"] == "ok":
            break
        time.sleep(0.05)
    q = kb.kaggle_quota()
    assert q["state"] == "ok" and q["gpu"]["allowed_h"] == 30.0


def test_fetch_error_keeps_last_good_numbers(monkeypatch):
    monkeypatch.setattr(kb, "kaggle_credentials_available", lambda: True)
    monkeypatch.setattr(kb, "_quota_state", {"data": kb.parse_quota_response(RAW), "error": None,
                                             "fetched_at": 0.0, "inflight": False})

    def boom():
        raise OSError("offline")

    monkeypatch.setattr(kb, "_fetch_quota_blocking", boom)
    kb.kaggle_quota()
    for _ in range(50):
        if kb._quota_state["error"]:
            break
        time.sleep(0.05)
    q = kb.kaggle_quota()
    assert q["state"] == "ok" and q["gpu"]["used_h"] == 6.3
    assert "offline" in q["error"]


def test_not_configured(monkeypatch):
    monkeypatch.setattr(kb, "kaggle_credentials_available", lambda: False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    assert kb.kaggle_quota() == {"available": False, "state": "not_configured"}


def test_exposed_over_websocket():
    assert "kaggle_quota" in METHODS
