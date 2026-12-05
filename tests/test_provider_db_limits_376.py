"""#376: production providers_database.yaml reaches the router.

The shipped catalogue is ``providers:`` followed by a **list** of mappings, and
it nests the credit taxonomy under ``free_quota``.  Every test here reads that
real file rather than a synthetic dict, because synthetic dicts are what hid
the shape mismatch in the first place.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from proxy_app.router_core import RouterCore  # noqa: E402

DB_PATH = ROOT / "config" / "providers_database.yaml"


def _router(provider_configs=None):
    """A RouterCore with only the attributes these methods touch."""
    router = RouterCore.__new__(RouterCore)
    router._providers_db_cache = None
    router.provider_configs = provider_configs or {}
    router.config = {"providers": {}}
    return router


def test_catalogue_is_list_shaped_and_indexed_by_id():
    """The loader must index the list form; ``.get()`` on a list was the bug."""
    assert DB_PATH.exists(), "production catalogue must be present for this test"
    entries = _router()._providers_db_entries()
    assert "groq" in entries
    assert "gemini" in entries
    assert entries["groq"]["id"] == "groq"


def test_nested_free_quota_is_lifted_for_credit_checks():
    cfg = _router()._get_provider_credit_cfg("groq")
    assert cfg["free_type"] == "daily_renewable"
    assert cfg["initial_allowance"] == 14400
    assert cfg["reset_period"] == "daily"


def test_rate_limits_come_from_the_catalogue():
    router = _router()
    groq = router._compute_rate_limits("groq", "llama-3.1-8b-instant", {})
    assert groq["rpm"] == 30
    assert groq["daily"] == 14400

    gemini = router._compute_rate_limits("gemini", "gemini-3-flash-preview", {})
    assert gemini["rpm"] == 15
    assert gemini["daily"] == 1500


def test_router_config_still_overrides_the_catalogue():
    router = _router({"groq": {"rate_limits": {"rpm": 5, "daily": 9}}})
    limits = router._compute_rate_limits("groq", "llama-3.1-8b-instant", {})
    assert limits["rpm"] == 5
    assert limits["daily"] == 9


def test_candidate_caps_still_win_over_both():
    limits = _router()._compute_rate_limits(
        "groq", "llama-3.1-8b-instant", {"conditions": {"max_rpm": 2}}
    )
    assert limits["rpm"] == 2
    assert limits["daily"] == 14400


def test_unknown_provider_stays_unlimited():
    assert _router()._compute_rate_limits("no-such-provider", "x", {}) == {}


def test_lazy_registration_stamps_a_daily_reset_date(tmp_path, monkeypatch):
    """A daily-renewable key without reset_date can never be reset."""
    import rotator_library.telemetry as telemetry_module

    tm = telemetry_module.TelemetryManager(str(tmp_path / "telemetry.db"))
    monkeypatch.setattr(telemetry_module, "_telemetry_manager", tm)

    router = _router()
    assert router._check_credit_exhaustion({}, "groq", "sk-test-376") is True

    status = tm.get_llm_provider_credit_status("groq", "sk-test-376")
    assert status["free_type"] == "daily_renewable"
    assert status["initial_allowance"] == 14400
    assert status["reset_period"] == "daily"
    assert status["reset_date"], "registration must persist a reset_date"


def test_one_time_credit_registration_has_no_reset_date(tmp_path, monkeypatch):
    """``never`` must not invent a daily reset for one-time credits."""
    import rotator_library.telemetry as telemetry_module

    tm = telemetry_module.TelemetryManager(str(tmp_path / "telemetry.db"))
    monkeypatch.setattr(telemetry_module, "_telemetry_manager", tm)

    router = _router()
    # together is one_time_credit / never in the catalogue.
    router._check_credit_exhaustion({}, "together", "sk-test-376b")
    status = tm.get_llm_provider_credit_status("together", "sk-test-376b")
    assert status["free_type"] == "one_time_credit"
    assert status["reset_date"] is None
