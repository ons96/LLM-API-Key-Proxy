"""Quota ledger wiring in the router (task-board #1470).

``test_quota_ledger.py`` covers the module itself. These tests prove the router
actually consults it, and that only a real usage cap -- never a bare 429 -- takes
a provider out of the candidate list.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from proxy_app.router_core import ErrorCategory, RouterCore  # noqa: E402
from proxy_app.routing import quota_ledger  # noqa: E402


class _RateLimiter:
    async def record_rate_limit_hit(self, *args, **kwargs):
        return None

    async def can_use_provider(self, *args, **kwargs):
        return True, ""

    async def reserve_request(self, *args, **kwargs):
        return True, ""


class _Stub:
    """Just enough of RouterCore to exercise the ledger wiring."""

    config = {"providers": {}}
    rate_limiter = _RateLimiter()
    _ledger = RouterCore._ledger  # the real accessor, not a re-implementation

    def _has_multiple_api_keys(self, provider: str) -> bool:
        return False

    def _get_metrics(self, provider: str, model: str):
        return SimpleNamespace(cooldown_until=0.0)

    def _resolve_llm_api_keys(self, candidate_cfg, provider: str):
        return ["test-key"]

    def _compute_rate_limits(self, provider: str, model: str, candidate_cfg):
        return {}

    def _check_credit_exhaustion(self, candidate_cfg, provider: str, selected_key):
        return True


async def _cool_down(stub: _Stub, text: str, retry_after=None) -> None:
    await RouterCore._apply_error_cooldown(
        stub, "groq", "llama-3.3-70b", ErrorCategory.RATE_LIMIT, retry_after, text
    )


async def test_usage_cap_marks_the_provider_exhausted():
    stub = _Stub()
    await _cool_down(stub, "You exceeded your current quota, please check your plan")

    decision = quota_ledger.get_ledger().decide("groq", "llama-3.3-70b")
    assert decision.should_fallback
    assert "exhausted" in decision.reason


async def test_bare_throttle_never_marks_exhaustion():
    stub = _Stub()
    await _cool_down(stub, "Rate limit reached for requests, please try again in 20s")

    decision = quota_ledger.get_ledger().decide("groq", "llama-3.3-70b")
    assert not decision.should_fallback, (
        "a throttle must not drop the provider for the rest of the day (#378)"
    )


async def test_exhausted_candidate_is_skipped_by_the_router():
    await _cool_down(_Stub(), "daily limit reached, quota exhausted")

    kept = await RouterCore._check_conditions(_Stub(), {}, "groq", "llama-3.3-70b")
    assert kept is False


async def test_healthy_candidate_still_passes():
    kept = await RouterCore._check_conditions(_Stub(), {}, "groq", "llama-3.3-70b")
    assert kept is True
