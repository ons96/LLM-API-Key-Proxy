"""Tests for #1541 (credit-exhaustion cooldown) and #1542 (hard quota
fast-fallback), plus the redirect-alias pointer used for p0-minimax-m3."""

import time

import pytest
from fastapi import HTTPException
from unittest.mock import AsyncMock

from src.proxy_app.router_core import (
    ErrorCategory,
    RouterCore,
    is_quota_exhaustion,
    is_retryable_error_category,
    quota_exhaustion_text,
)


class HttpError(Exception):
    def __init__(self, message, status_code=None, body=None):
        super().__init__(message)
        self.status_code = status_code
        if body is not None:
            self.body = body


@pytest.mark.asyncio
async def test_credit_exhaustion_403_is_quota_exhausted_not_auth():
    router = RouterCore()
    error = HttpError(
        "403 This key has $0.000020 left and this request needs $0.000120.",
        status_code=403,
    )
    category, cooldown = await router._classify_error(error)
    assert category == ErrorCategory.QUOTA_EXHAUSTED
    assert cooldown and cooldown >= 60
    assert is_quota_exhaustion(error) is True
    assert quota_exhaustion_text(str(error)) is True


@pytest.mark.asyncio
async def test_plain_403_stays_auth_error():
    router = RouterCore()
    category, cooldown = await router._classify_error(
        HttpError("403 Forbidden: invalid API key", status_code=403)
    )
    assert category == ErrorCategory.AUTH_ERROR
    assert cooldown is None


@pytest.mark.asyncio
async def test_402_is_quota_exhausted():
    router = RouterCore()
    category, cooldown = await router._classify_error(
        HttpError("402 Payment required", status_code=402)
    )
    assert category == ErrorCategory.QUOTA_EXHAUSTED
    assert cooldown and cooldown >= 60


@pytest.mark.asyncio
async def test_hard_daily_limit_429_is_not_retried():
    router = RouterCore()
    error = HttpError(
        "429 Free-model daily request limit reached (50 requests/day). Use minimax-m2.5.",
        status_code=429,
    )
    category, cooldown = await router._classify_error(error)
    assert category == ErrorCategory.QUOTA_EXHAUSTED
    assert is_retryable_error_category(category) is False
    assert cooldown and cooldown >= 60


@pytest.mark.asyncio
async def test_soft_429_keeps_retry_and_short_retry_after():
    router = RouterCore()
    error = HttpError("429 Too many requests", status_code=429)
    error.response = type("R", (), {"headers": {"retry-after": "5"}})()
    category, cooldown = await router._classify_error(error)
    assert category == ErrorCategory.RATE_LIMIT
    assert is_retryable_error_category(category) is True
    assert cooldown == 5


def test_retry_gate_only_allows_transient_and_rate_limit():
    assert is_retryable_error_category(ErrorCategory.TRANSIENT) is True
    assert is_retryable_error_category(ErrorCategory.RATE_LIMIT) is True
    assert is_retryable_error_category(ErrorCategory.QUOTA_EXHAUSTED) is False
    assert is_retryable_error_category(ErrorCategory.AUTH_ERROR) is False


@pytest.mark.asyncio
async def test_quota_cooldown_sets_usage_cap_and_long_cooldown():
    router = RouterCore()
    router.config["routing"]["quota_exhausted_cooldown_seconds"] = 86400
    router.rate_limiter.record_rate_limit_hit = AsyncMock()
    await router._apply_error_cooldown(
        "testprov-no-keys",
        "model-x",
        ErrorCategory.QUOTA_EXHAUSTED,
        86400,
        "This key has $0.000020 left and this request needs $0.000120.",
    )
    router.rate_limiter.record_rate_limit_hit.assert_awaited_once()
    kwargs = router.rate_limiter.record_rate_limit_hit.call_args.kwargs
    assert kwargs["reason"] == "USAGE_CAP"
    assert kwargs["retry_after"] == 86400.0
    metrics = router._get_metrics("testprov-no-keys", "model-x")
    assert metrics.cooldown_until > time.time() + 80000


def test_redirect_alias_chain_and_loop_safe():
    router = RouterCore()
    router.aliases = {
        "p0-minimax-m3": {"redirect": "coding-free"},
        "alias-b": {"redirect": "coding-free"},
        "alias-a": {"redirect": "alias-b"},
        "loop-a": {"redirect": "loop-b"},
        "loop-b": {"redirect": "loop-a"},
    }
    assert router._resolve_alias_redirect("p0-minimax-m3") == "coding-free"
    assert router._resolve_alias_redirect("alias-a") == "coding-free"
    assert router._resolve_alias_redirect("loop-a") is None
    assert router._resolve_alias_redirect("coding-free") is None
    assert router._resolve_alias("p0-minimax-m3") == []


@pytest.mark.asyncio
async def test_route_redirects_legacy_model_id_to_target_virtual_model():
    router = RouterCore()
    router.aliases = {"p0-minimax-m3": {"redirect": "coding-free"}}
    router.virtual_models = {}
    router._get_candidates = AsyncMock(return_value=[])
    with pytest.raises(HTTPException) as excinfo:
        await router._route_request_inner(
            {"model": "p0-minimax-m3", "messages": [{"role": "user", "content": "hi"}]},
            "req-redirect",
        )
    assert excinfo.value.status_code in (400, 503)
    router._get_candidates.assert_awaited_once()
    assert router._get_candidates.call_args.args[0] == "coding-free"
