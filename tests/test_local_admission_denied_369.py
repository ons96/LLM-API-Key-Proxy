"""Local admission denials are not provider failures (#374, #375).

Written from the acceptance criteria and the fix's stated contract: a local
denial dispatches nothing, so the provider must not receive a cooldown, a
rate-limit hit, an error record, or a spent RPM slot. These probe the full
route_request layer, not only _execute_single_candidate/_stream directly.
"""

import time

import pytest
import yaml
from fastapi import HTTPException

import src.proxy_app.router_core as router_core
from src.proxy_app.router_core import ReservationDenied, RouterCore


def _router(tmp_path, providers=None):
    if providers is None:
        providers = {"provider_a": {"free_tier_models": ["model-a"]}}
    providers_cfg = {}
    for name, extra in providers.items():
        cfg = {
            "enabled": True,
            "free_tier": True,
            "no_api_key_required": True,
        }
        cfg.update(extra)
        providers_cfg[name] = cfg
    config = {
        "free_only_mode": True,
        "routing": {
            "default_cooldown_seconds": 1,
            "rate_limit_cooldown_seconds": 1,
        },
        "providers": providers_cfg,
    }
    path = tmp_path / "router_config.yaml"
    path.write_text(yaml.dump(config))
    router = RouterCore(str(path))
    router.rate_limiter._usage.clear()
    router.rate_limiter._key_usage.clear()
    router.rate_limiter._counters_path = None
    return router


def _patch_telemetry(monkeypatch):
    class _Silent:
        def record_call(self, **kwargs):
            pass

        def record_tps(self, *args, **kwargs):
            pass

        def record_llm_call_outcome(self, **kwargs):
            pass

    monkeypatch.setattr(router_core, "get_telemetry_manager", lambda: _Silent())


def _request(stream=False, model="provider_a/model-a", **extra):
    req = {
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        "stream": stream,
    }
    req.update(extra)
    return req


def _assert_provider_not_charged(router, provider="provider_a", model="model-a"):
    metrics = router._get_metrics(provider, model)
    assert metrics.cooldown_until <= time.time(), (
        f"cooldown set on local denial: +{metrics.cooldown_until - time.time():.1f}s"
    )
    assert metrics.total_errors == 0
    status = router.rate_limiter._usage.get(f"{provider}/{model}")
    assert status is None or status.rate_limited_until <= time.time(), (
        f"rate-limit hit recorded for a request that was never dispatched: {status}"
    )


async def test_non_stream_denied_admission_does_not_charge_provider(
    tmp_path, monkeypatch
):
    router = _router(
        tmp_path, {"provider_a": {"free_tier_models": ["model-a"], "rate_limits": {"rpm": 10}}}
    )
    _patch_telemetry(monkeypatch)
    dispatched = []

    class _Factory:
        @staticmethod
        def create_adapter(*args, **kwargs):
            dispatched.append(1)
            raise AssertionError("must not dispatch when admission is denied")

    monkeypatch.setattr(router_core, "ProviderAdapterFactory", _Factory)

    async def denied(*args, **kwargs):
        raise ReservationDenied(status_code=429, detail="rpm limit")

    monkeypatch.setattr(router, "_reserve_for_attempt", denied)

    with pytest.raises(HTTPException) as exc_info:
        await router.route_request(_request(), "ind-374-nonstream")

    assert exc_info.value.status_code == 429
    assert dispatched == []
    _assert_provider_not_charged(router)


async def test_stream_denied_admission_does_not_charge_provider(
    tmp_path, monkeypatch
):
    router = _router(
        tmp_path, {"provider_a": {"free_tier_models": ["model-a"], "rate_limits": {"rpm": 10}}}
    )
    _patch_telemetry(monkeypatch)
    dispatched = []

    class _Factory:
        @staticmethod
        def create_adapter(*args, **kwargs):
            dispatched.append(1)
            raise AssertionError("must not dispatch when admission is denied")

    monkeypatch.setattr(router_core, "ProviderAdapterFactory", _Factory)

    async def denied(*args, **kwargs):
        raise ReservationDenied(status_code=429, detail="rpm limit")

    monkeypatch.setattr(router, "_reserve_for_attempt", denied)

    with pytest.raises(HTTPException) as exc_info:
        stream = await router.route_request(_request(stream=True), "ind-374-stream")
        async for _ in stream:
            pass

    assert exc_info.value.status_code == 429
    assert dispatched == []
    _assert_provider_not_charged(router)


async def test_token_budget_rejection_is_local_and_burns_no_rpm_slot(
    tmp_path, monkeypatch
):
    router = _router(
        tmp_path,
        {
            "provider_a": {
                "free_tier_models": ["model-a"],
                "rate_limits": {"rpm": 10, "daily_tokens": 100},
            }
        },
    )
    _patch_telemetry(monkeypatch)
    await router.rate_limiter.record_tokens("provider_a", "model-a", 95)
    dispatched = []

    class _Factory:
        @staticmethod
        def create_adapter(*args, **kwargs):
            dispatched.append(1)
            raise AssertionError("must not dispatch over budget")

    monkeypatch.setattr(router_core, "ProviderAdapterFactory", _Factory)

    request = _request(max_tokens=50, messages=[{"role": "user", "content": "a longer prompt " * 20}])
    with pytest.raises(HTTPException) as exc_info:
        await router.route_request(request, "ind-375-rpm")

    assert exc_info.value.status_code == 429
    assert dispatched == []
    status = router.rate_limiter._usage.get("provider_a/model-a")
    assert status is not None
    assert status.requests_this_minute == 0, (
        "rejected request burned an RPM slot"
    )
    assert status.requests_today == 0
    metrics = router._get_metrics("provider_a", "model-a")
    assert metrics.cooldown_until <= time.time()
    assert metrics.total_errors == 0
    assert status.rate_limited_until <= time.time(), (
        f"blocked as {status.block_reason}"
    )


async def test_denied_candidate_still_falls_back_to_next_candidate(
    tmp_path, monkeypatch
):
    router = _router(
        tmp_path,
        {
            "provider_a": {"free_tier_models": ["model-a"], "rate_limits": {"rpm": 1}},
            "provider_b": {"free_tier_models": ["model-b"]},
        },
    )
    router.virtual_models = {
        "router/pair": {
            "candidates": [
                {"provider": "provider_a", "model": "model-a", "priority": 1},
                {"provider": "provider_b", "model": "model-b", "priority": 2},
            ]
        }
    }
    _patch_telemetry(monkeypatch)

    class _Adapter:
        async def chat_completions(self, payload, stream=False):
            return {"choices": [{"message": {"content": "from b"}}]}

    class _Factory:
        @staticmethod
        def create_adapter(provider, *args, **kwargs):
            assert provider == "provider_b", "denied provider_a must not dispatch"
            return _Adapter()

    monkeypatch.setattr(router_core, "ProviderAdapterFactory", _Factory)

    async def reserve(candidate, provider_cfg, request_id, attempt):
        if candidate.provider == "provider_a":
            raise ReservationDenied(status_code=429, detail="rpm limit")
        return None

    monkeypatch.setattr(router, "_reserve_for_attempt", reserve)

    result = await router.route_request(_request(model="router/pair"), "ind-374-fallback")
    assert result["choices"][0]["message"]["content"] == "from b"
    _assert_provider_not_charged(router, "provider_a", "model-a")
