"""Acceptance tests for #374: reserve each physical upstream retry.

- 503 then success with one retry: two reservations.
- A denied retry skips without dispatch.
- Adapter-factory ``ValueError`` happens before the network, so the LiteLLM
  fallback in that attempt reuses the single reservation.
"""

import pytest
import yaml

import src.proxy_app.router_core as router_core
from src.proxy_app.router_core import (
    ErrorCategory,
    ProviderCandidate,
    ReservationDenied,
    RouterCore,
)


def _router(tmp_path):
    config = {
        "free_only_mode": True,
        "routing": {
            "default_cooldown_seconds": 1,
            "rate_limit_cooldown_seconds": 1,
        },
        "providers": {
            "provider_a": {
                "enabled": True,
                "free_tier": True,
                "free_tier_models": ["model-a"],
                "rate_limits": {"rpm": 10},
            }
        },
    }
    path = tmp_path / "router_config.yaml"
    path.write_text(yaml.dump(config))
    return RouterCore(str(path))


def _candidate():
    return ProviderCandidate(provider="provider_a", model="model-a")


async def _noop_metrics(*args, **kwargs):
    return None


def _setup(monkeypatch):
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    async def transient(_exc):
        return (ErrorCategory.TRANSIENT, None)

    monkeypatch.setattr(router_core.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(RouterCore, "max_retries_for", lambda self, *a, **k: 1)
    monkeypatch.setattr(RouterCore, "_classify_error", staticmethod(transient))
    monkeypatch.setattr(RouterCore, "_update_metrics", _noop_metrics)
    return sleeps


class _Adapter:
    def __init__(self, number):
        self.number = number

    async def chat_completions(self, payload, stream=False):
        if self.number == 1:
            raise RuntimeError("upstream 503")
        return {"choices": [{"message": {"content": "ok"}}]}


class _FlakyFactory:
    @staticmethod
    def create_adapter(*args, **kwargs):
        calls.append(1)
        return _Adapter(len(calls))


calls = []


async def test_503_then_success_reserves_twice(tmp_path, monkeypatch):
    router = _router(tmp_path)
    _setup(monkeypatch)
    calls.clear()
    reservations = []

    async def fake_reserve(candidate, provider_cfg, request_id, attempt):
        reservations.append(attempt)
        return "key-1"

    monkeypatch.setattr(router, "_reserve_for_attempt", fake_reserve)
    monkeypatch.setattr(router_core, "ProviderAdapterFactory", _FlakyFactory)

    result = await router._execute_single_candidate(
        _candidate(), {"model": "x"}, "req-374-a"
    )

    assert reservations == [0, 1]
    assert len(calls) == 2
    assert result["choices"][0]["message"]["content"] == "ok"


async def test_denied_retry_skips_without_dispatch(tmp_path, monkeypatch):
    router = _router(tmp_path)
    _setup(monkeypatch)
    calls.clear()
    reservations = []

    async def fake_reserve(candidate, provider_cfg, request_id, attempt):
        reservations.append(attempt)
        if not reservations or len(reservations) == 1:
            return "key-1"
        raise ReservationDenied(status_code=429, detail="rpm limit")

    monkeypatch.setattr(router, "_reserve_for_attempt", fake_reserve)
    monkeypatch.setattr(router_core, "ProviderAdapterFactory", _FlakyFactory)

    with pytest.raises(ReservationDenied):
        await router._execute_single_candidate(
            _candidate(), {"model": "x"}, "req-374-b"
        )

    assert reservations == [0, 1]
    assert len(calls) == 1  # the denied retry never reached the adapter


async def test_adapter_factory_value_error_reuses_one_reservation(
    tmp_path, monkeypatch
):
    router = _router(tmp_path)
    _setup(monkeypatch)
    reservations = []
    litellm_calls = []

    async def fake_reserve(candidate, provider_cfg, request_id, attempt):
        reservations.append(attempt)
        return "key-1"

    class _NoAdapterFactory:
        @staticmethod
        def create_adapter(*args, **kwargs):
            raise ValueError("no adapter registered")

    async def fake_acompletion(**kwargs):
        litellm_calls.append(kwargs)
        return {"choices": [{"message": {"content": "from litellm"}}]}

    monkeypatch.setattr(router, "_reserve_for_attempt", fake_reserve)
    monkeypatch.setattr(router_core, "ProviderAdapterFactory", _NoAdapterFactory)
    monkeypatch.setattr(router_core.litellm, "acompletion", fake_acompletion)

    result = await router._execute_single_candidate(
        _candidate(), {"model": "x"}, "req-374-c"
    )

    assert reservations == [0]
    assert len(litellm_calls) == 1
    assert result["choices"][0]["message"]["content"] == "from litellm"
