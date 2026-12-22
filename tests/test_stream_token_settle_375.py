"""Acceptance tests for #375: reserve and settle streamed token usage.

- A stream that reports usage 10 in / 20 out updates the token counters.
- A request the remaining daily token budget cannot hold is rejected before
  dispatch.
- Settlement happens once, so a fallback cannot double-count.
"""

import pytest
import yaml

import src.proxy_app.router_core as router_core
from src.proxy_app.router_core import ProviderCandidate, RouterCore


class _ChunkedAdapter:
    def __init__(self, chunks):
        self.chunks = chunks

    async def chat_completions(self, payload, stream=False):
        async def generate():
            for chunk in self.chunks:
                yield chunk

        return generate()


def _router(tmp_path, **rate_limits):
    provider = {
        "enabled": True,
        "free_tier": True,
        "free_tier_models": ["model-a"],
    }
    if rate_limits:
        provider["rate_limits"] = rate_limits
    config = {
        "free_only_mode": True,
        "routing": {
            "default_cooldown_seconds": 1,
            "rate_limit_cooldown_seconds": 1,
        },
        "providers": {"provider_a": provider},
    }
    path = tmp_path / "router_config.yaml"
    path.write_text(yaml.dump(config))
    router = RouterCore(str(path))
    # Counters persist to disk by default; keep each test on its own state.
    router.rate_limiter._usage.clear()
    router.rate_limiter._key_usage.clear()
    router.rate_limiter._counters_path = None
    return router


def _candidate():
    return ProviderCandidate(provider="provider_a", model="model-a")


def _patch_silent_telemetry(monkeypatch):
    class _Silent:
        def record_call(self, **kwargs):
            pass

        def record_tps(self, *args, **kwargs):
            pass

        def record_llm_call_outcome(self, **kwargs):
            pass

    monkeypatch.setattr(router_core, "get_telemetry_manager", lambda: _Silent())


def _tokens_today(router, provider="provider_a", model="model-a"):
    status = router.rate_limiter._usage.get(f"{provider}/{model}")
    return status.tokens_today if status else 0


async def test_stream_usage_updates_token_counters(tmp_path, monkeypatch):
    router = _router(tmp_path)
    _patch_silent_telemetry(monkeypatch)
    chunks = [
        {"choices": [{"delta": {"content": "hello "}}]},
        {
            "choices": [{"delta": {"content": "world"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
        },
    ]

    class _Factory:
        @staticmethod
        def create_adapter(*args, **kwargs):
            return _ChunkedAdapter(chunks)

    monkeypatch.setattr(router_core, "ProviderAdapterFactory", _Factory)

    seen = [
        chunk
        async for chunk in router._execute_single_candidate_stream(
            _candidate(), {"model": "x", "messages": []}, "req-375-a"
        )
    ]

    assert len(seen) == 2
    assert _tokens_today(router) == 30  # settled once, not 60


async def test_stream_without_usage_falls_back_to_estimate(tmp_path, monkeypatch):
    router = _router(tmp_path)
    _patch_silent_telemetry(monkeypatch)
    chunks = [{"choices": [{"delta": {"content": "x" * 400}}]}]

    class _Factory:
        @staticmethod
        def create_adapter(*args, **kwargs):
            return _ChunkedAdapter(chunks)

    monkeypatch.setattr(router_core, "ProviderAdapterFactory", _Factory)

    async for _ in router._execute_single_candidate_stream(
        _candidate(),
        {"model": "x", "messages": [{"role": "user", "content": "hi"}]},
        "req-375-b",
    ):
        pass

    # 400 chars / 4 = 100 output tokens, plus a non-zero input estimate.
    assert _tokens_today(router) >= 100


async def test_request_over_daily_token_budget_is_rejected(tmp_path, monkeypatch):
    router = _router(tmp_path, daily_tokens=100)
    _patch_silent_telemetry(monkeypatch)
    await router.rate_limiter.record_tokens("provider_a", "model-a", 95)

    dispatched = []

    class _Factory:
        @staticmethod
        def create_adapter(*args, **kwargs):
            dispatched.append(1)
            return _ChunkedAdapter([])

    monkeypatch.setattr(router_core, "ProviderAdapterFactory", _Factory)

    request = {
        "model": "x",
        "max_tokens": 50,
        "messages": [{"role": "user", "content": "a longer prompt " * 20}],
    }

    with pytest.raises(router_core.HTTPException) as exc_info:
        await router._execute_single_candidate(_candidate(), request, "req-375-c")

    assert exc_info.value.status_code == 429
    assert dispatched == []  # rejected before any upstream call
