"""#384: publish the cooldown before the router waits, and own the retries.

Acceptance from the issue:

- a 30 s Retry-After hint followed by a success leaves the provider blocked
  *during* the wait, so a concurrent request is rejected immediately;
- the exact upstream acquisition count is asserted.
"""

import pytest
import yaml

from src.proxy_app.litellm_fallback import build_litellm_fallback_kwargs
import src.proxy_app.router_core as router_core
from src.proxy_app.router_core import ProviderCandidate, RouterCore


def _router(tmp_path, **extra):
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
            }
        },
    }
    config.update(extra)
    path = tmp_path / "router_config.yaml"
    path.write_text(yaml.dump(config))
    return RouterCore(str(path))


def _candidate(provider="provider_a", model="model-a"):
    return ProviderCandidate(provider=provider, model=model)


class _RateLimited(Exception):
    status_code = 429
    headers = {"Retry-After": "30"}


class _BadRequest(Exception):
    status_code = 400


class _Success(dict):
    pass


class _FakeFactory:
    """Stands in for ProviderAdapterFactory; the adapter fails then succeeds."""

    def __init__(self, adapter):
        self._adapter = adapter

    def create_adapter(self, *args, **kwargs):
        return self._adapter


def _install(monkeypatch, router, tmp_path):
    """Two acquisitions: the first 429s with a 30 s hint, the second succeeds."""
    monkeypatch.setenv("TELEMETRY_DB_PATH", str(tmp_path / "telemetry.db"))
    calls = {"acquire": 0, "cooldown_during_wait": []}

    class Adapter:
        async def chat_completions(self, payload):
            calls["acquire"] += 1
            if calls["acquire"] == 1:
                raise _RateLimited("429 from upstream")
            return _Success(choices=[{"message": {"content": "ok"}}])

    monkeypatch.setattr(router_core, "ProviderAdapterFactory", _FakeFactory(Adapter()))

    async def fake_reserve(*a, **k):
        return True, "key", ""

    monkeypatch.setattr(router, "_reserve_api_key", fake_reserve)

    async def fake_update_metrics(*a, **k):
        return None

    monkeypatch.setattr(router, "_update_metrics", fake_update_metrics)

    async def fake_sleep(seconds):
        # Look at the shared state from *inside* the wait: this is the moment a
        # concurrent request would ask "is this provider available?".
        metrics = router._get_metrics("provider_a", "model-a")
        calls["cooldown_during_wait"].append(
            (seconds, metrics.cooldown_until - __import__("time").time())
        )

    monkeypatch.setattr(router_core.asyncio, "sleep", fake_sleep)
    return calls


class TestCooldownPublishedBeforeWait:
    @pytest.mark.asyncio
    async def test_retry_hint_blocks_during_the_wait(self, tmp_path, monkeypatch):
        router = _router(tmp_path)
        calls = _install(monkeypatch, router, tmp_path)

        result = await router._execute_single_candidate(
            _candidate(),
            {"model": "provider_a/model-a", "messages": [{"role": "user", "content": "hi"}]},
            "req",
        )

        assert result["choices"][0]["message"]["content"] == "ok"
        # Exact acquisition count: one failed attempt plus one success.
        assert calls["acquire"] == 2
        assert len(calls["cooldown_during_wait"]) == 1
        slept_for, remaining = calls["cooldown_during_wait"][0]
        assert slept_for == 30.0
        # Cooldown is already published while the router waits, with the hint.
        assert remaining > 25
        assert router._get_metrics("provider_a", "model-a").is_healthy() is False

    @pytest.mark.asyncio
    async def test_no_retry_when_not_retryable(self, tmp_path, monkeypatch):
        """A non-retryable error must not publish a cooldown or sleep."""
        router = _router(tmp_path)
        monkeypatch.setenv("TELEMETRY_DB_PATH", str(tmp_path / "telemetry.db"))
        calls = {"acquire": 0}

        class Adapter:
            async def chat_completions(self, payload):
                calls["acquire"] += 1
                raise _BadRequest("bad request shape")

        monkeypatch.setattr(
            router_core, "ProviderAdapterFactory", _FakeFactory(Adapter())
        )

        async def fake_reserve(*a, **k):
            return True, "key", ""

        async def fake_update_metrics(*a, **k):
            return None

        monkeypatch.setattr(router, "_reserve_api_key", fake_reserve)
        monkeypatch.setattr(router, "_update_metrics", fake_update_metrics)

        async def fail_sleep(seconds):
            raise AssertionError(f"must not sleep on a non-retryable error: {seconds}")

        monkeypatch.setattr(router_core.asyncio, "sleep", fail_sleep)

        with pytest.raises(_BadRequest):
            await router._execute_single_candidate(
                _candidate(),
                {
                    "model": "provider_a/model-a",
                    "messages": [{"role": "user", "content": "hi"}],
                },
                "req",
            )
        assert calls["acquire"] == 1


class TestOneRetryOwner:
    def test_litellm_fallback_disables_inner_retries(self):
        kwargs = build_litellm_fallback_kwargs(
            {"messages": [{"role": "user", "content": "hi"}]},
            "kilo",
            "some-model",
            "key",
            "https://example.invalid/v1",
            None,
        )
        assert kwargs["num_retries"] == 0


class TestDeadlineAndRetryConfig:
    def test_routing_config_is_consumed(self, tmp_path):
        router = _router(
            tmp_path,
            routing={
                "default_cooldown_seconds": 1,
                "rate_limit_cooldown_seconds": 1,
                "default_timeout_seconds": 2,
                "max_timeout_seconds": 5,
                "max_retries_per_candidate": 1,
            },
        )
        assert router.default_timeout_seconds == 2
        assert router.max_timeout_seconds == 5
        assert router.max_retries_per_candidate == 1
        budget = router.max_retries_for(
            "provider_a",
            "model-a",
            {"model": "provider_a/model-a", "messages": []},
            "req-config",
        )
        assert budget <= 1

    @pytest.mark.asyncio
    async def test_retry_sleep_is_capped_by_absolute_deadline(
        self, tmp_path, monkeypatch
    ):
        router = _router(
            tmp_path,
            routing={
                "default_cooldown_seconds": 1,
                "rate_limit_cooldown_seconds": 1,
                "default_timeout_seconds": 0.5,
                "max_timeout_seconds": 1,
                "max_retries_per_candidate": 2,
            },
        )
        clock = {"now": 1000.0}
        monkeypatch.setattr(router_core.time, "monotonic", lambda: clock["now"])
        monkeypatch.setenv("TELEMETRY_DB_PATH", str(tmp_path / "telemetry.db"))
        calls = {"acquire": 0}
        sleeps = []

        class Adapter:
            async def chat_completions(self, payload):
                calls["acquire"] += 1
                raise _RateLimited("429 from upstream")

        monkeypatch.setattr(
            router_core, "ProviderAdapterFactory", _FakeFactory(Adapter())
        )

        async def fake_reserve(*a, **k):
            return True, "key", ""

        async def fake_update_metrics(*a, **k):
            return None

        async def fake_sleep(seconds):
            sleeps.append(seconds)
            clock["now"] += seconds

        monkeypatch.setattr(router, "_reserve_api_key", fake_reserve)
        monkeypatch.setattr(router, "_update_metrics", fake_update_metrics)
        monkeypatch.setattr(router_core.asyncio, "sleep", fake_sleep)

        with pytest.raises(router_core.RequestDeadlineExceeded) as raised:
            await router._execute_single_candidate(
                _candidate(),
                {
                    "model": "provider_a/model-a",
                    "messages": [{"role": "user", "content": "hi"}],
                },
                "req-deadline",
            )
        assert raised.value.status_code == 504
        assert calls["acquire"] == 1
        assert sleeps == [0.5]

    @pytest.mark.asyncio
    async def test_alias_recursion_preserves_one_deadline(self, tmp_path):
        router = _router(
            tmp_path,
            routing={
                "default_cooldown_seconds": 1,
                "rate_limit_cooldown_seconds": 1,
                "default_timeout_seconds": 5,
                "max_timeout_seconds": 10,
                "max_retries_per_candidate": 1,
            },
            providers={
                "provider_a": {
                    "enabled": True,
                    "free_tier": True,
                    "free_tier_models": ["model-a", "model-b"],
                }
            },
        )
        router.aliases = {
            "myalias": {
                "candidates": [
                    {"provider": "provider_a", "model": "model-a"},
                    {"provider": "provider_a", "model": "model-b"},
                ]
            }
        }
        seen_deadlines = []

        async def fake_get_candidates(model_id, requirements):
            provider, model = model_id.split("/", 1)
            return [ProviderCandidate(provider, model)]

        async def fake_execute(candidate, request, request_id):
            seen_deadlines.append(router._request_deadlines.get("req-alias-deadline"))
            if candidate.model == "model-a":
                raise RuntimeError("first candidate failed")
            return {"choices": [{"message": {"content": "ok"}}]}

        router._get_candidates = fake_get_candidates
        router._execute_single_candidate = fake_execute

        result = await router.route_request(
            {"model": "myalias", "messages": [{"role": "user", "content": "hi"}]},
            "req-alias-deadline",
        )
        assert result["choices"][0]["message"]["content"] == "ok"
        assert len(seen_deadlines) == 2
        assert seen_deadlines[0] == seen_deadlines[1]
