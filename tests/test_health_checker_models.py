"""#1449: provider health must be judged on model results, not reachability.

Before this, HealthChecker pinged `models[0]` only and reported the provider
"healthy" when that one model answered, so a provider whose entire catalog
404'd still produced a green health report.
"""

import pytest

from src.proxy_app.health_checker import MAX_PROBE_MODELS, HealthChecker


class HttpError(Exception):
    def __init__(self, status):
        self.status_code = status
        super().__init__(f"upstream returned {status}")


class FakeAdapter:
    def __init__(self, models, outcomes=None, list_error=None):
        self._models = models
        self._outcomes = outcomes or {}
        self._list_error = list_error
        self.calls = []
        self.requests = []

    async def list_models(self):
        if self._list_error is not None:
            raise self._list_error
        return list(self._models)

    async def chat_completions(self, request):
        model = request["model"].split("/", 1)[1]
        self.calls.append(model)
        self.requests.append(dict(request))
        outcome = self._outcomes.get(model)
        if outcome is not None:
            raise outcome
        return {"id": "ok"}


class FakeIntegration:
    def __init__(self, adapters):
        self.adapters = adapters


async def run_check(adapter):
    checker = HealthChecker(FakeIntegration({"p": adapter}), interval_seconds=60)
    await checker._check_all_providers()
    return checker.get_stats()["p"]


@pytest.fixture(autouse=True)
def _default_probe_limit(monkeypatch):
    monkeypatch.delenv("HEALTH_PROBE_MODELS", raising=False)


@pytest.mark.asyncio
async def test_provider_whose_models_all_404_is_not_healthy():
    adapter = FakeAdapter(
        ["a", "b", "c"], {m: HttpError(404) for m in ("a", "b", "c")}
    )
    status = await run_check(adapter)

    assert status["status"] != "healthy"
    assert status["state"] == "all_models_failing"
    assert status["models_probed"] == 3
    assert status["models_ok"] == 0
    assert {p["http_status"] for p in status["probes"]} == {404}


@pytest.mark.asyncio
async def test_one_serving_model_keeps_the_provider_healthy():
    adapter = FakeAdapter(
        ["a", "b", "c"], {"a": HttpError(404), "b": HttpError(500)}
    )
    status = await run_check(adapter)

    assert status["status"] == "healthy"
    assert status["state"] == "healthy"
    assert status["models_ok"] == 1
    assert status["avg_latency_ms"] is not None


@pytest.mark.asyncio
async def test_all_auth_failures_are_named_auth_failing():
    adapter = FakeAdapter(["a", "b"], {m: HttpError(401) for m in ("a", "b")})
    status = await run_check(adapter)

    assert status["state"] == "auth_failing"


@pytest.mark.asyncio
async def test_all_429s_are_named_rate_limited():
    adapter = FakeAdapter(["a", "b"], {m: HttpError(429) for m in ("a", "b")})
    status = await run_check(adapter)

    assert status["state"] == "rate_limited"


@pytest.mark.asyncio
async def test_probing_is_bounded_regardless_of_catalog_size():
    models = [f"m{i}" for i in range(50)]
    adapter = FakeAdapter(models, {m: HttpError(404) for m in models})
    status = await run_check(adapter)

    assert len(adapter.calls) == 3
    assert status["models_probed"] == 3


@pytest.mark.asyncio
async def test_probe_limit_is_env_overridable_and_capped(monkeypatch):
    models = [f"m{i}" for i in range(50)]
    adapter = FakeAdapter(models, {m: HttpError(404) for m in models})

    monkeypatch.setenv("HEALTH_PROBE_MODELS", "2")
    await run_check(adapter)
    assert len(adapter.calls) == 2

    adapter.calls.clear()
    monkeypatch.setenv("HEALTH_PROBE_MODELS", "99")
    await run_check(adapter)
    assert len(adapter.calls) == MAX_PROBE_MODELS


@pytest.mark.asyncio
async def test_unreachable_provider_is_distinguished_from_dead_models():
    adapter = FakeAdapter(["a"], list_error=ConnectionError("connect failed"))
    status = await run_check(adapter)

    assert status["status"] == "error"
    assert status["state"] == "unreachable"


@pytest.mark.asyncio
async def test_no_models_is_still_skipped():
    status = await run_check(FakeAdapter([]))

    assert status["status"] == "skipped"
    assert status["state"] == "skipped"


@pytest.mark.asyncio
async def test_probes_are_labelled_non_streaming_health_checks():
    """Probe requests must carry stream=False + caller=health_check so
    telemetry can separate probe noise from real traffic."""
    adapter = FakeAdapter(["a"])
    await run_check(adapter)

    assert len(adapter.requests) == 1
    assert adapter.requests[0]["stream"] is False
    assert adapter.requests[0]["metadata"] == {"caller": "health_check"}


@pytest.mark.asyncio
async def test_dead_models_are_not_probed(monkeypatch):
    """Models on the dead list must be skipped, others still probed."""
    monkeypatch.setattr(
        "src.proxy_app.health_checker._dead_candidate",
        lambda provider, model: model == "a",
    )
    adapter = FakeAdapter(
        ["a", "b", "c"], {m: HttpError(404) for m in ("a", "b", "c")}
    )
    status = await run_check(adapter)

    assert "a" not in adapter.calls
    assert status["models_probed"] == 2


@pytest.mark.asyncio
async def test_all_dead_models_skips_provider(monkeypatch):
    monkeypatch.setattr(
        "src.proxy_app.health_checker._dead_candidate",
        lambda provider, model: True,
    )
    adapter = FakeAdapter(["a", "b"])
    status = await run_check(adapter)

    assert adapter.calls == []
    assert status["status"] == "skipped"
    assert status["reason"] == "all_models_dead"
