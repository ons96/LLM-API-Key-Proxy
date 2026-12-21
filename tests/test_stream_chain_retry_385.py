"""Regression tests for whole-chain retry semantics (#385).

Acceptance from the issue:
- three mocked failures: sleeps [2, 4];
- a stream that fails on the first ``__anext__`` before output is retried;
- no replay after client-visible output.
"""

import pytest
import yaml

import src.proxy_app.router_core as router_core
from src.proxy_app.router_core import RouterCore


def _router(tmp_path, monkeypatch, retry_until_done=True):
    monkeypatch.setenv(
        "GATEWAY_RETRY_UNTIL_DONE", "true" if retry_until_done else "false"
    )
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
    path = tmp_path / "router_config.yaml"
    path.write_text(yaml.dump(config))
    return RouterCore(str(path))


@pytest.fixture
def sleeps(monkeypatch):
    recorded = []

    async def fake_sleep(seconds):
        recorded.append(seconds)

    monkeypatch.setattr(router_core.asyncio, "sleep", fake_sleep)
    return recorded


async def test_three_non_stream_failures_sleep_twice(tmp_path, monkeypatch, sleeps):
    router = _router(tmp_path, monkeypatch)
    attempts = []

    async def failing_inner(request, request_id):
        attempts.append(1)
        raise RuntimeError("all candidates failed")

    monkeypatch.setattr(router, "_route_request_inner", failing_inner)

    with pytest.raises(RuntimeError):
        await router.route_request({"model": "x"}, "req-385-a")

    assert len(attempts) == 3
    assert sleeps == [2.0, 4.0]


async def test_stream_retried_before_first_chunk(tmp_path, monkeypatch, sleeps):
    router = _router(tmp_path, monkeypatch)
    attempts = []

    async def inner(request, request_id):
        attempts.append(len(attempts) + 1)
        number = attempts[-1]

        async def stream():
            if number == 1:
                raise RuntimeError("upstream died before the first chunk")
            yield {"delta": "hello"}

        return stream()

    monkeypatch.setattr(router, "_route_request_inner", inner)

    result = await router.route_request({"model": "x", "stream": True}, "req-385-b")
    chunks = [chunk async for chunk in result]

    assert chunks == [{"delta": "hello"}]
    assert len(attempts) == 2
    assert sleeps == [2.0]


async def test_no_replay_after_output(tmp_path, monkeypatch, sleeps):
    router = _router(tmp_path, monkeypatch)
    attempts = []

    async def inner(request, request_id):
        attempts.append(1)

        async def stream():
            yield {"delta": "partial"}
            raise RuntimeError("upstream died mid-stream")

        return stream()

    monkeypatch.setattr(router, "_route_request_inner", inner)

    result = await router.route_request({"model": "x", "stream": True}, "req-385-c")
    seen = []
    with pytest.raises(RuntimeError):
        async for chunk in result:
            seen.append(chunk)

    assert seen == [{"delta": "partial"}]
    assert len(attempts) == 1
    assert sleeps == []


async def test_flag_off_does_not_retry(tmp_path, monkeypatch, sleeps):
    router = _router(tmp_path, monkeypatch, retry_until_done=False)
    attempts = []

    async def failing_inner(request, request_id):
        attempts.append(1)
        raise RuntimeError("all candidates failed")

    monkeypatch.setattr(router, "_route_request_inner", failing_inner)

    with pytest.raises(RuntimeError):
        await router.route_request({"model": "x"}, "req-385-d")

    assert len(attempts) == 1
    assert sleeps == []
