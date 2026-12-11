"""Streamed replies sent despite a non-stream request must be collected.

larprouter's qwen3.7/3.8 models answer a non-stream request with an SSE
stream; LiteLLM rejects that with "Empty or invalid response" quoting the
chunks. The adapter retries once with stream=True and assembles the chunks.
An upstream that returns an HTML page gets the same opening words but no
chunks, and must NOT trigger the retry.
"""

import pytest
from fastapi import HTTPException

import proxy_app.provider_adapter as pa


CHUNK_ERROR = (
    'Empty or invalid response received: '
    'data: {"object":"chat.completion.chunk","choices":[{"delta":{"content":"x"}}]}'
)


def _adapter():
    return pa.OpenAICompatibleAdapter(
        "larprouter", "key", "https://example.invalid/v1", ["qwen3.7-max"]
    )


def _request():
    return {
        "model": "larprouter/qwen3.7-max",
        "messages": [{"role": "user", "content": "hi"}],
        # Health probes send stream=False explicitly (see health_checker.py).
        # The collect-retry must override it, not duplicate the kwarg.
        "stream": False,
    }


async def _chunks():
    yield {"id": "chatcmpl-1", "created": 1700000000, "model": "qwen3.7-max",
           "choices": [{"delta": {"content": "Hel"}, "finish_reason": None}]}
    yield {"choices": [{"delta": {"content": "lo"}, "finish_reason": None}]}
    yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}


@pytest.mark.asyncio
async def test_stream_shaped_error_is_collected(monkeypatch):
    calls = []

    async def fake_acompletion(**kwargs):
        calls.append(kwargs)
        if not kwargs.get("stream"):
            raise RuntimeError(CHUNK_ERROR)
        return _chunks()

    monkeypatch.setattr(pa.litellm, "acompletion", fake_acompletion)
    result = await _adapter().chat_completions(_request())

    assert len(calls) == 2
    assert calls[1].get("stream") is True
    assert result["object"] == "chat.completion"
    assert result["model"] == "qwen3.7-max"
    assert result["choices"][0]["message"]["content"] == "Hello"
    assert result["choices"][0]["finish_reason"] == "stop"


@pytest.mark.asyncio
async def test_empty_stream_reraises_converted_original(monkeypatch):
    async def fake_acompletion(**kwargs):
        if not kwargs.get("stream"):
            raise RuntimeError(CHUNK_ERROR)

        async def empty():
            yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}

        return empty()

    monkeypatch.setattr(pa.litellm, "acompletion", fake_acompletion)
    with pytest.raises(HTTPException) as excinfo:
        await _adapter().chat_completions(_request())
    # "invalid" in the original error maps to 400 in _convert_error.
    assert excinfo.value.status_code == 400


@pytest.mark.asyncio
async def test_non_chunk_error_does_not_retry(monkeypatch):
    calls = []

    async def fake_acompletion(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("Empty or invalid response: <html>oops</html>")

    monkeypatch.setattr(pa.litellm, "acompletion", fake_acompletion)
    with pytest.raises(HTTPException):
        await _adapter().chat_completions(_request())
    assert len(calls) == 1
