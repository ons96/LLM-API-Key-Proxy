"""Tests for the ``error`` column of ``llm_events`` - task-board #1493.

Every failed row in production read literally "unknown" because the failure
hook used ``getattr(response_obj, "message", "unknown")`` and LiteLLM's failure
payload never has a top-level ``.message``. These tests pin the extraction rules
and one end-to-end row.

Run: python -m pytest tests/test_telemetry_failure_message.py -v
"""

from __future__ import annotations

import asyncio
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from proxy_app.telemetry.logger import (  # noqa: E402
    _ERROR_MAX_CHARS,
    TelemetryLogger,
    _failure_message,
    _failure_status,
    _failure_text,
)


class _AuthError(RuntimeError):
    """Provider auth error: exception text plus an HTTP status, as LiteLLM sends."""

    status_code = 401


def _dt(seconds: float) -> datetime:
    return datetime.fromtimestamp(seconds)


def _litellm_failure_kwargs(**extra):
    """Shape LiteLLM actually hands the async failure hook.

    See litellm_logging.py ``_failure_handler_helper_fn``: response_obj is None
    and everything useful sits in these kwargs.
    """
    kwargs = {
        "litellm_call_id": "req-1493",
        "model": "groq/llama-3.3-70b",
        "log_event_type": "failed_api_call",
        "litellm_params": {"custom_llm_provider": "groq"},
        "standard_logging_object": {
            "status": "failure",
            "error_information": {
                "error_class": "GroqException",
                "error_message": "429 Too Many Requests",
                "error_code": "429",
            },
        },
    }
    kwargs.update(extra)
    return kwargs


class TestFailureMessageExtraction(unittest.TestCase):
    def test_dict_error_message(self):
        obj = {"error": {"message": "GroqException - rate limit reached",
                         "type": "rate_limit_error"}}
        self.assertEqual(_failure_message(obj), "GroqException - rate limit reached")

    def test_dict_error_without_message_uses_type(self):
        obj = {"error": {"type": "insufficient_quota"}}
        self.assertEqual(_failure_message(obj), "insufficient_quota")

    def test_dict_error_as_plain_string(self):
        self.assertEqual(_failure_message({"error": "boom"}), "boom")

    def test_object_with_message_attribute(self):
        self.assertEqual(_failure_message(SimpleNamespace(message="bad key")), "bad key")

    def test_exception_keeps_class_and_text(self):
        self.assertEqual(_failure_message(RuntimeError("socket closed")),
                         "RuntimeError: socket closed")

    def test_response_with_only_status_code(self):
        self.assertEqual(_failure_message(SimpleNamespace(status_code=503)),
                         "SimpleNamespace status=503")

    def test_never_returns_unknown(self):
        for obj in ({}, SimpleNamespace(), None, 0, [], "x"):
            self.assertNotEqual(_failure_message(obj), "unknown", repr(obj))

    def test_truncates_long_text(self):
        msg = "x" * (_ERROR_MAX_CHARS * 3)
        self.assertEqual(len(_failure_message({"error": {"message": msg}})),
                         _ERROR_MAX_CHARS)

    def test_collapses_newlines_to_one_line(self):
        msg = "line one\r\n  line two\n\nline three"
        self.assertEqual(_failure_message({"error": {"message": msg}}),
                         "line one line two line three")

    def test_does_not_copy_prompt_text_from_dict(self):
        obj = {"messages": [{"role": "user", "content": "my secret diary"}],
               "model": "gpt-6"}
        text = _failure_message(obj)
        self.assertNotIn("secret", text)
        self.assertEqual(text, "dict")


class TestFailureTextFromKwargs(unittest.TestCase):
    """#1493 follow-up: the error lives in kwargs, never in response_obj."""

    def test_standard_logging_object_message_and_class(self):
        self.assertEqual(_failure_text(_litellm_failure_kwargs(), None),
                         "GroqException: 429 Too Many Requests")

    def test_exception_fallback_when_no_standard_object(self):
        kwargs = {"exception": RuntimeError("socket closed")}
        self.assertEqual(_failure_text(kwargs, None), "RuntimeError: socket closed")

    def test_none_response_obj_is_not_a_message(self):
        self.assertEqual(_failure_message(None), "")
        self.assertNotIn("NoneType", _failure_text(_litellm_failure_kwargs(), None))

    def test_redacts_credentials(self):
        kwargs = {"exception": RuntimeError(
            "AuthenticationError: Bearer sk-abc123 not valid")}
        text = _failure_text(kwargs, None)
        self.assertNotIn("sk-abc123", text)
        self.assertIn("[REDACTED]", text)

    def test_status_from_error_code(self):
        self.assertEqual(_failure_status(_litellm_failure_kwargs(), None), 429)

    def test_status_from_exception_when_no_code(self):
        exc = SimpleNamespace(status_code=401)
        self.assertEqual(_failure_status({"exception": exc}, None), 401)

    def test_empty_kwargs_returns_empty_text(self):
        self.assertEqual(_failure_text({}, None), "")


class TestFailureRowWritten(unittest.TestCase):
    def test_litellm_shaped_failure_stores_real_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            logger = TelemetryLogger(db_path=str(Path(tmp) / "telemetry.db"))
            logger._ensure_writer = lambda: None

            asyncio.run(logger.async_log_failure_event(
                _litellm_failure_kwargs(), None, _dt(1_000.0), _dt(1_002.0)))

            ev = logger._queue.get_nowait()
            self.assertEqual(ev.error, "GroqException: 429 Too Many Requests")
            self.assertEqual(ev.status, "error")
            self.assertEqual(ev.provider, "groq")

    def test_health_check_failures_skip_penalty(self):
        import proxy_app.penalty_store as penalty_store

        class _Fake:
            def __init__(self):
                self.calls = []

            async def arecord_failure(self, provider, model, failure_type):
                self.calls.append((provider, model, failure_type))

        fake = _Fake()
        original = penalty_store.PenaltyStore.__dict__["get"]
        penalty_store.PenaltyStore.get = classmethod(lambda cls: fake)
        ev = None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                logger = TelemetryLogger(db_path=str(Path(tmp) / "telemetry.db"))
                logger._ensure_writer = lambda: None
                kwargs = _litellm_failure_kwargs(
                    exception=_AuthError("401 Unauthorized: invalid api key"),
                    litellm_params={
                        "custom_llm_provider": "groq",
                        "metadata": {"caller": "health_check"},
                    },
                )
                kwargs.pop("standard_logging_object")
                asyncio.run(logger.async_log_failure_event(
                    kwargs, None, _dt(1_000.0), _dt(1_002.0)))
                ev = logger._queue.get_nowait()
        finally:
            penalty_store.PenaltyStore.get = original

        # Row still recorded and labelled, but no penalty noise from probes.
        self.assertEqual(fake.calls, [])
        self.assertEqual(ev.caller, "health_check")
        self.assertEqual(ev.status, "error")

    def test_penalty_uses_error_text_from_kwargs(self):
        import proxy_app.penalty_store as penalty_store

        class _Fake:
            def __init__(self):
                self.calls = []

            async def arecord_failure(self, provider, model, failure_type):
                self.calls.append((provider, model, failure_type))

        fake = _Fake()
        original = penalty_store.PenaltyStore.__dict__["get"]
        penalty_store.PenaltyStore.get = classmethod(lambda cls: fake)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                logger = TelemetryLogger(db_path=str(Path(tmp) / "telemetry.db"))
                logger._ensure_writer = lambda: None
                # No standard_logging_object: the exception is the only source,
                # which is the shape that used to be stored as "unknown".
                kwargs = _litellm_failure_kwargs(
                    exception=_AuthError("401 Unauthorized: invalid api key"))
                kwargs.pop("standard_logging_object")
                asyncio.run(logger.async_log_failure_event(
                    kwargs, None, _dt(1_000.0), _dt(1_002.0)))
        finally:
            penalty_store.PenaltyStore.get = original

        self.assertEqual(fake.calls, [("groq", "llama-3.3-70b", "invalid_key")])

    def test_failed_row_stores_real_error_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "telemetry.db"
            logger = TelemetryLogger(db_path=str(db))
            logger._ensure_writer = lambda: None  # no writer loop in tests

            kwargs = {
                "litellm_call_id": "req-1493",
                "model": "groq/llama-3.3-70b",
                "litellm_params": {"custom_llm_provider": "groq"},
            }
            response_obj = {"error": {"message": "429 Too Many Requests"}}

            asyncio.run(logger.async_log_failure_event(
                kwargs, response_obj, _dt(1_000.0), _dt(1_002.0)))

            ev = logger._queue.get_nowait()
            self.assertEqual(ev.error, "429 Too Many Requests")
            logger._sync_bulk_insert([ev])

            conn = sqlite3.connect(str(db))
            try:
                row = conn.execute(
                    "SELECT status, error, provider FROM llm_events"
                ).fetchone()
            finally:
                conn.close()
            self.assertEqual(row[0], "error")
            self.assertEqual(row[1], "429 Too Many Requests")
            self.assertEqual(row[2], "groq")


if __name__ == "__main__":
    unittest.main()
