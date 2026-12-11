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
)


def _dt(seconds: float) -> datetime:
    return datetime.fromtimestamp(seconds)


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


class TestFailureRowWritten(unittest.TestCase):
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
