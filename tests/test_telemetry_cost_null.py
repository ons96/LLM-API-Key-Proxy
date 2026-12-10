"""Tests for ``cost_usd`` nullability on llm_events - task-board #1415.

#1415's acceptance says cost_usd is non-null for priced models and null (not 0)
when unpriced. The writer used to coerce a missing cost to 0.0, which made an
unpriced call indistinguishable from a genuinely free one in any query -- the
same silent-zero that ``config/model_prices.yaml`` exists to avoid on the
scorecard side.

These tests drive the real enqueue -> writer path rather than the extractor, so
they also pin the column stays nullable end to end.
"""

import asyncio
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from proxy_app.telemetry import logger as tl  # noqa: E402

_UNSET = object()


class _Resp:
    """Minimal stand-in for a LiteLLM ModelResponse."""

    model = "llama-3.3-70b"
    usage = {"prompt_tokens": 12, "completion_tokens": 40}

    def __init__(self, cost=_UNSET):
        if cost is _UNSET:
            return
        self._hidden_params = {} if cost is None else {"response_cost": cost}


def _kwargs():
    return {
        "litellm_call_id": "req-cost",
        "model": "groq/llama-3.3-70b",
        "stream": False,
        "messages": [{"role": "user", "content": "hi"}],
        "litellm_params": {"custom_llm_provider": "groq", "metadata": {}},
    }


def _record(db_path, resp):
    telemetry = tl.TelemetryLogger(db_path=db_path)
    telemetry._start_times["req-cost"] = tl._now_ms() - 50
    asyncio.run(telemetry._enqueue(_kwargs(), resp, None, None, "ok", None))
    telemetry._sync_bulk_insert([telemetry._queue.get_nowait()])


def _latest_cost(db_path):
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT cost_usd FROM llm_events ORDER BY id DESC LIMIT 1"
        ).fetchone()
    return row[0]


def test_missing_hidden_params_stores_null(tmp_path):
    db = tmp_path / "no-hidden.db"
    tl.init_db(str(db))

    _record(db, _Resp())

    assert _latest_cost(db) is None


def test_hidden_params_without_response_cost_stores_null(tmp_path):
    db = tmp_path / "no-cost-key.db"
    tl.init_db(str(db))

    _record(db, _Resp(None))

    assert _latest_cost(db) is None


def test_reported_free_cost_stays_zero(tmp_path):
    db = tmp_path / "free.db"
    tl.init_db(str(db))

    _record(db, _Resp(0.0))

    assert _latest_cost(db) == 0.0


def test_reported_cost_is_stored(tmp_path):
    db = tmp_path / "priced.db"
    tl.init_db(str(db))

    _record(db, _Resp(0.000123))

    assert _latest_cost(db) == 0.000123


def test_failures_are_distinguishable_from_successes(tmp_path):
    db = tmp_path / "mixed.db"
    tl.init_db(str(db))
    telemetry = tl.TelemetryLogger(db_path=db)
    telemetry._start_times["req-cost"] = tl._now_ms() - 50
    asyncio.run(telemetry._enqueue(_kwargs(), _Resp(0.0), None, None, "ok", None))
    asyncio.run(
        telemetry._enqueue(_kwargs(), _Resp(), Exception("boom"), None, "error", "boom")
    )
    rows = []
    while not telemetry._queue.empty():
        rows.append(telemetry._queue.get_nowait())
    telemetry._sync_bulk_insert(rows)

    with sqlite3.connect(db) as conn:
        statuses = conn.execute(
            "SELECT status, cost_usd FROM llm_events ORDER BY id"
        ).fetchall()

    assert [status for status, _ in statuses] == ["ok", "error"]
    assert statuses[0][1] == 0.0
    assert statuses[1][1] is None
