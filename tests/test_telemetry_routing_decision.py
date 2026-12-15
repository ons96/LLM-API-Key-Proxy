"""Tests for the routing-decision columns on llm_events - task-board #1414.

The nightly meta-loop (#1411) can only learn from attribution: which category a
request was, what the policy wanted, what actually served it, and why they
differed. Those four facts live on the existing per-request row; this file pins
that they are written, that old DBs migrate, and that no prompt text can ride
along in them.
"""

import asyncio
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from proxy_app.telemetry import logger as tl  # noqa: E402

DECISION_COLUMNS = ("prompt_category", "policy_target", "resolved_target", "decision_reason")


class _Resp:
    """Minimal stand-in for a LiteLLM ModelResponse."""

    model = "llama-3.3-70b"
    usage = {"prompt_tokens": 12, "completion_tokens": 40}
    _hidden_params = {"response_cost": 0.0}


def _columns(db_path):
    with sqlite3.connect(db_path) as conn:
        return [row[1] for row in conn.execute("PRAGMA table_info(llm_events)")]


def _one_row(db_path):
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute("SELECT * FROM llm_events ORDER BY id DESC LIMIT 1").fetchone()


def _kwargs(metadata, prompt="Write a parser for this file"):
    return {
        "litellm_call_id": "req-1414",
        "model": "groq/llama-3.3-70b",
        "stream": False,
        "messages": [{"role": "user", "content": prompt}],
        "litellm_params": {
            "custom_llm_provider": "groq",
            "metadata": metadata,
        },
    }


def _record(db_path, metadata, prompt="Write a parser for this file"):
    """Run one event through the real enqueue -> writer path."""
    telemetry = tl.TelemetryLogger(db_path=db_path)
    telemetry._start_times["req-1414"] = tl._now_ms() - 50
    asyncio.run(telemetry._enqueue(_kwargs(metadata, prompt), _Resp(), None, None, "ok", None))
    telemetry._sync_bulk_insert([telemetry._queue.get_nowait()])


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


def test_fresh_db_has_the_decision_columns(tmp_path):
    db = tmp_path / "fresh.db"
    tl.init_db(str(db))
    cols = _columns(db)
    for name in DECISION_COLUMNS:
        assert name in cols
    assert "model" in cols and "provider" in cols, "existing columns must survive"


def test_old_db_is_migrated_without_losing_rows(tmp_path):
    db = tmp_path / "old.db"
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE llm_events (id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " request_id TEXT, ts_start REAL, model TEXT, provider TEXT)"
        )
        conn.execute(
            "INSERT INTO llm_events (request_id, ts_start, model, provider)"
            " VALUES ('pre-1414', 1.0, 'old/model', 'old')"
        )

    tl.init_db(str(db))

    for name in DECISION_COLUMNS:
        assert name in _columns(db)
    row = _one_row(db)
    assert row["request_id"] == "pre-1414", "migration must not drop history"
    assert row["prompt_category"] is None


def test_init_db_is_idempotent(tmp_path):
    db = tmp_path / "twice.db"
    tl.init_db(str(db))
    tl.init_db(str(db))
    cols = _columns(db)
    assert cols.count("decision_reason") == 1


# ---------------------------------------------------------------------------
# Sanitising
# ---------------------------------------------------------------------------


def test_metadata_helper_keeps_only_usable_values():
    meta = tl.routing_decision_metadata(
        prompt_category="code-gen",
        policy_target="",
        resolved_target=None,
        decision_reason=42,
    )
    assert meta == {"prompt_category": "code-gen"}


def test_metadata_helper_caps_length():
    meta = tl.routing_decision_metadata(policy_target="p" * 500)
    assert len(meta["policy_target"]) == tl._MAX_DECISION_LEN


@pytest.mark.parametrize(
    "value",
    [
        "write a parser for this file",       # prose
        "code-gen\nsecond line",              # smuggled newline
        '{"prompt": "hello"}',                # json blob
        "hello@example.com key=value",        # prose with punctuation
        "   ",                                 # blank
        "",                                    # empty
    ],
)
def test_metadata_helper_drops_non_identifiers(value):
    assert tl.routing_decision_metadata(prompt_category=value) == {}


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------


def test_row_records_the_decision(tmp_path):
    db = tmp_path / "decision.db"
    _record(
        db,
        tl.routing_decision_metadata(
            prompt_category="code-gen",
            policy_target="coder-pool",
            resolved_target="groq/llama-3.3-70b",
            decision_reason="policy_target_exhausted",
        ),
    )
    row = _one_row(db)
    assert row["prompt_category"] == "code-gen"
    assert row["policy_target"] == "coder-pool"
    assert row["resolved_target"] == "groq/llama-3.3-70b"
    assert row["decision_reason"] == "policy_target_exhausted"


def test_row_carries_no_prompt_text(tmp_path):
    """A hostile caller cannot use a decision field as a prompt side channel."""
    db = tmp_path / "privacy.db"
    secret_prompt = "my passphrase is hunter2 and here is the rest of the body " * 20
    _record(
        db,
        tl.routing_decision_metadata(
            prompt_category=secret_prompt,  # a hostile/buggy caller
            policy_target=secret_prompt,
            resolved_target="groq/llama-3.3-70b",  # a real identifier still lands
        ),
        prompt=secret_prompt,
    )
    row = _one_row(db)
    serialized = " ".join(str(v) for v in tuple(row))
    assert "hunter2" not in serialized
    assert "my passphrase" not in serialized
    assert row["prompt_category"] is None
    assert row["policy_target"] is None
    assert row["resolved_target"] == "groq/llama-3.3-70b"


def test_legacy_event_writes_nulls_and_keeps_old_columns(tmp_path):
    db = tmp_path / "legacy.db"
    _record(db, {"caller": "opencode", "waited_for_429": 0})
    row = _one_row(db)
    for name in DECISION_COLUMNS:
        assert row[name] is None, "a caller without a decision hook writes NULLs"
    assert row["caller"] == "opencode"
    assert row["model"] == "groq/llama-3.3-70b"
    assert row["provider"] == "groq"


def test_prefix_cache_upsert_still_works(tmp_path):
    db = tmp_path / "cache.db"
    telemetry = tl.TelemetryLogger(db_path=db)
    resp = _Resp()
    resp.usage = {
        "prompt_tokens": 12,
        "completion_tokens": 40,
        "prompt_tokens_details": {"cached_tokens": 8},
    }
    telemetry._start_times["req-1414"] = tl._now_ms() - 50
    asyncio.run(
        telemetry._enqueue(
            _kwargs({"prefix_hash": "abc123", "prompt_category": "short-qa"}),
            resp,
            None,
            None,
            "ok",
            None,
        )
    )
    telemetry._sync_bulk_insert([telemetry._queue.get_nowait()])

    assert _one_row(db)["prompt_category"] == "short-qa"
    with sqlite3.connect(db) as conn:
        cached = conn.execute(
            "SELECT provider, model, prefix_hash, last_cached_tokens FROM prefix_cache_state"
        ).fetchall()
    assert cached == [("groq", "llama-3.3-70b", "abc123", 8)]

def test_dispatch_provider_metadata_wins_over_transport_label(tmp_path):
    """#1443: when a dispatch site stashes the real provider in metadata,
    concrete_provider records it instead of the litellm transport label."""
    db = str(tmp_path / "dispatch.db")
    tl.init_db(db)
    telemetry = tl.TelemetryLogger(db_path=db)
    telemetry._start_times["req-1443"] = tl._now_ms() - 50
    kwargs = _kwargs({"dispatch_provider": "cliproxyapi"})
    kwargs["litellm_params"]["custom_llm_provider"] = "openai"
    asyncio.run(telemetry._enqueue(kwargs, _Resp(), None, None, "ok", None))
    telemetry._sync_bulk_insert([telemetry._queue.get_nowait()])
    row = _one_row(db)
    assert row["concrete_provider"] == "cliproxyapi"
    assert row["concrete_model"] == "llama-3.3-70b"

