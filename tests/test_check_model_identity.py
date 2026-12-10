"""Tests for scripts/check_model_identity.py.

The real gateway telemetry DB stores success as ``status = 'ok'`` and most
successful rows have a very short completion. The loader read
``status = 'success'`` with ``completion_tokens > 50``, which matched nothing
there, so it silently reported "0 served pairs" and never compared live traffic.

Run: python -m pytest tests/test_check_model_identity.py -q
"""

from __future__ import annotations

import importlib.util
import sqlite3
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "check_model_identity",
    _REPO_ROOT / "scripts" / "check_model_identity.py",
)
assert _spec is not None and _spec.loader is not None
check_model_identity = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_model_identity)

COLUMNS = (
    "id INTEGER PRIMARY KEY, ts_start REAL, model TEXT, provider TEXT, "
    "completion_tokens INTEGER, status TEXT, concrete_provider TEXT, "
    "concrete_model TEXT"
)


def make_db(path: Path, rows) -> str:
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(f"CREATE TABLE llm_events ({COLUMNS})")
        conn.executemany(
            "INSERT INTO llm_events "
            "(ts_start, model, provider, completion_tokens, status, "
            " concrete_provider, concrete_model) VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.commit()
    finally:
        conn.close()
    return str(path)


def test_ok_status_counts_as_success(tmp_path: Path) -> None:
    now = time.time()
    db = make_db(
        tmp_path / "telemetry.db",
        [(now - 60, "gpt-6-luna", "openai", 12, "ok", "openai", "")],
    )

    served = check_model_identity.load_served_models(db, window_h=24)

    assert served == {("openai", "gpt-6-luna"): 1}


def test_short_completions_are_counted_by_default(tmp_path: Path) -> None:
    now = time.time()
    db = make_db(
        tmp_path / "telemetry.db",
        [(now - 60, "gpt-6-luna", "openai", 3, "ok", "openai", "")],
    )

    assert check_model_identity.load_served_models(db, window_h=24)


def test_token_floor_can_be_raised_to_skip_probe_traffic(tmp_path: Path) -> None:
    now = time.time()
    db = make_db(
        tmp_path / "telemetry.db",
        [
            (now - 60, "gpt-6-luna", "openai", 3, "ok", "openai", ""),
            (now - 60, "gpt-6-luna", "openai", 900, "ok", "openai", ""),
        ],
    )

    served = check_model_identity.load_served_models(
        db, window_h=24, min_completion_tokens=50
    )

    assert served == {("openai", "gpt-6-luna"): 1}


def test_error_rows_and_old_rows_are_excluded(tmp_path: Path) -> None:
    now = time.time()
    db = make_db(
        tmp_path / "telemetry.db",
        [
            (now - 60, "gpt-6-luna", "openai", 100, "error", "openai", ""),
            (now - 60, "old-model", "openai", 100, "ok", "openai", ""),
            (now - 60, "gpt-6-luna", "openai", 100, "ok", "openai", ""),
        ],
    )
    # Push the second row outside the window.
    conn = sqlite3.connect(db)
    conn.execute(
        "UPDATE llm_events SET ts_start = ? WHERE model = 'old-model'",
        (now - 10 * 86400,),
    )
    conn.commit()
    conn.close()

    served = check_model_identity.load_served_models(db, window_h=24)

    assert served == {("openai", "gpt-6-luna"): 1}


def test_concrete_provider_wins_over_the_gateway_provider(tmp_path: Path) -> None:
    now = time.time()
    db = make_db(
        tmp_path / "telemetry.db",
        [(now - 60, "gpt-6-luna", "freetheai", 100, "ok", "openai", "gpt-6-luna")],
    )

    served = check_model_identity.load_served_models(db, window_h=24)

    assert served == {("openai", "gpt-6-luna"): 1}
