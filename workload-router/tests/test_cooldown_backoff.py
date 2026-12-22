"""Adaptive circuit-breaker cooldowns: backoff, jitter, cap and success reset."""

from dataclasses import replace
import sqlite3

import pytest

import quota_ledger
from quota_ledger import QuotaLedger, Route


def route(**changes):
    base = Route("r", "p", "m", "key-1", "sc.private", 1,
                 quota_type="rate_limited", input_price=0, output_price=0,
                 context_window=32000, output_limit=4096, tool_call=True,
                 stream=True, limits={"rpm": 100})
    return replace(base, **changes)


def cooldown_row(ledger, candidate):
    return ledger.db.execute(
        "SELECT until_at, error_class, consecutive FROM cooldowns "
        "WHERE provider_id=? AND model_id=? AND key_id=?",
        (candidate.provider_id, candidate.model_id, candidate.key_id),
    ).fetchone()


def test_first_failure_keeps_base_delay_with_bounded_jitter():
    ledger = QuotaLedger()
    candidate = route()
    ledger.configure(candidate)
    ledger.cooldown(candidate, "upstream_failure", now=1000)
    row = cooldown_row(ledger, candidate)
    # Base 15 s, +/- 20 % jitter.
    assert row["consecutive"] == 1
    assert 12.0 <= row["until_at"] - 1000 <= 18.0
    assert row["error_class"] == "upstream_failure"


def test_repeated_failures_double_the_delay_and_cap_it(monkeypatch):
    monkeypatch.setattr(quota_ledger.random, "uniform", lambda low, high: 1.0)
    ledger = QuotaLedger()
    candidate = route()
    ledger.configure(candidate)
    delays = []
    for _ in range(12):
        ledger.cooldown(candidate, "upstream_failure", now=1000)
        row = cooldown_row(ledger, candidate)
        delays.append(row["until_at"] - 1000)
    # 15, 30, 60, 120, 240, 480, 900 (cap) ... and the streak stops at 8.
    assert delays[:6] == [15.0, 30.0, 60.0, 120.0, 240.0, 480.0]
    assert delays[6:] == [900.0] * 6
    assert cooldown_row(ledger, candidate)["consecutive"] == quota_ledger.COOLDOWN_MAX_STREAK


def test_provider_retry_and_reset_hints_are_floors_not_jittered_away():
    ledger = QuotaLedger()
    candidate = route()
    ledger.configure(candidate)
    ledger.cooldown(candidate, "upstream_failure", retry_after=120, now=1000)
    assert cooldown_row(ledger, candidate)["until_at"] - 1000 == 120
    ledger.cooldown(candidate, "upstream_failure", reset_at=1000 + 400, now=1000)
    assert cooldown_row(ledger, candidate)["until_at"] - 1000 == 400
    # A short hint cannot shorten the computed backoff for the next streak.
    fresh = QuotaLedger()
    fresh.configure(candidate)
    fresh.cooldown(candidate, "upstream_failure", retry_after=1, now=1000)
    assert 12.0 <= cooldown_row(fresh, candidate)["until_at"] - 1000 <= 18.0


def test_success_resets_streak_and_clears_expired_or_active_cooldown():
    ledger = QuotaLedger()
    candidate = route()
    ledger.configure(candidate)
    identity = ledger.reserve(candidate, 10, 10, profile="auto-chat", step="chat", now=1000)
    ledger.start(identity, now=1000)
    ledger.cooldown(candidate, "upstream_failure", now=1000)
    ledger.cooldown(candidate, "upstream_failure", now=1000)
    assert cooldown_row(ledger, candidate)["consecutive"] == 2
    assert not ledger.capacity(candidate, 1, 1, now=1001).feasible
    ledger.finish(identity, candidate, success=True, latency_ms=50, now=1002)
    assert cooldown_row(ledger, candidate) is None
    assert ledger.capacity(candidate, 1, 1, now=1003).feasible
    ledger.cooldown(candidate, "upstream_failure", now=1004)
    assert cooldown_row(ledger, candidate)["consecutive"] == 1
    assert 12.0 <= cooldown_row(ledger, candidate)["until_at"] - 1004 <= 18.0


def test_auth_failure_is_key_wide_capped_and_cleared_by_any_key_success():
    ledger = QuotaLedger()
    candidate = route()
    other = replace(candidate, route_id="other", model_id="other", alias="sc.other", channel_id=2)
    ledger.configure(candidate)
    ledger.configure(other)
    ledger.cooldown(candidate, "provider_rejection", status_code=401, now=1000)
    assert not ledger.capacity(other, 1, 1, now=1001).feasible
    key_row = ledger.db.execute(
        "SELECT consecutive, error_class FROM cooldowns WHERE model_id='*'"
    ).fetchone()
    assert key_row["consecutive"] == 1 and key_row["error_class"] == "provider_rejection"
    for _ in range(6):
        ledger.cooldown(candidate, "provider_rejection", status_code=403, now=1000)
    key_row = ledger.db.execute(
        "SELECT until_at, consecutive FROM cooldowns WHERE model_id='*'"
    ).fetchone()
    assert key_row["consecutive"] == 7
    assert key_row["until_at"] - 1000 <= quota_ledger.COOLDOWN_MAX_BY_CLASS["provider_rejection"]
    identity = ledger.reserve(other, 10, 10, profile="auto-chat", step="chat", now=1000)
    assert identity is None  # still cooling down
    # An in-flight success from before the auth failure proves the key works.
    ledger.db.execute("UPDATE cooldowns SET until_at=0")
    identity = ledger.reserve(other, 10, 10, profile="auto-chat", step="chat", now=1000)
    ledger.start(identity, now=1000)
    ledger.finish(identity, other, success=True, latency_ms=20, now=1001)
    assert ledger.db.execute("SELECT COUNT(*) FROM cooldowns").fetchone()[0] == 0


def test_failed_attempt_does_not_reset_the_streak():
    ledger = QuotaLedger()
    candidate = route()
    ledger.configure(candidate)
    identity = ledger.reserve(candidate, 10, 10, profile="auto-chat", step="chat", now=1000)
    ledger.start(identity, now=1000)
    ledger.cooldown(candidate, "timeout", now=1000)
    ledger.finish(identity, candidate, success=False, latency_ms=50, error_class="timeout", now=1001)
    assert cooldown_row(ledger, candidate)["consecutive"] == 1
    ledger.cooldown(candidate, "timeout", now=1002)
    assert cooldown_row(ledger, candidate)["consecutive"] == 2


def test_old_ledger_schema_gains_the_streak_column(tmp_path):
    path = tmp_path / "ledger.db"
    ledger = QuotaLedger(path)
    candidate = route()
    ledger.configure(candidate)
    ledger.db.execute("ALTER TABLE cooldowns DROP COLUMN consecutive")
    ledger.close()
    reopened = QuotaLedger(path)
    columns = {row[1] for row in reopened.db.execute("PRAGMA table_info(cooldowns)")}
    assert "consecutive" in columns
    reopened.cooldown(candidate, "timeout", now=1000)
    row = cooldown_row(reopened, candidate)
    assert row["consecutive"] == 1
    reopened.close()
    assert sqlite3.sqlite_version  # documents the DROP COLUMN-capable engine
