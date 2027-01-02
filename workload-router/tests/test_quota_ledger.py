from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
import time

import pytest

from quota_ledger import QuotaLedger, Route, cost_or_none


def route(**changes):
    base = Route("r", "p", "m", "key-label", "sc.private", 1,
                 quota_type="rate_limited", input_price=0, output_price=0,
                 context_window=32000, output_limit=4096, tool_call=True,
                 stream=True, limits={"rpm": 1, "rpd": 10, "tpm": 1000, "tpd": 10000})
    return replace(base, **changes)


def reserve(ledger, candidate, now=1000):
    return ledger.reserve(candidate, 100, 100, profile="auto-chat", step="chat", now=now)


def test_all_axes_settlement_and_no_started_release():
    ledger = QuotaLedger()
    candidate = route()
    ledger.configure(candidate)
    identity = reserve(ledger, candidate)
    assert identity and reserve(ledger, candidate) is None
    ledger.start(identity, now=1000)
    with pytest.raises(ValueError, match="started"):
        ledger.cancel(identity)
    ledger.finish(identity, candidate, success=True, usage={"prompt_tokens": 50, "completion_tokens": 20},
                  latency_ms=200, quality=True, now=1001)
    assert ledger.decision(identity)["usage_estimated"] == 0
    assert ledger.capacity(candidate, 1, 1, now=1061).feasible
    assert ledger.evidence(candidate, "chat")[:2] == (3, 2)
    with pytest.raises(ValueError):
        ledger.finish(identity, candidate, success=True, latency_ms=1)


def test_atomic_cross_connection_and_shared_provider_pool(tmp_path):
    database = tmp_path / "ledger.db"
    first, second = QuotaLedger(database), QuotaLedger(database)
    a = route(limits={"rpm": 10}, provider_limits={"rpm": 1})
    b = replace(a, route_id="b", model_id="other", alias="sc.other", channel_id=2)
    first.configure(a)
    first.configure(b)
    with ThreadPoolExecutor(2) as executor:
        results = list(executor.map(lambda item: reserve(*item), [(first, a), (second, b)]))
    assert sum(identity is not None for identity in results) == 1
    assert database.stat().st_mode & 0o777 == 0o600
    first.close()
    second.close()


def test_rolling_minute_and_daily_midnight():
    ledger = QuotaLedger()
    candidate = route(limits={"rpm": 1, "rpd": 1})
    ledger.configure(candidate)
    identity = reserve(ledger, candidate, now=86400)
    ledger.start(identity, now=86400)
    ledger.finish(identity, candidate, success=True, usage={"prompt_tokens": 0, "completion_tokens": 0},
                  latency_ms=1, now=86401)
    assert not ledger.capacity(candidate, 0, 0, now=86459).feasible
    assert ledger.capacity(candidate, 0, 0, now=86461).reason == "exhausted_rpd"
    assert ledger.capacity(candidate, 0, 0, now=172800).feasible


def test_crashed_started_reservation_stays_charged():
    ledger = QuotaLedger()
    candidate = route()
    ledger.configure(candidate)
    identity = reserve(ledger, candidate)
    ledger.start(identity, now=1000)
    assert ledger.capacity(candidate, 1, 1, now=100000).reason == "exhausted_rpm"


def test_cancel_before_network_and_unknown_usage_is_conservative():
    ledger = QuotaLedger()
    candidate = route()
    ledger.configure(candidate)
    identity = reserve(ledger, candidate)
    ledger.cancel(identity)
    identity = reserve(ledger, candidate)
    ledger.start(identity, now=1000)
    ledger.finish(identity, candidate, success=False, latency_ms=1, error_class="rate_limit", now=1001)
    decision = ledger.decision(identity)
    assert decision["input_tokens"] == decision["output_tokens"] == 100
    assert decision["usage_estimated"] == 1
    assert ledger.capacity(candidate, 1, 1, now=1002).reason == "exhausted_rpm"


def test_learning_only_tightens_and_auth_is_key_wide():
    ledger = QuotaLedger()
    candidate = route(limits={"rpm": 10})
    ledger.configure(candidate)
    ledger.learn_limits(candidate, {"rpm": 2, "untrusted": 1})
    ledger.learn_limits(candidate, {"rpm": 20})
    ledger.configure(candidate)
    assert ledger.db.execute("SELECT learned FROM quota_limits WHERE window_type='rpm'").fetchone()[0] == 2
    ledger.cooldown(candidate, "rate_limit", retry_after=120, now=1000)
    assert ledger.capacity(candidate, 1, 1, now=1100).retry_after == 20
    other = replace(candidate, route_id="other", model_id="other", alias="sc.other", channel_id=2)
    ledger.configure(other)
    assert ledger.capacity(other, 1, 1, now=1100).feasible
    ledger.cooldown(candidate, "provider_rejection", status_code=401, now=1100)
    assert not ledger.capacity(other, 1, 1, now=1101).feasible


def test_unknown_metadata_and_credit_budget():
    ledger = QuotaLedger()
    for candidate, reason in [(route(input_price=None), "unknown_pricing"),
                              (route(quota_type="unknown"), "unknown_quota_type"),
                              (route(limits={}), "unknown_limits"),
                              (route(quota_type="credit_based"), "unknown_credit_balance"),
                              (route(quota_type="credit_based", credit_balance=100,
                                     limits={"rpm": 10}), "unknown_credit_price")]:
        assert ledger.capacity(candidate, 1, 1).reason == reason
    candidate = route(quota_type="credit_based", credit_balance=0.001, input_price=10, output_price=10)
    ledger.configure(candidate)
    assert reserve(ledger, candidate) is None


def test_free_classes_and_zero_customer_price_for_credits():
    ledger = QuotaLedger()
    unlimited = route(quota_type="unlimited", limits={})
    limited = route(route_id="limited", alias="sc.limited", channel_id=2,
                    quota_type="rate_limited", limits={"rpm": 5})
    credits = route(route_id="credits", alias="sc.credits", channel_id=3,
                    quota_type="credit_based", credit_balance=100,
                    credit_input_price=1_000_000, credit_output_price=1_000_000,
                    limits={"rpm": 10})
    for candidate in (unlimited, limited, credits):
        ledger.configure(candidate)
    assert unlimited.free_class == "free_unlimited"
    assert limited.free_class == "free_limited"
    assert credits.free_class == "free_credits"
    assert route(quota_type="unlimited", limits={"rpm": 5}).free_class == "free_unlimited"
    assert credits.money(10, 10) == 0
    assert credits.credit_money(10, 10) == 20
    assert ledger.capacity(credits, 10, 10).feasible
    assert ledger.estimate_cost("sc.credits", 10, 10)["cost"] == 0
    assert ledger.estimate_cost("sc.credits", 10, 10)["source"] == "free_tier"


def test_min_interval_blocks_only_until_spacing_elapses():
    ledger = QuotaLedger()
    candidate = route(quota_type="unlimited", limits={}, min_interval_seconds=7.0)
    ledger.configure(candidate)
    identity = reserve(ledger, candidate, now=1000)
    assert identity
    ledger.start(identity, now=1000)
    ledger.finish(identity, candidate, success=True,
                  usage={"prompt_tokens": 1, "completion_tokens": 1},
                  latency_ms=10, now=1001)
    blocked = ledger.capacity(candidate, 1, 1, now=1006)
    assert not blocked.feasible and blocked.reason == "min_interval"
    assert blocked.retry_after == pytest.approx(1.0)
    assert ledger.capacity(candidate, 1, 1, now=1007).feasible
    cancelled = reserve(ledger, candidate, now=2000)
    ledger.cancel(cancelled)
    assert ledger.capacity(candidate, 1, 1, now=2001).feasible


@pytest.mark.parametrize("changes", [dict(stream=1), dict(input_price="0"), dict(limits={"rpm": float("nan")}),
                                  dict(key_id="*"), dict(alias="a,b"), dict(prior_success=0),
                                  dict(min_interval_seconds=-1)])
def test_invalid_route_metadata(changes):
    with pytest.raises(ValueError):
        route(**changes)


def test_client_verdict_is_the_only_success_evidence():
    ledger = QuotaLedger()
    candidate = route()
    ledger.configure(candidate)
    assert ledger.evidence(candidate, "chat")[:2] == (2, 2)

    identity = reserve(ledger, candidate, now=1000)
    ledger.start(identity, now=1000)
    ledger.finish(identity, candidate, success=True, latency_ms=5, now=1001)
    # A clean 200 with no client verdict is neither a success nor a failure.
    assert ledger.evidence(candidate, "chat")[:2] == (2, 2)
    assert ledger.decision(identity)["verdict"] is None

    with pytest.raises(ValueError, match="unsupported verdict"):
        ledger.grade_attempt(identity, True, "looks fine")
    with pytest.raises(ValueError, match="grade must be false"):
        ledger.grade_attempt(identity, True, "unknown")
    with pytest.raises(ValueError, match="requires grade true"):
        ledger.grade_attempt(identity, False, "pass")

    ledger.grade_attempt(identity, True, "pass")
    assert ledger.evidence(candidate, "chat")[:2] == (3, 2)
    assert ledger.decision(identity)["verdict"] == "pass"
    with pytest.raises(ValueError, match="already graded"):
        ledger.grade_attempt(identity, False, "fail_test")

    failed = reserve(ledger, candidate, now=2000)
    ledger.start(failed, now=2000)
    ledger.finish(failed, candidate, success=False, latency_ms=5,
                  error_class="timeout", now=2001)
    assert ledger.evidence(candidate, "chat")[:2] == (3, 3)
    with pytest.raises(ValueError, match="not complete"):
        ledger.grade_attempt(failed, False, "timeout")

    pending = reserve(ledger, candidate, now=4000)
    ledger.start(pending, now=4000)
    with pytest.raises(ValueError, match="not complete"):
        ledger.grade_attempt(pending, True, "pass")
    with pytest.raises(ValueError, match="unknown attempt_id"):
        ledger.grade_attempt("0" * 32, True, "pass")
    ledger.close()


def test_unknown_verdict_closes_attempt_without_moving_priors():
    """No oracle is not evidence of failure: `unknown` must not inflate beta."""
    ledger = QuotaLedger()
    candidate = route()
    ledger.configure(candidate)
    identity = reserve(ledger, candidate, now=1000)
    ledger.start(identity, now=1000)
    ledger.finish(identity, candidate, success=True, latency_ms=5, now=1001)
    assert ledger.evidence(candidate, "chat")[:2] == (2, 2)

    ledger.grade_attempt(identity, False, "unknown")

    # Neither alpha nor beta moves, but the attempt is closed and cannot be
    # regraded into a pass later.
    assert ledger.evidence(candidate, "chat")[:2] == (2, 2)
    decision = ledger.decision(identity)
    assert decision["verdict"] == "unknown"
    assert decision["quality"] is None
    with pytest.raises(ValueError, match="already graded"):
        ledger.grade_attempt(identity, True, "pass")
    ledger.close()


def test_credit_renewal_is_a_closed_enum():
    with pytest.raises(ValueError, match="credit_renewal"):
        route(quota_type="credit_based", credit_balance=1, credit_renewal="weekly")


def test_verdict_enum_matches_router_state():
    from quota_ledger import VERDICTS as LEDGER_VERDICTS
    from router_state import VERDICTS as STATE_VERDICTS

    assert LEDGER_VERDICTS == STATE_VERDICTS


def test_cost_vector_is_stored_per_attempt_and_reported_as_three_numbers():
    ledger = QuotaLedger()
    candidate = route()
    ledger.configure(candidate)
    current = time.time()
    identity = ledger.reserve(candidate, 100, 100, profile="auto-chat", step="chat",
                              cost_money=0.25, cost_opportunity=0.5, now=current)
    ledger.start(identity, now=current)
    ledger.finish(identity, candidate, success=True, latency_ms=4200, now=current)
    decision = ledger.decision(identity)
    assert decision["cost_money"] == pytest.approx(0.25)
    assert decision["cost_opportunity"] == pytest.approx(0.5)
    assert decision["elapsed_s"] == pytest.approx(4.2)

    report = ledger.cost_report(days=7)
    assert report["attempts"] == 1
    assert report["pricing"] == "utilisation"
    assert report["cost_money"] == pytest.approx(0.25)
    assert report["cost_opportunity"] == pytest.approx(0.5)
    assert report["elapsed_s"] == pytest.approx(4.2)
    assert report["by_free_class"]["free_limited"]["attempts"] == 1
    assert ledger.diagnostics()["cost_7d"]["attempts"] == 1
    with pytest.raises(ValueError):
        ledger.cost_report(days=0)
    ledger.close()


def test_unknown_cost_is_null_and_cannot_poison_totals():
    assert cost_or_none(float("inf"), "cost_money") is None
    assert cost_or_none(0.5, "cost_opportunity") == 0.5
    for invalid in (-0.5, float("nan"), "0.5", True):
        with pytest.raises(ValueError):
            cost_or_none(invalid, "cost_money")
    ledger = QuotaLedger()
    candidate = route()
    ledger.configure(candidate)
    current = time.time()
    identity = ledger.reserve(candidate, 10, 10, profile="auto-chat", step="chat",
                              cost_money=float("inf"), now=current)
    ledger.start(identity, now=current)
    ledger.finish(identity, candidate, success=True, latency_ms=1, now=current)
    assert ledger.decision(identity)["cost_money"] is None
    assert ledger.cost_report(days=1)["cost_money"] == 0
    ledger.close()


def utc(year, month, day):
    return datetime(year, month, day, tzinfo=timezone.utc).timestamp()


def spend(ledger, candidate, tokens, now):
    """Settle one attempt, so its usage stops being charged as pending."""
    identity = ledger.reserve(candidate, tokens, 0, profile="auto-chat",
                              step="chat", now=now)
    if identity is None:
        return None
    ledger.start(identity, now=now)
    ledger.finish(identity, candidate, success=True,
                  usage={"prompt_tokens": tokens, "completion_tokens": 0},
                  latency_ms=1, now=now)
    return identity


def test_oracle_time_is_stored_beside_provider_time():
    ledger = QuotaLedger()
    candidate = route(limits={"rpm": 10})
    ledger.configure(candidate)
    current = time.time()
    identity = ledger.reserve(candidate, 10, 10, profile="auto-chat", step="chat", now=current)
    ledger.start(identity, now=current)
    ledger.finish(identity, candidate, success=True, latency_ms=4000, now=current)
    # Nothing is invented when the client reports no timing.
    assert ledger.decision(identity)["oracle_ms"] is None

    ledger.grade_attempt(identity, True, "pass", 31_000)
    assert ledger.decision(identity)["oracle_ms"] == 31_000
    report = ledger.cost_report(days=1)
    # Time-to-correct-result is the sum, but the two stay separately readable.
    assert report["elapsed_s"] == pytest.approx(4.0)
    assert report["oracle_s"] == pytest.approx(31.0)
    with pytest.raises(ValueError):
        ledger.grade_attempt(identity, True, "pass", 1)

    other = ledger.reserve(candidate, 10, 10, profile="auto-chat", step="chat", now=current)
    ledger.start(other, now=current)
    ledger.finish(other, candidate, success=True, latency_ms=1, now=current)
    with pytest.raises(ValueError, match="oracle_ms"):
        ledger.grade_attempt(other, True, "pass", -1)
    ledger.close()


def test_daily_renewing_credits_refill_instead_of_draining():
    ledger = QuotaLedger()
    base = route(quota_type="credit_based", credit_balance=100,
                 credit_input_price=1_000_000, credit_output_price=0, limits={})
    one_time = base
    daily = replace(base, route_id="daily", provider_id="p2", model_id="m2", key_id="key2",
                    alias="sc.daily", channel_id=3, credit_renewal="daily")
    for candidate in (one_time, daily):
        ledger.configure(candidate)
    day_one = utc(2023, 11, 14)
    # 100 tokens at $1M per 1M tokens spends the whole balance.
    assert spend(ledger, one_time, 100, day_one) is not None
    assert spend(ledger, daily, 100, day_one) is not None
    next_day = utc(2023, 11, 15)
    # A one-time grant is gone; a check-in balance refills overnight.
    assert ledger.capacity(one_time, 1, 0, now=next_day).reason == "exhausted_credits"
    assert ledger.capacity(daily, 1, 0, now=next_day).feasible
    ledger.close()


def test_daily_and_monthly_money_caps_are_independent():
    ledger = QuotaLedger()
    # No request or token caps here: this test is only about the money windows.
    candidate = route(quota_type="paid", input_price=1_000_000, output_price=0,
                      limits={}, daily_budget=5, monthly_budget=6)
    ledger.configure(candidate)
    day_one = utc(2023, 11, 14)
    assert spend(ledger, candidate, 5, day_one) is not None
    assert ledger.capacity(candidate, 1, 0, now=day_one).reason == "exhausted_money_day"
    # Tomorrow the daily cap resets, but only $1 of the month is left.
    day_two = utc(2023, 11, 15)
    assert spend(ledger, candidate, 1, day_two) is not None
    assert ledger.capacity(candidate, 1, 0, now=day_two).reason == "exhausted_money_month"
    # The next calendar month clears it again: the cap is a window, not a total.
    assert ledger.capacity(candidate, 1, 0, now=utc(2023, 12, 1)).feasible
    ledger.close()


def test_monthly_cap_is_optional_and_daily_alone_still_works():
    ledger = QuotaLedger()
    daily = route(quota_type="paid", input_price=1_000_000, output_price=0,
                  limits={}, daily_budget=5)
    ledger.configure(daily)
    for day in (14, 15, 16):
        assert spend(ledger, daily, 5, utc(2023, 11, day)) is not None
    assert ledger.db.execute(
        "SELECT COUNT(*) FROM quota_limits WHERE window_type='money_month'").fetchone()[0] == 0
    ledger.close()


def test_monthly_only_budget_binds_without_a_daily_cap():
    ledger = QuotaLedger()
    candidate = route(quota_type="paid", input_price=1_000_000, output_price=0,
                      limits={}, monthly_budget=2)
    ledger.configure(candidate)
    assert spend(ledger, candidate, 1, utc(2023, 11, 2)) is not None
    assert ledger.reserve(candidate, 2, 0, profile="auto-chat", step="chat",
                          now=utc(2023, 11, 3)) is None
    exhausted = ledger.capacity(candidate, 2, 0, now=utc(2023, 11, 3))
    assert exhausted.reason == "exhausted_money_month"
    # The retry hint points at the month boundary instead of a flat day.
    assert exhausted.retry_after == pytest.approx(utc(2023, 12, 1) - utc(2023, 11, 3))
    ledger.close()


def test_ledger_migrates_to_the_cost_vector_columns(tmp_path):
    database = tmp_path / "old.db"
    original = QuotaLedger(database)
    # Simulate a ledger written before S0, keeping every other column and index.
    for column in ("cost_money", "cost_opportunity", "elapsed_s"):
        original.db.execute(f"ALTER TABLE routing_decisions DROP COLUMN {column}")
    original.close()

    reopened = QuotaLedger(database)
    columns = {row[1] for row in reopened.db.execute("PRAGMA table_info(routing_decisions)")}
    assert {"verdict", "cost_money", "cost_opportunity", "elapsed_s"} <= columns
    reopened.close()


def test_outcome_classes_map_graded_verdicts_and_operational_failures():
    from quota_ledger import OUTCOME_CLASSES, outcome_class

    assert set(OUTCOME_CLASSES) == {"success", "semantic_failure",
                                    "operational_failure", "unclassified"}
    for verdict in ("fail_build", "fail_lint", "fail_test", "fail_scope", "fail_tamper"):
        assert outcome_class("success", verdict) == "semantic_failure"
    assert outcome_class("success", "timeout") == "operational_failure"
    assert outcome_class("failure", None) == "operational_failure"
    assert outcome_class("failure", "timeout") == "operational_failure"
    assert outcome_class("success", "pass") == "success"
    # A clean 200 with no verdict or an explicit unknown is not correctness.
    assert outcome_class("success", None) == "unclassified"
    assert outcome_class("success", "unknown") == "unclassified"

    ledger = QuotaLedger()
    candidate = route(limits={"rpm": 100, "rpd": 100, "tpm": 100000, "tpd": 100000})
    ledger.configure(candidate)
    now = 1000

    def attempt(verdict=None, *, success=True, error_class=None):
        nonlocal now
        identity = reserve(ledger, candidate, now=now)
        ledger.start(identity, now=now)
        ledger.finish(identity, candidate, success=success, latency_ms=5,
                      error_class=error_class, now=now + 1)
        if verdict is not None:
            ledger.grade_attempt(identity, verdict == "pass", verdict)
        now += 10
        return identity

    attempt()
    attempt("pass")
    attempt("fail_test")
    attempt("fail_build")
    attempt(success=False, error_class="timeout")
    expected = {"success": 1, "semantic_failure": 2,
                "operational_failure": 1, "unclassified": 1}
    assert ledger.outcomes() == expected
    assert ledger.diagnostics()["outcomes"] == expected
    # A semantic failure is not an outage: nothing was cooled.
    assert ledger.db.execute("SELECT COUNT(*) FROM cooldowns").fetchone()[0] == 0
    ledger.close()


def test_routing_decisions_schema_stores_no_prompt_content():
    ledger = QuotaLedger()
    forbidden = {"prompt", "prompts", "message", "messages", "content", "body",
                 "request", "response", "output", "text", "args", "arguments",
                 "headers"}
    objects = ledger.db.execute(
        "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')").fetchall()
    assert objects
    columns = set()
    for (name,) in objects:
        columns.update(row[1].lower()
                       for row in ledger.db.execute(f"PRAGMA table_info({name})"))
    assert columns.isdisjoint(forbidden)
    ledger.close()


def test_capacity_reports_pressure_per_axis():
    ledger = QuotaLedger()
    candidate = route(limits={"rpm": 10, "rpd": 100, "tpm": 1000, "tpd": 10000})
    ledger.configure(candidate)
    identity = reserve(ledger, candidate, now=1000)
    ledger.start(identity, now=1000)
    ledger.finish(identity, candidate, success=True,
                  usage={"prompt_tokens": 100, "completion_tokens": 100},
                  latency_ms=10, now=1001)
    capacity = ledger.capacity(candidate, 100, 100, now=1030)
    assert capacity.feasible and capacity.reason == "available"
    # Worst-axis pressure is unchanged; each axis keeps its own ratio.
    assert capacity.pressure == pytest.approx(0.4)
    assert capacity.pressure_by_axis == pytest.approx(
        {"rpm": 0.2, "rpd": 0.02, "tpm": 0.4, "tpd": 0.04})

    # A stricter shared-pool limit on the same axis wins in the per-axis map,
    # including when that axis is the one that blocks admission.
    pooled = route(route_id="pooled", model_id="other", alias="sc.pooled",
                   channel_id=2, limits={"rpm": 10}, provider_limits={"rpm": 1})
    ledger.configure(pooled)
    blocked = ledger.capacity(pooled, 0, 0, now=1000)
    # The reservation above counted against the shared pool for this provider.
    assert not blocked.feasible and blocked.reason == "exhausted_rpm"
    assert blocked.pressure == pytest.approx(1.0)
    assert blocked.pressure_by_axis["rpm"] == pytest.approx(1.0)

    ledger.cooldown(candidate, "rate_limit", now=1030)
    assert ledger.capacity(candidate, 1, 1, now=1031).pressure_by_axis == {}
    ledger.close()
