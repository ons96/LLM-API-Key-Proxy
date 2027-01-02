"""Evidence separates operational failures from verdicts and uses oracle time."""

import pytest

from quota_ledger import QuotaLedger
from route_policy import Weights, Work, rank_routes, score_route
from test_quota_ledger import reserve, route


def attempt(ledger, candidate, *, now, success=True, latency_ms=1000,
            error_class=None, usage=None):
    identity = reserve(ledger, candidate, now=now)
    assert identity
    ledger.start(identity, now=now)
    ledger.finish(identity, candidate, success=success, usage=usage,
                  latency_ms=latency_ms, error_class=error_class, now=now + 1)
    return identity


def test_evidence_keeps_correctness_and_availability_separate():
    ledger = QuotaLedger()
    candidate = route(quota_type="unlimited", limits={})
    ledger.configure(candidate)

    initial = ledger.evidence(candidate, "chat")
    assert (initial.alpha, initial.beta, initial.latency_ms) == (
        2, 2, candidate.latency_ms)
    assert initial.operational_failures == 0 and initial.settled == 0
    assert initial.oracle_ms == 0.0

    # A provider-path failure is availability, not a wrong answer.
    attempt(ledger, candidate, now=1000, success=False, latency_ms=1000,
            error_class="timeout")
    after_timeout = ledger.evidence(candidate, "chat")
    assert after_timeout[:2] == (2, 2)
    assert (after_timeout.operational_failures, after_timeout.settled) == (1, 1)

    # A graded pass moves alpha and carries the measured verification time.
    passed = attempt(ledger, candidate, now=2000, latency_ms=1000,
                     usage={"prompt_tokens": 10, "completion_tokens": 10})
    ledger.grade_attempt(passed, True, "pass", oracle_ms=2500)
    after_pass = ledger.evidence(candidate, "chat")
    assert after_pass[:2] == (3, 2)
    assert after_pass.oracle_ms == 2500.0
    assert (after_pass.operational_failures, after_pass.settled) == (1, 2)
    assert after_pass.latency_ms == 1000.0

    # A client oracle timeout did not prove the answer wrong: operational only.
    timed_out = attempt(ledger, candidate, now=3000, latency_ms=1000,
                        usage={"prompt_tokens": 10, "completion_tokens": 10})
    ledger.grade_attempt(timed_out, False, "timeout", oracle_ms=9000)
    after_client_timeout = ledger.evidence(candidate, "chat")
    assert after_client_timeout[:2] == (3, 2)
    assert after_client_timeout.operational_failures == 2
    assert after_client_timeout.oracle_ms == pytest.approx((2500 + 9000) / 2)

    # A build or test failure is semantic evidence and moves beta only.
    failed = attempt(ledger, candidate, now=4000, latency_ms=1000,
                     usage={"prompt_tokens": 10, "completion_tokens": 10})
    ledger.grade_attempt(failed, False, "fail_test")
    after_semantic = ledger.evidence(candidate, "chat")
    assert after_semantic[:2] == (3, 3)
    assert (after_semantic.operational_failures, after_semantic.settled) == (2, 4)
    ledger.close()


def test_operational_failure_costs_retry_time_not_correctness_prior():
    ledger = QuotaLedger()
    candidate = route(quota_type="unlimited", limits={}, latency_ms=1000)
    ledger.configure(candidate)
    work = Work("auto-chat", "chat", 10, 10)
    weights = Weights(chat_time_value=1, escalation_cost=0)
    assert score_route(candidate, work, ledger, weights=weights).score == pytest.approx(2.0)

    attempt(ledger, candidate, now=1000, success=False, latency_ms=1000,
            error_class="timeout")
    scored = score_route(candidate, work, ledger, weights=weights)
    assert (scored.alpha, scored.beta) == (2, 2)
    assert scored.semantic_failure_probability == pytest.approx(0.5)
    # One failure in one settled attempt is damped to 1 / (1 + 1) = 0.5.
    assert scored.operational_failure_rate == pytest.approx(0.5)
    assert scored.failure_probability == pytest.approx(0.75)
    # Provider time 1 s, one attempt expected: 1 / ((1 - 0.5) * (1 - 0.5)) = 4.
    assert scored.score == pytest.approx(4.0)
    ledger.close()


def test_semantic_failure_drives_escalation_and_oracle_time_enters_expected_time():
    ledger = QuotaLedger()
    candidate = route(quota_type="unlimited", limits={}, latency_ms=1000)
    ledger.configure(candidate)
    work = Work("auto-chat", "chat", 10, 10)
    weights = Weights(chat_time_value=1, escalation_cost=3)
    graded = attempt(ledger, candidate, now=1000, latency_ms=1000,
                     usage={"prompt_tokens": 10, "completion_tokens": 10})
    ledger.grade_attempt(graded, False, "fail_test", oracle_ms=3000)
    scored = score_route(candidate, work, ledger, weights=weights)
    # Priors (2, 2) plus one semantic failure: beta 3, alpha 2, s = 0.6.
    assert scored.semantic_failure_probability == pytest.approx(0.6)
    assert scored.failure_probability == pytest.approx(0.6)
    assert scored.operational_failure_rate == 0.0
    # Provider time and verification time stay separate until the decision.
    assert scored.seconds == 1.0
    assert scored.oracle_seconds == 3.0
    assert scored.total_seconds == 4.0
    assert scored.score == pytest.approx((4.0 * 1 + 0.6 * 3) / 0.4)
    ledger.close()


def test_measured_oracle_time_can_change_route_order():
    ledger = QuotaLedger()
    fast = route(route_id="fast", alias="sc.fast", provider_id="p1",
                 model_id="m1", channel_id=1, quota_type="unlimited",
                 limits={}, latency_ms=1000)
    steady = route(route_id="steady", alias="sc.steady", provider_id="p2",
                   model_id="m2", channel_id=2, quota_type="unlimited",
                   limits={}, latency_ms=2500)
    for candidate in (fast, steady):
        ledger.configure(candidate)
    work = Work("auto-chat", "chat", 10, 10)
    weights = Weights(chat_time_value=1, escalation_cost=0)
    assert rank_routes([fast, steady], work, ledger, weights=weights,
                       explore=False)[0].route.route_id == "fast"

    graded = attempt(ledger, fast, now=1000, latency_ms=1000,
                     usage={"prompt_tokens": 10, "completion_tokens": 10})
    ledger.grade_attempt(graded, True, "pass", oracle_ms=5000)
    scored_fast = score_route(fast, work, ledger, weights=weights)
    assert scored_fast.total_seconds == pytest.approx(6.0)
    # fast: 6 s / (1 - 0.4) = 10; steady: 2.5 s / (1 - 0.5) = 5.
    assert scored_fast.score == pytest.approx(10.0)
    assert score_route(steady, work, ledger, weights=weights).score == pytest.approx(5.0)
    assert rank_routes([fast, steady], work, ledger, weights=weights,
                       explore=False)[0].route.route_id == "steady"
    ledger.close()
