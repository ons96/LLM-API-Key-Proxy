"""Tier-aware routing, disabled routes and verified time stats (provider-free)."""

from dataclasses import replace
import json

import pytest

from health_probe import chain_snapshot, refresh_chain_snapshots
from newapi_runtime import Runtime, prepare
from quota_ledger import QuotaLedger, Route
from route_policy import Work, Weights, rank_routes, score_route
from router_state import RouterState


def route(name="a", **changes):
    base = Route(name, "local-provider", name, "opaque-key", "sc." + name,
                 1 if name == "a" else 2, quota_type="unlimited", input_price=0,
                 output_price=0, context_window=262144, output_limit=32768,
                 tool_call=True, stream=True, limits={}, latency_ms=2000)
    return replace(base, **changes)


def work(**changes):
    base = Work("auto-coding", "implement", 100, 100, min_intelligence=0.55,
                intelligence_weight=3, tier="elite")
    return replace(base, **changes)


def test_intelligence_floor_blocks_known_low_route_but_keeps_unknown():
    ledger = QuotaLedger()
    strong = route("strong", alias="sc.strong")
    weak = route("weak", alias="sc.weak", channel_id=3)
    unknown = route("unknown", alias="sc.unknown", channel_id=4)
    for candidate in (strong, weak, unknown):
        ledger.configure(candidate)
    ledger.set_route_intelligence("strong", 0.80, source="test")
    ledger.set_route_intelligence("weak", 0.30, source="test")

    ranked = rank_routes([strong, weak, unknown], work(), ledger, explore=False)
    ids = [item.route.route_id for item in ranked]
    assert "weak" not in ids
    weak_score = score_route(weak, work(), ledger)
    assert weak_score.reason == "intelligence_floor"
    strong_score = next(item for item in ranked if item.route.route_id == "strong")
    unknown_score = next(item for item in ranked if item.route.route_id == "unknown")
    assert strong_score.intelligence_penalty == 0.0
    assert unknown_score.intelligence is None
    assert unknown_score.intelligence_penalty == pytest.approx(0.02 * 3 * 0.55)
    assert strong_score.score < unknown_score.score


def test_untiered_work_is_unchanged_by_intelligence_scores():
    ledger = QuotaLedger()
    scored = route("scored", alias="sc.scored")
    unscored = route("unscored", alias="sc.unscored", channel_id=2)
    ledger.configure(scored)
    ledger.configure(unscored)
    ledger.set_route_intelligence("scored", 0.9)
    plain = Work("auto-chat", "chat", 100, 100)
    first = score_route(scored, plain, ledger)
    second = score_route(unscored, plain, ledger)
    assert first.intelligence_penalty == 0.0 and second.intelligence_penalty == 0.0
    assert first.score == second.score
    assert first.intelligence == 0.9 and second.intelligence is None
    # Known route below a non-zero floor is infeasible even with a floor only.
    low = score_route(scored, Work("auto-coding", "implement", 100, 100,
                                   min_intelligence=0.95, intelligence_weight=1), ledger)
    assert low.reason == "intelligence_floor"


def test_intelligence_is_stored_outside_route_metadata_for_rollback():
    ledger = QuotaLedger()
    candidate = route()
    ledger.configure(candidate)
    ledger.set_route_intelligence("a", 0.61, source="rankings")
    metadata = json.loads(ledger.db.execute(
        "SELECT metadata FROM routes WHERE route_id='a'").fetchone()[0])
    assert "intelligence" not in metadata
    # An older release rebuilds Route(**metadata) without knowing the new table.
    rebuilt = Route(**metadata)
    assert (rebuilt.route_id, rebuilt.alias, rebuilt.model_id) == ("a", "sc.a", "a")
    assert ledger.route_intelligence("a") == pytest.approx(0.61)
    with pytest.raises(ValueError):
        ledger.set_route_intelligence("a", 1.5)
    with pytest.raises(ValueError):
        ledger.set_route_intelligence("missing", 0.5)
    ledger.clear_route_intelligence("a")
    assert ledger.route_intelligence("a") is None


def test_disabled_route_is_excluded_from_ranking_and_runtime():
    ledger, state = QuotaLedger(), RouterState()
    try:
        first = route("a", alias="sc.a")
        second = route("b", alias="sc.b", channel_id=2)
        ledger.configure(first)
        ledger.configure(second)
        ledger.cooldown(first, "upstream_failure", now=1000)
        ledger.record_probe(first, False, error_class="upstream_failure",
                            disable_after=1, now=1100)
        assert ledger.availability("a")["state"] == "disabled"
        work_item = Work("auto-chat", "chat", 100, 100)
        assert [item.route.route_id for item in rank_routes(
            [first, second], work_item, ledger, explore=False,
            disabled_ids=ledger.disabled_route_ids())] == ["b"]
        infeasible = rank_routes([first, second], work_item, ledger, explore=False,
                                 include_infeasible=True,
                                 disabled_ids=ledger.disabled_route_ids())
        disabled = next(item for item in infeasible if item.route.route_id == "a")
        assert disabled.reason == "disabled" and disabled.score == float("inf")

        runtime = Runtime(ledger, state, "http://127.0.0.1:8002/v1", "test-relay",
                          explore=False)
        prepared = prepare({"model": "auto-chat",
                            "messages": [{"role": "user", "content": "hi"}]})
        ranked = runtime.ranked(prepared)
        assert [item.route.route_id for item in ranked] == ["b"]
        # A real success re-adds the route automatically.
        identity = ledger.reserve(first, 10, 10, profile="auto-chat", step="chat",
                                  now=1200)
        ledger.start(identity, now=1200)
        ledger.finish(identity, first, success=True, latency_ms=50, now=1201)
        assert ledger.availability("a")["state"] == "healthy"
        assert ledger.availability("a")["recovered_at"] == 1201
        assert "a" in [item.route.route_id for item in runtime.ranked(prepared)]
    finally:
        state.close()
        ledger.close()


def test_chain_snapshot_orders_by_tier_and_availability():
    ledger = QuotaLedger()
    strong = route("strong", alias="sc.strong")
    weak = route("weak", alias="sc.weak", channel_id=3)
    unknown = route("unknown", alias="sc.unknown", channel_id=4)
    for candidate in (strong, weak, unknown):
        ledger.configure(candidate)
    ledger.set_route_intelligence("strong", 0.8)
    ledger.set_route_intelligence("weak", 0.25)
    snapshot = chain_snapshot(ledger, aliases=["coding-elite", "coding-fast"])
    assert snapshot["aliases"] == 2
    elite = snapshot["chains"]["coding-elite"]
    assert elite["tier"] == "elite" and elite["intelligence_floor"] == 0.55
    assert "strong" in elite["order"] and "unknown" in elite["order"]
    assert "weak" not in elite["order"]
    reasons = {entry["route_id"]: entry["reason"] for entry in elite["entries"]}
    assert reasons["weak"] == "intelligence_floor"
    fast = snapshot["chains"]["coding-fast"]
    assert fast["intelligence_floor"] == 0.20
    assert "weak" in fast["order"]

    refreshed = refresh_chain_snapshots(ledger, now=5000)
    assert refreshed["aliases"] == 22
    saved = ledger.chain_snapshots()
    assert saved["updated_at"] == 5000
    assert saved["chains"]["coding-elite"]["order"] == elite["order"]
    with pytest.raises(ValueError):
        chain_snapshot(ledger, aliases=["nope"])


def test_route_stats_report_verified_time_to_correct_result():
    import time
    ledger = QuotaLedger()
    candidate = route()
    ledger.configure(candidate)
    now = time.time() - 100
    ok = ledger.reserve(candidate, 10, 10, profile="auto-chat", step="chat", now=now)
    ledger.start(ok, now=now)
    ledger.finish(ok, candidate, success=True, latency_ms=2000,
                  usage={"prompt_tokens": 10, "completion_tokens": 10}, now=now + 2)
    ledger.grade_attempt(ok, True, "pass", oracle_ms=2500)
    failed = ledger.reserve(candidate, 10, 10, profile="auto-chat", step="chat", now=now + 10)
    ledger.start(failed, now=now + 10)
    ledger.finish(failed, candidate, success=False, latency_ms=500,
                  error_class="timeout", now=now + 11)
    ledger.cooldown(candidate, "timeout", now=now + 11)
    stats = ledger.route_stats(7)
    assert len(stats) == 1
    row = stats[0]
    assert row["route_id"] == "a" and row["attempts"] == 2
    assert row["successes"] == 1 and row["failures"] == 1
    assert row["graded_passes"] == 1 and row["unclassified"] == 0
    # elapsed_s 2.0 + oracle 2.5 s.
    assert row["time_to_correct_s"] == pytest.approx(4.5)
    assert row["avg_time_to_correct_s"] == pytest.approx(4.5)
    assert row["availability"]["state"] == "degraded"
    assert row["intelligence"] is None
    diagnostics = ledger.diagnostics()
    assert diagnostics["availability"] == {"healthy": 0, "degraded": 1, "disabled": 0}
    assert diagnostics["intelligence"] == {"scored": 0, "unknown": 1}
    assert diagnostics["probes_24h"] == {"ok": 0, "failed": 0}
    assert diagnostics["chains"] == {"snapshots": 0, "updated_at": None}
