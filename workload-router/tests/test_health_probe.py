"""In-process probes, recovery, channel recheck and maintenance worker."""

from dataclasses import replace
import time

import pytest

from health_probe import (MaintenanceWorker, ProbeConfig, execute_probe,
                          probe_config_from_env, recheck_sidecar_channels,
                          run_probe_cycle)
from newapi_runtime import Runtime
from provider_adapter import ProviderCompletion, ProviderError
from quota_ledger import QuotaLedger, Route
from router_state import RouterState


def route(name="a", **changes):
    base = Route(name, "local-provider", name, "opaque-key", "sc." + name,
                 1 if name == "a" else 2, quota_type="unlimited", input_price=0,
                 output_price=0, context_window=262144, output_limit=32768,
                 tool_call=True, stream=True, limits={}, latency_ms=2000)
    return replace(base, **changes)


class Adapter:
    def __init__(self, action):
        self.action = action
        self.calls = []

    def complete(self, deployment, data):
        self.calls.append((deployment.model, data.to_payload(deployment.model, False)))
        if isinstance(self.action, Exception):
            raise self.action
        return self.action


def fixture(action=None):
    ledger, state = QuotaLedger(), RouterState()
    runtime = Runtime(ledger, state, "http://127.0.0.1:8002/v1", "test-relay",
                      explore=False)
    candidate = route()
    ledger.configure(candidate)
    adapter = Adapter(action if action is not None else ProviderCompletion(
        {"role": "assistant", "content": "ok"}, "stop",
        {"prompt_tokens": 1, "completion_tokens": 1}))
    runtime.adapter = lambda _remaining: adapter
    return ledger, state, runtime, candidate, adapter


def failed(ledger, candidate, now=1000):
    ledger.cooldown(candidate, "upstream_failure", now=now)


def test_due_selection_waits_for_cooldown_and_success_readds():
    ledger, state, runtime, candidate, adapter = fixture()
    try:
        failed(ledger, candidate, now=1000)
        health = ledger.availability("a")
        assert health["state"] == "degraded"
        assert health["next_probe_at"] > 1000
        assert ledger.routes_due_for_probe(now=1000) == []
        due_at = health["next_probe_at"] + 1
        assert [item.route_id for item in ledger.routes_due_for_probe(now=due_at)] == ["a"]
        result = execute_probe(runtime, candidate, ProbeConfig(enabled=True), now=due_at)
        assert result["ok"] is True and result["state"] == "healthy"
        assert result["recovered"] is True
        assert adapter.calls[0][0] == "sc.a"
        payload = adapter.calls[0][1]
        assert payload["max_tokens"] == 1 and payload["stream"] is False
        assert ledger.availability("a")["recovered_at"] == due_at
        assert ledger.db.execute("SELECT COUNT(*) FROM cooldowns").fetchone()[0] == 0
        rows = ledger.db.execute("SELECT ok, error_class FROM probe_results").fetchall()
        assert [(row["ok"], row["error_class"]) for row in rows] == [(1, None)]
    finally:
        state.close()
        ledger.close()


def test_failed_probes_disable_route_and_later_success_readds_it():
    ledger, state, runtime, candidate, adapter = fixture(
        ProviderError("down", error_class="upstream_failure"))
    try:
        failed(ledger, candidate, now=1000)
        due_at = ledger.availability("a")["next_probe_at"] + 1
        first = execute_probe(runtime, candidate, ProbeConfig(enabled=True, disable_after=3),
                              now=due_at)
        assert first["ok"] is False and first["state"] == "degraded"
        due_at = ledger.availability("a")["next_probe_at"] + 1
        second = execute_probe(runtime, candidate,
                               ProbeConfig(enabled=True, disable_after=3), now=due_at)
        assert second["ok"] is False and second["state"] == "disabled"
        assert "a" in ledger.disabled_route_ids()
        # A later failure with a higher threshold cannot re-add a disabled route.
        due_at = ledger.availability("a")["next_probe_at"] + 1
        still = execute_probe(runtime, candidate,
                              ProbeConfig(enabled=True, disable_after=99), now=due_at)
        assert still["ok"] is False and still["state"] == "disabled"
        assert runner_excludes(ledger, state, runtime) is True
        # Not due until the extended cooldown expires.
        assert ledger.routes_due_for_probe(now=due_at) == []
        due_at = ledger.availability("a")["next_probe_at"] + 1
        assert [item.route_id for item in ledger.routes_due_for_probe(now=due_at)] == ["a"]
        # Recovery probe succeeds and the route returns to the active chain.
        runtime.adapter = lambda _remaining: Adapter(ProviderCompletion(
            {"role": "assistant", "content": "ok"}, "stop"))
        third = execute_probe(runtime, candidate, ProbeConfig(enabled=True, disable_after=3),
                              now=due_at)
        assert third["ok"] is True and third["state"] == "healthy"
        assert ledger.disabled_route_ids() == frozenset()
        assert runner_excludes(ledger, state, runtime) is False
        assert ledger.db.execute("SELECT COUNT(*) FROM probe_results").fetchone()[0] == 4
    finally:
        state.close()
        ledger.close()


def runner_excludes(ledger, state, runtime):
    from newapi_runtime import prepare
    prepared = prepare({"model": "auto-chat",
                        "messages": [{"role": "user", "content": "hi"}]})
    return all(item.route.route_id != "a" for item in runtime.ranked(prepared))


def test_paid_and_limited_routes_respect_probe_policy():
    ledger = QuotaLedger()
    paid = route("paid", alias="sc.paid", quota_type="paid", channel_id=2)
    limited = route("limited", alias="sc.limited", quota_type="rate_limited",
                    channel_id=3, limits={"rpm": 100})
    unlimited = route("unlimited", alias="sc.unlimited", quota_type="unlimited",
                      channel_id=4, limits={})
    for candidate in (paid, limited, unlimited):
        ledger.configure(candidate)
        failed(ledger, candidate, now=1000)
    due_at = 2000
    all_due = {item.route_id for item in ledger.routes_due_for_probe(now=due_at)}
    assert all_due == {"limited", "unlimited"}
    unlimited_only = {item.route_id for item in ledger.routes_due_for_probe(
        now=due_at, include_limited=False)}
    assert unlimited_only == {"unlimited"}
    ledger.close()


def test_probe_cycle_reenables_only_sidecar_channels_and_runs_probe():
    ledger, state, runtime, candidate, adapter = fixture()
    candidate = replace(candidate, channel_id=7)
    ledger.configure(candidate)
    failed(ledger, candidate, now=1000)
    channels = [
        {"id": 7, "name": "sidecar:router-a", "status": 3},
        {"id": 8, "name": "sidecar:other-route", "status": 3},
        {"id": 9, "name": "manual-channel", "status": 3},
    ]

    class Admin:
        def __init__(self):
            self.status_calls = []

        def channels(self):
            return list(channels)

        def enable_channel(self, channel_id):
            self.status_calls.append((channel_id, 1))
            return {"id": channel_id, "status": 1}

    admin = Admin()
    preview = recheck_sidecar_channels(admin, [candidate], apply=False)
    assert admin.status_calls == []
    assert preview["channels"][0]["eligible"] is True and preview["reenabled"] == []
    config = ProbeConfig(enabled=True, reenable_channels=True)
    due_at = ledger.availability("a")["next_probe_at"] + 1
    result = run_probe_cycle(runtime, config, admin=admin, now=due_at)
    assert admin.status_calls == [(7, 1)]
    assert result["channels"]["reenabled"] == [7]
    assert result["probed"] == 1 and result["recovered"] == 1
    state.close()
    ledger.close()


def test_probe_config_defaults_off_and_validates_environment():
    config = probe_config_from_env({})
    assert config.enabled is False and config.chain_refresh is False
    assert config.max_tokens == 1 and config.include_limited is True
    assert config.reenable_channels is False
    configured = probe_config_from_env({
        "SIDECAR_PROBE_ENABLED": "true",
        "SIDECAR_PROBE_INCLUDE_LIMITED": "0",
        "SIDECAR_PROBE_MAX_TOKENS": "2",
        "SIDECAR_PROBE_DISABLE_AFTER": "4",
    })
    assert configured.enabled is True and configured.include_limited is False
    assert configured.max_tokens == 2 and configured.disable_after == 4
    with pytest.raises(ValueError):
        probe_config_from_env({"SIDECAR_PROBE_ENABLED": "maybe"})
    with pytest.raises(ValueError):
        ProbeConfig(max_tokens=99)
    with pytest.raises(ValueError):
        MaintenanceWorker(None, ProbeConfig())


def test_maintenance_worker_refreshes_chain_snapshot_and_stops():
    ledger, state, runtime, candidate, adapter = fixture()
    worker = MaintenanceWorker(runtime, ProbeConfig(chain_refresh=True,
                                                    interval_seconds=60,
                                                    chain_interval_seconds=60))
    try:
        worker.start()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if ledger.chain_snapshots()["chains"]:
                break
            time.sleep(0.02)
        assert "coding-elite" in ledger.chain_snapshots()["chains"]
    finally:
        worker.stop()
        assert not worker._thread.is_alive()
        state.close()
        ledger.close()


def test_paid_route_is_never_probed_directly():
    ledger, state, runtime, candidate, adapter = fixture()
    paid = replace(candidate, route_id="paid", alias="sc.paid", quota_type="paid",
                   channel_id=3)
    with pytest.raises(ValueError, match="paid"):
        execute_probe(runtime, paid, ProbeConfig(enabled=True))
    state.close()
    ledger.close()
