"""Operator intelligence/health/chains helpers and HTTP control surfaces."""

from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path
import json
import threading

import pytest

from model_groups import load_snapshot
from newapi_catalog import AdminClient, CatalogError
from newapi_operator import chains_command, health_preview, intelligence_command, resolve_intelligence_rows
from newapi_runtime import Runtime
from newapi_server import Server
from quota_ledger import QuotaLedger, Route
from router_state import RouterState

SNAPSHOT = Path(__file__).resolve().parents[1] / "config" / "model_intelligence.json"


def route(route_id="a", **changes):
    base = Route(route_id, "local-provider", "qwen3-coder-next:free", "opaque-key",
                 "sc." + route_id, 1, quota_type="unlimited", input_price=0,
                 output_price=0, context_window=262144, output_limit=32768,
                 tool_call=True, stream=True, limits={}, latency_ms=2000)
    return base if not changes else Route(**{**base.__dict__, **changes})


@contextmanager
def running(server):
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def call(server, path, *, method="GET"):
    connection = HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
    try:
        connection.request(method, path, headers={"Authorization": "Bearer test-client"})
        response = connection.getresponse()
        body = response.read().decode()
        return response.status, json.loads(body)
    finally:
        connection.close()


def test_operator_intelligence_preview_apply_and_overrides():
    ledger = QuotaLedger()
    try:
        first = route("a")
        second = route("b", model_id="openai/gpt-oss-120b", channel_id=2)
        ledger.configure(first)
        ledger.configure(second)
        scores = load_snapshot(SNAPSHOT)
        rows = resolve_intelligence_rows([first, second], scores, {"openai/gpt-oss-120b": 0.66})
        assert rows[0]["source"] == "rankings"
        assert rows[0]["intelligence"] == pytest.approx(0.6287)
        assert rows[1] == {"route_id": "b", "model_id": "openai/gpt-oss-120b",
                           "intelligence": 0.66, "source": "override"}

        preview = intelligence_command(ledger, scores, {"openai/gpt-oss-120b": 0.66})
        assert preview["apply"] is False and preview["matched"] == 2
        assert preview["routes"][0]["current"] is None
        assert ledger.intelligence_map() == {}
        assert "elite:0.55:w3" in preview["alias_tiers"]

        applied = intelligence_command(ledger, scores, {"openai/gpt-oss-120b": 0.66},
                                       apply=True)
        assert applied["apply"] is True
        assert ledger.route_intelligence("a") == pytest.approx(0.6287)
        assert ledger.route_intelligence("b") == pytest.approx(0.66)
        assert ledger.intelligence_map()["b"]["source"] == "override"
        metadata = json.loads(ledger.db.execute(
            "SELECT metadata FROM routes WHERE route_id='a'").fetchone()[0])
        assert "intelligence" not in metadata
    finally:
        ledger.close()


def test_operator_chains_refresh_and_health_preview():
    ledger = QuotaLedger()
    try:
        candidate = route("a")
        ledger.configure(candidate)
        ledger.set_route_intelligence("a", 0.7)
        preview = chains_command(ledger)
        assert preview["apply"] is False
        assert preview["chains"]["coding-elite"]["order"] == ["a"]
        assert ledger.chain_snapshots()["chains"] == {}
        refreshed = chains_command(ledger, refresh=True, now=4000)
        assert refreshed["apply"] is True
        assert ledger.chain_snapshots()["updated_at"] == 4000

        health = health_preview(ledger)
        assert health["routes"][0]["state"] == "healthy"
        assert health["routes"][0]["intelligence"] == pytest.approx(0.7)
        assert health["due"] == []
        ledger.cooldown(candidate, "timeout", now=1000)
        due_at = ledger.availability("a")["next_probe_at"] + 1
        preview_due = health_preview(ledger, now=due_at)
        assert preview_due["due"] == ["a"]
        assert preview_due["routes"][0]["state"] == "degraded"
    finally:
        ledger.close()


def test_admin_enable_channel_only_touches_sidecar_channels():
    client = AdminClient("http://127.0.0.1:8002/v1", "test-only-admin", 1)
    channel = {"id": 7, "name": "sidecar:router-a", "status": 3}
    calls = []

    def fake_call(method, path, payload=None):
        calls.append((method, path, payload))
        if method == "GET":
            return dict(channel)
        return None

    client.call = fake_call
    assert client.enable_channel(7) == {"id": 7, "status": 1}
    assert calls[-1] == ("PUT", "/api/channel/", {"id": 7, "status": 1})
    channel["name"] = "manual-channel"
    with pytest.raises(CatalogError):
        client.enable_channel(7)
    with pytest.raises(ValueError):
        client.enable_channel(0)


def test_server_control_endpoints_expose_tiers_chains_and_routes():
    ledger, state = QuotaLedger(), RouterState()
    runtime = Runtime(ledger, state, "http://127.0.0.1:8002/v1", "test-relay",
                      explore=False)
    candidate = route("local")
    ledger.configure(candidate)
    ledger.set_route_intelligence("local", 0.7)
    try:
        with running(Server(("127.0.0.1", 0), runtime, "test-client")) as server:
            status, listing = call(server, "/v1/model/list")
            assert status == 200
            assert "intelligence floor 0.55" in listing["descriptions"]["coding-elite"]
            assert "intelligence floor" not in listing["descriptions"]["auto-chat"]

            status, chains = call(server, "/v1/router/chains")
            assert status == 200 and chains["aliases"] == 22
            assert chains["chains"]["coding-elite"]["order"] == ["local"]

            status, routes = call(server, "/v1/router/routes?days=7")
            assert status == 200
            row = routes["routes"][0]
            assert row["route_id"] == "local" and row["intelligence"] == 0.7
            assert row["availability"]["state"] == "healthy"
            assert row["time_to_correct_s"] == 0 and row["avg_time_to_correct_s"] is None

            status, diagnostics = call(server, "/v1/router/diagnostics")
            assert status == 200
            assert diagnostics["availability"] == {"healthy": 1, "degraded": 0, "disabled": 0}
            assert diagnostics["intelligence"] == {"scored": 1, "unknown": 0}
            assert diagnostics["probes_24h"] == {"ok": 0, "failed": 0}
            assert diagnostics["chains"]["snapshots"] == 0
    finally:
        state.close()
        ledger.close()
