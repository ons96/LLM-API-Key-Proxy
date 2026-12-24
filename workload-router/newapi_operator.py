#!/usr/bin/env python3
"""Repeatable operator commands for the New-API sidecar.

Read-only by default. The two mutating paths (`catalog --apply-opencode`,
`priorities --apply`) require an explicit flag. Credentials come from the
environment of an operator-owned env file, never from argv.

    newapi_operator.py audit
    newapi_operator.py catalog --providers groq,cerebras --opencode-config PATH
    newapi_operator.py priorities --order route-a,route-b
    newapi_operator.py classify --provider-db PATH
    newapi_operator.py boot-check --opencode-config PATH --providers groq
    newapi_operator.py intelligence --rankings PATH --chat-rankings PATH
    newapi_operator.py health [--probe]
    newapi_operator.py chains [--refresh]
    newapi_operator.py recheck-channels [--apply]

See docs/operator-commands.md.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from health_probe import (ProbeConfig, chain_snapshot, recheck_sidecar_channels,
                          run_probe_cycle)
from model_groups import (ALIAS_GROUPS, intelligence_index, load_rankings,
                          load_snapshot, merge_rankings, resolve_score,
                          write_snapshot)
from newapi_catalog import (AdminClient, CatalogError, load_provider_metadata,
                            refresh_opencode, refresh_provider)
from newapi_runtime import Runtime
from newapi_server import channel_key_proof_from_command
from provider_classification import audit_routes, load_provider_classifications
from quota_ledger import QuotaLedger, Route
from router_state import RouterState

MAX_CONFIG_BYTES = 2 * 1024 * 1024


class OperatorError(RuntimeError):
    """A bounded, non-secret reason an operator command cannot proceed."""


def _require(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise OperatorError(name + " is not set")
    return value


def default_key_lookup(row: dict) -> str:
    """Resolve a provider key from the env var named in the metadata row."""
    if row.get("no_api_key_required"):
        return ""
    name = row.get("env_var")
    if not isinstance(name, str) or not name:
        raise OperatorError("provider has no key env var: " + str(row.get("name")))
    value = os.environ.get(name, "")
    if not value:
        raise OperatorError("provider key env var is not set: " + name)
    return value


def run_audit(admin, ledger, relay_key: str, relay_token_id: int) -> dict:
    """Startup-equivalent read-only audit; the same checks `serve()` performs."""
    routes = ledger.routes()
    if not routes:
        raise OperatorError("no configured strict routes")
    digest = admin.audit(routes)
    admin.audit_relay(relay_key, relay_token_id)
    return {
        "routes": len(routes),
        "channels": sorted({route.channel_id for route in routes}),
        "audit_digest": digest,
    }


def refresh_catalogs(ledger, metadata_rows: list[dict], key_lookup=default_key_lookup) -> dict:
    """Fetch provider catalogs into the ledger; never sends completions."""
    catalogs = {}
    for row in metadata_rows:
        catalogs[row["name"]] = refresh_provider(ledger, row, key_lookup(row))
    return {
        "providers": {name: len(rows) for name, rows in catalogs.items()},
        "catalogs": catalogs,
    }


def ordered_routes(ledger, order: list[str]):
    """Map an explicit route order onto the ledger's routes, validating it fully."""
    routes = {route.route_id: route for route in ledger.routes()}
    if len(set(order)) != len(order) or set(order) != set(routes):
        missing = sorted(set(routes) - set(order))
        extra = sorted(set(order) - set(routes))
        raise OperatorError(
            "order must list every route exactly once (missing=%s extra=%s)"
            % (missing, extra)
        )
    if not order:
        raise OperatorError("no configured strict routes")
    return [routes[route_id] for route_id in order]


def _priority_rows(ordered) -> list[dict]:
    total = len(ordered)
    return [
        {"route_id": route.route_id, "channel_id": route.channel_id, "priority": total - index}
        for index, route in enumerate(ordered)
    ]


def preview_priorities(ledger, order: list[str]) -> dict:
    """Show the priority change without touching New-API."""
    return {"apply": False, "order": _priority_rows(ordered_routes(ledger, order))}


def apply_priorities(admin, ledger, order: list[str]) -> dict:
    """Audit, then update channel priorities only."""
    ordered = ordered_routes(ledger, order)
    admin.set_priorities(ordered)
    return {"apply": True, "order": _priority_rows(ordered)}


def load_routes(path: Path) -> list[Route]:
    """Load explicit route definitions; applying them stays an operator choice."""
    try:
        if not path.is_file() or path.stat().st_size > MAX_CONFIG_BYTES:
            raise OperatorError("invalid route file path or size")
        raw = json.loads(path.read_text("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        raise OperatorError("route file is not readable JSON") from None
    rows = raw.get("routes") if isinstance(raw, dict) else raw
    if not isinstance(rows, list) or not rows:
        raise OperatorError("route file must contain a non-empty list")
    routes = []
    for row in rows:
        if not isinstance(row, dict):
            raise OperatorError("each route must be a JSON object")
        try:
            routes.append(Route(**row))
        except (TypeError, ValueError) as exc:
            raise OperatorError("invalid route definition: " + str(exc)) from None
    if len({route.route_id for route in routes}) != len(routes):
        raise OperatorError("route ids must be unique")
    return routes


def _route_rows(routes: list[Route]) -> list[dict]:
    return [{"route_id": route.route_id, "alias": route.alias,
             "channel_id": route.channel_id, "model_id": route.model_id,
             "free_class": route.free_class, "quota_type": route.quota_type}
            for route in routes]


def preview_routes(routes: list[Route]) -> dict:
    """Show what would be configured without writing the ledger."""
    return {"apply": False, "routes": _route_rows(routes)}


def apply_routes(ledger, routes: list[Route]) -> dict:
    """Write explicit routes into the ledger; never touches New-API."""
    for route in routes:
        ledger.configure(route)
    return {"apply": True, "routes": _route_rows(routes), "configured": len(routes)}


def classify_routes(ledger, provider_db: Path) -> dict:
    """Preview classification consistency against the existing provider DB."""
    routes = ledger.routes()
    if not routes:
        raise OperatorError("no configured strict routes")
    classifications = load_provider_classifications(provider_db)
    return {
        "apply": False,
        "providers_in_metadata": len(classifications),
        "routes": audit_routes(routes, classifications),
    }


def boot_check(path: Path, providers: list[str]) -> dict:
    """Validate an OpenCode configuration without writing to it."""
    target = path.expanduser()
    try:
        if not target.is_file() or target.stat().st_size > MAX_CONFIG_BYTES:
            raise OperatorError("invalid OpenCode configuration path or size")
        config = json.loads(target.read_text("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        raise OperatorError("OpenCode configuration is not readable JSON") from None
    if not isinstance(config, dict):
        raise OperatorError("OpenCode configuration must be a JSON object")
    registry = config.get("provider")
    if not isinstance(registry, dict):
        raise OperatorError("OpenCode provider map missing")
    counts = {}
    missing = []
    for name in providers:
        provider = registry.get(name)
        models = provider.get("models") if isinstance(provider, dict) else None
        if not isinstance(models, dict) or not models:
            missing.append(name)
            continue
        counts[name] = len(models)
    return {
        "ok": not missing,
        "provider_count": len(registry),
        "models": counts,
        "missing": missing,
    }


def load_score_sources(rankings: str = "", chat_rankings: str = "",
                       snapshot: str = "") -> dict[str, float]:
    """Merge optional ranking files and a snapshot; chat AA index wins last."""
    tables = []
    if rankings:
        tables.append(load_rankings(rankings))
    if snapshot:
        tables.append(load_snapshot(snapshot))
    if chat_rankings:
        tables.append(load_rankings(chat_rankings))
    if not tables:
        raise OperatorError("at least one intelligence source is required")
    return merge_rankings(*tables)


def load_score_overrides(path: str) -> dict[str, float]:
    """Read explicit {route_id|alias|model_id: score} overrides from JSON."""
    if not path:
        return {}
    try:
        target = Path(path)
        if not target.is_file() or target.stat().st_size > MAX_CONFIG_BYTES:
            raise OperatorError("score override file is missing or too large")
        raw = json.loads(target.read_text("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        raise OperatorError("score override file is not readable JSON") from None
    if not isinstance(raw, dict):
        raise OperatorError("score override file must be a JSON object")
    result = {}
    for key, value in raw.items():
        if (not isinstance(key, str) or not 0 < len(key) <= 512
                or isinstance(value, bool) or not isinstance(value, (int, float))
                or not 0 <= value <= 1):
            raise OperatorError("score overrides must map names to 0..1 numbers")
        result[key] = float(value)
    return result


def resolve_intelligence_rows(routes: list[Route], scores: dict[str, float],
                              overrides: dict[str, float] | None = None) -> list[dict]:
    """Resolve one 0-1 score per route: explicit override, then rankings."""
    index = intelligence_index(scores)
    explicit = overrides or {}
    rows = []
    for route in routes:
        score = None
        source = "missing"
        for key in (route.route_id, route.alias, route.model_id):
            if key in explicit:
                score, source = explicit[key], "override"
                break
        if score is None:
            matched = resolve_score(route.model_id, index)
            if matched is not None:
                score, source = matched, "rankings"
        rows.append({"route_id": route.route_id, "model_id": route.model_id,
                     "intelligence": None if score is None else round(score, 4),
                     "source": source})
    return rows


def intelligence_command(ledger: QuotaLedger, scores: dict[str, float],
                         overrides: dict[str, float] | None = None,
                         *, apply: bool = False) -> dict:
    """Preview or apply route intelligence scores without editing route metadata."""
    routes = ledger.routes()
    if not routes:
        raise OperatorError("no configured strict routes")
    current = ledger.intelligence_map()
    rows = resolve_intelligence_rows(routes, scores, overrides)
    for row in rows:
        known = current.get(row["route_id"])
        row["current"] = None if known is None else round(known["intelligence"], 4)
        if apply and row["source"] != "missing":
            ledger.set_route_intelligence(row["route_id"], row["intelligence"],
                                          source=row["source"])
    tiers = {}
    for group in ALIAS_GROUPS.values():
        if group.tier:
            key = f"{group.tier}:{group.intelligence_floor:.2f}:w{group.intelligence_weight}"
            tiers[key] = tiers.get(key, 0) + 1
    return {"apply": apply, "routes": rows,
            "matched": sum(1 for row in rows if row["source"] != "missing"),
            "alias_tiers": dict(sorted(tiers.items()))}


def chains_command(ledger: QuotaLedger, *, refresh: bool = False,
                   now: float | None = None) -> dict:
    """Preview the per-alias chain order; --refresh also saves the snapshot."""
    snapshot = chain_snapshot(ledger, now=now)
    if refresh:
        ledger.save_chain_snapshots(snapshot["chains"], now=now)
    return {"apply": refresh, **snapshot}


def health_preview(ledger: QuotaLedger, *, include_limited: bool = True,
                   now: float | None = None) -> dict:
    """Read-only health and probe-due summary for all routes."""
    due = ledger.routes_due_for_probe(now=now, include_limited=include_limited)
    due_ids = {route.route_id for route in due}
    availability = ledger.availability_map()
    intelligence = ledger.intelligence_map()
    rows = []
    for route in ledger.routes():
        health = availability.get(route.route_id, {})
        rows.append({
            "route_id": route.route_id, "alias": route.alias,
            "free_class": route.free_class,
            "state": health.get("state", "healthy"),
            "consecutive_failures": health.get("consecutive_failures", 0),
            "last_error": health.get("last_error"),
            "last_probe_at": health.get("last_probe_at"),
            "next_probe_at": health.get("next_probe_at"),
            "recovered_at": health.get("recovered_at"),
            "due_for_probe": route.route_id in due_ids,
            "intelligence": intelligence.get(route.route_id, {}).get("intelligence"),
        })
    return {"apply": False, "routes": rows, "due": [route.route_id for route in due]}


def health_probe_command(ledger: QuotaLedger, state: RouterState, *,
                         include_limited: bool = True, max_tokens: int = 1,
                         disable_after: int = 3, reenable_channels: bool = False) -> dict:
    """Send probes to due routes using environment relay credentials."""
    config = ProbeConfig(enabled=True, interval_seconds=60.0,
                         chain_interval_seconds=1800.0, max_tokens=max_tokens,
                         include_limited=include_limited,
                         disable_after=disable_after,
                         reenable_channels=reenable_channels)
    runtime = Runtime(ledger, state, _require("NEWAPI_BASE_URL"),
                      _require("NEWAPI_API_KEY"), free_only=True, explore=False)
    admin = _admin_from_env() if reenable_channels else None
    result = run_probe_cycle(runtime, config, admin=admin)
    return {"apply": True, **result}


def _admin_from_env():
    proof_command = os.environ.get("NEWAPI_CHANNEL_KEY_PROOF_COMMAND", "")
    key_proof = channel_key_proof_from_command(proof_command) if proof_command else None
    return AdminClient(
        _require("NEWAPI_BASE_URL"),
        _require("NEWAPI_ADMIN_TOKEN"),
        int(_require("NEWAPI_ADMIN_USER_ID")),
        key_proof=key_proof,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="New-API sidecar operator commands")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("audit", help="read-only startup-equivalent audit")

    routes = commands.add_parser("routes", help="preview or apply explicit route definitions")
    routes.add_argument("--file", required=True, help="JSON route definitions")
    routes.add_argument("--apply", action="store_true")

    catalog = commands.add_parser("catalog", help="refresh provider catalogs")
    catalog.add_argument("--providers", required=True, help="comma-separated provider names")
    catalog.add_argument("--provider-db", default=os.environ.get("NEWAPI_PROVIDER_DB", ""))
    catalog.add_argument("--opencode-config", default=os.environ.get("OPENCODE_CONFIG", ""))
    catalog.add_argument("--apply-opencode", action="store_true")

    priorities = commands.add_parser("priorities", help="preview or apply channel priorities")
    priorities.add_argument("--order", required=True, help="comma-separated route ids, best first")
    priorities.add_argument("--apply", action="store_true")

    classify = commands.add_parser("classify", help="preview provider-classification consistency")
    classify.add_argument("--provider-db", default=os.environ.get("NEWAPI_PROVIDER_DB", ""))

    boot = commands.add_parser("boot-check", help="validate an OpenCode configuration")
    boot.add_argument("--opencode-config", required=True)
    boot.add_argument("--providers", default="", help="comma-separated provider names")

    intelligence = commands.add_parser(
        "intelligence", help="preview or apply route intelligence scores")
    intelligence.add_argument("--rankings", default="", help="gateway coding rankings YAML")
    intelligence.add_argument("--chat-rankings", default="", help="gateway chat/AA rankings YAML")
    intelligence.add_argument("--snapshot", default="", help="intelligence snapshot JSON")
    intelligence.add_argument("--scores", default="", help="explicit score override JSON")
    intelligence.add_argument("--write-snapshot", default="",
                              help="write merged scores to this snapshot JSON")
    intelligence.add_argument("--apply", action="store_true")

    health = commands.add_parser("health", help="preview health or probe due routes once")
    health.add_argument("--probe", action="store_true",
                        help="send one tiny probe to each due route")
    health.add_argument("--include-limited", action=argparse.BooleanOptionalAction,
                        default=True, help="allow probing rate-limited free routes")
    health.add_argument("--max-tokens", type=int, default=1)
    health.add_argument("--disable-after", type=int, default=3)
    health.add_argument("--reenable-channels", action="store_true",
                        help="re-enable auto-disabled sidecar channels before probing")

    chains = commands.add_parser("chains", help="preview per-alias chain order")
    chains.add_argument("--refresh", action="store_true",
                        help="also save the chain snapshot to the ledger")

    recheck = commands.add_parser("recheck-channels",
                                  help="report or re-enable auto-disabled sidecar channels")
    recheck.add_argument("--apply", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.command == "audit":
            admin = _admin_from_env()
            ledger = QuotaLedger(Path(_require("SIDECAR_DB")))
            try:
                result = run_audit(admin, ledger, _require("NEWAPI_API_KEY"),
                                   int(_require("NEWAPI_RELAY_TOKEN_ID")))
            finally:
                ledger.close()
        elif args.command == "routes":
            definitions = load_routes(Path(args.file))
            if args.apply:
                ledger = QuotaLedger(Path(_require("SIDECAR_DB")))
                try:
                    result = apply_routes(ledger, definitions)
                finally:
                    ledger.close()
            else:
                result = preview_routes(definitions)
        elif args.command == "catalog":
            if not args.provider_db:
                raise OperatorError("--provider-db or NEWAPI_PROVIDER_DB is required")
            names = [name.strip() for name in args.providers.split(",") if name.strip()]
            if not names:
                raise OperatorError("at least one provider name is required")
            metadata = load_provider_metadata(Path(args.provider_db), names)
            ledger = QuotaLedger(Path(_require("SIDECAR_DB")))
            try:
                result = refresh_catalogs(ledger, metadata)
            finally:
                ledger.close()
            if args.opencode_config:
                result["opencode"] = refresh_opencode(
                    Path(args.opencode_config), result["catalogs"],
                    apply=args.apply_opencode,
                )
            result.pop("catalogs", None)
        elif args.command == "priorities":
            order = [name.strip() for name in args.order.split(",") if name.strip()]
            ledger = QuotaLedger(Path(_require("SIDECAR_DB")))
            try:
                if args.apply:
                    result = apply_priorities(_admin_from_env(), ledger, order)
                else:
                    result = preview_priorities(ledger, order)
            finally:
                ledger.close()
        elif args.command == "classify":
            if not args.provider_db:
                raise OperatorError("--provider-db or NEWAPI_PROVIDER_DB is required")
            ledger = QuotaLedger(Path(_require("SIDECAR_DB")))
            try:
                result = classify_routes(ledger, Path(args.provider_db))
            finally:
                ledger.close()
        elif args.command == "intelligence":
            overrides = load_score_overrides(args.scores)
            scores = {}
            if args.rankings or args.chat_rankings or args.snapshot:
                scores = load_score_sources(args.rankings, args.chat_rankings, args.snapshot)
            elif not overrides:
                raise OperatorError("provide rankings, snapshot or --scores")
            ledger = QuotaLedger(Path(_require("SIDECAR_DB")))
            try:
                result = intelligence_command(ledger, scores, overrides, apply=args.apply)
            finally:
                ledger.close()
            if args.write_snapshot:
                sources = [item for item in (args.rankings, args.snapshot, args.chat_rankings) if item]
                write_snapshot(args.write_snapshot, scores, sources)
                result["snapshot_written"] = args.write_snapshot
        elif args.command == "health":
            database = Path(_require("SIDECAR_DB"))
            ledger = QuotaLedger(database)
            try:
                if args.probe:
                    state = RouterState(database)
                    try:
                        result = health_probe_command(
                            ledger, state, include_limited=args.include_limited,
                            max_tokens=args.max_tokens, disable_after=args.disable_after,
                            reenable_channels=args.reenable_channels)
                    finally:
                        state.close()
                else:
                    result = health_preview(ledger, include_limited=args.include_limited)
            finally:
                ledger.close()
        elif args.command == "chains":
            ledger = QuotaLedger(Path(_require("SIDECAR_DB")))
            try:
                result = chains_command(ledger, refresh=args.refresh)
            finally:
                ledger.close()
        elif args.command == "recheck-channels":
            ledger = QuotaLedger(Path(_require("SIDECAR_DB")))
            try:
                routes = ledger.routes()
            finally:
                ledger.close()
            if not routes:
                raise OperatorError("no configured strict routes")
            result = recheck_sidecar_channels(_admin_from_env(), routes, apply=args.apply)
        else:
            names = [name.strip() for name in args.providers.split(",") if name.strip()]
            result = boot_check(Path(args.opencode_config), names)
    except (OperatorError, CatalogError, OSError, ValueError) as exc:
        print("operator command failed: " + str(exc), file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2, sort_keys=True))
    return 1 if args.command == "boot-check" and not result["ok"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
