"""In-process health probes, recovery re-add and chain snapshots.

No extra service is added: when enabled, ``newapi_server.serve()`` starts one
small daemon thread that (a) sends a tiny free-route probe to degraded or
disabled routes after their cooldown expires and (b) refreshes the per-alias
chain snapshot. Real client traffic remains the primary probe and recovery
path; background probes only finish recovery for routes that get no traffic.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import math
import threading
import time

from model_groups import ALIAS_GROUPS
from newapi_runtime import Runtime, usable_completion
from provider_adapter import ProviderError, ProviderRequest, _normalize_adapter_exception
from quota_ledger import PROBE_DISABLE_AFTER, QuotaLedger, Route, nonnegative, token_count
from route_policy import Weights, Work, rank_routes


LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProbeConfig:
    """Owner-controlled settings; every feature is off unless enabled."""

    enabled: bool = False
    chain_refresh: bool = False
    interval_seconds: float = 60.0
    chain_interval_seconds: float = 1800.0
    max_tokens: int = 1
    timeout_seconds: float = 10.0
    include_limited: bool = True
    disable_after: int = PROBE_DISABLE_AFTER
    reenable_channels: bool = False
    max_routes_per_cycle: int = 32

    def __post_init__(self) -> None:
        for name in ("enabled", "chain_refresh", "include_limited", "reenable_channels"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(name + " must be a boolean")
        for name in ("interval_seconds", "chain_interval_seconds", "timeout_seconds"):
            nonnegative(getattr(self, name), name)
        if not 1 <= self.interval_seconds <= 86400:
            raise ValueError("interval_seconds must be between 1 and 86400")
        if not 1 <= self.chain_interval_seconds <= 604800:
            raise ValueError("chain_interval_seconds must be between 1 and 604800")
        if not 1 <= self.timeout_seconds <= 60:
            raise ValueError("timeout_seconds must be between 1 and 60")
        object.__setattr__(self, "max_tokens", _bounded_int(self.max_tokens, "max_tokens", 1, 32))
        object.__setattr__(self, "disable_after",
                           _bounded_int(self.disable_after, "disable_after", 1, 100))
        object.__setattr__(self, "max_routes_per_cycle",
                           _bounded_int(self.max_routes_per_cycle,
                                        "max_routes_per_cycle", 1, 1024))


def _bounded_int(value: object, name: str, low: int, high: int) -> int:
    number = token_count(value, name)
    if not low <= number <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return number


def _env_flag(environ, name: str, default: bool) -> bool:
    value = str(environ.get(name, "1" if default else "0")).strip().lower()
    if value not in {"0", "1", "false", "true"}:
        raise ValueError("invalid boolean environment setting: " + name)
    return value in {"1", "true"}


def probe_config_from_env(environ) -> ProbeConfig:
    """Read optional maintenance settings; bad values fail startup closed."""
    return ProbeConfig(
        enabled=_env_flag(environ, "SIDECAR_PROBE_ENABLED", False),
        chain_refresh=_env_flag(environ, "SIDECAR_CHAIN_REFRESH_ENABLED", False),
        interval_seconds=float(environ.get("SIDECAR_MAINTENANCE_INTERVAL_SECONDS", "60")),
        chain_interval_seconds=float(environ.get("SIDECAR_CHAIN_REFRESH_SECONDS", "1800")),
        max_tokens=int(environ.get("SIDECAR_PROBE_MAX_TOKENS", "1")),
        timeout_seconds=float(environ.get("SIDECAR_PROBE_TIMEOUT_SECONDS", "10")),
        include_limited=_env_flag(environ, "SIDECAR_PROBE_INCLUDE_LIMITED", True),
        disable_after=int(environ.get("SIDECAR_PROBE_DISABLE_AFTER", str(PROBE_DISABLE_AFTER))),
        reenable_channels=_env_flag(environ, "SIDECAR_PROBE_REENABLE_CHANNELS", False),
        max_routes_per_cycle=int(environ.get("SIDECAR_PROBE_MAX_ROUTES", "32")),
    )


def probe_request(route: Route, max_tokens: int) -> ProviderRequest:
    """Build the smallest useful chat request for one route alias."""
    return ProviderRequest.from_payload({
        "model": route.alias,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": max_tokens,
        "stream": False,
    })


def execute_probe(runtime: Runtime, route: Route, config: ProbeConfig,
                  *, now: float | None = None) -> dict:
    """Send one probe through the audited relay and record the result."""
    if route.free_class == "paid":
        raise ValueError("paid routes are never probed")
    started = time.monotonic()
    ok = False
    error_class = None
    try:
        adapter = runtime.adapter(min(config.timeout_seconds, runtime.timeout))
        completion = adapter.complete(runtime.deployment(route),
                                      probe_request(route, config.max_tokens))
        if not usable_completion(completion):
            raise ProviderError("probe returned no usable output", error_class="invalid_response")
        ok = True
    except Exception as exc:
        failure = exc if isinstance(exc, ProviderError) else _normalize_adapter_exception(exc)
        error_class = failure.error_class
    latency_ms = (time.monotonic() - started) * 1000
    state = runtime.ledger.record_probe(
        route, ok, error_class=error_class, latency_ms=latency_ms,
        disable_after=config.disable_after, now=now)
    return {"route_id": route.route_id, "ok": ok, "error_class": error_class,
            "latency_ms": round(latency_ms, 1), "state": state["state"],
            "recovered": bool(ok), "next_probe_at": state["next_probe_at"]}


def recheck_sidecar_channels(admin, routes: list[Route], *, apply: bool = False) -> dict:
    """Report sidecar-owned channels and optionally re-enable auto-disabled ones."""
    if not isinstance(apply, bool):
        raise ValueError("apply must be a boolean")
    channels = admin.channels()
    by_id = {row.get("id"): row for row in channels if isinstance(row, dict)}
    rows = []
    reenabled = []
    for route in routes:
        channel = by_id.get(route.channel_id)
        if not isinstance(channel, dict):
            rows.append({"route_id": route.route_id, "channel_id": route.channel_id,
                         "found": False, "eligible": False})
            continue
        name = str(channel.get("name", ""))
        status = channel.get("status")
        eligible = name.startswith("sidecar:") and status == 3
        rows.append({"route_id": route.route_id, "channel_id": route.channel_id,
                     "name": name, "status": status, "found": True, "eligible": eligible})
        if apply and eligible:
            admin.enable_channel(route.channel_id)
            reenabled.append(route.channel_id)
    return {"apply": apply, "channels": rows, "reenabled": reenabled}


def run_probe_cycle(runtime: Runtime, config: ProbeConfig, *,
                    admin=None, now: float | None = None) -> dict:
    """Probe due routes once; optional first step re-enables sidecar channels."""
    due = runtime.ledger.routes_due_for_probe(
        now=now, include_limited=config.include_limited)
    due = due[:config.max_routes_per_cycle]
    channel_result = None
    if admin is not None and config.reenable_channels and due:
        channel_result = recheck_sidecar_channels(admin, due, apply=True)
    results = [execute_probe(runtime, route, config, now=now) for route in due]
    return {"probed": len(results),
            "recovered": sum(1 for item in results if item["ok"]),
            "failed": sum(1 for item in results if not item["ok"]),
            "results": results,
            "channels": channel_result}


def chain_snapshot(ledger: QuotaLedger, *, weights: Weights = Weights(),
                   aliases: list[str] | None = None, now: float | None = None) -> dict:
    """Compute the current per-alias fallback chain order without dispatching.

    The same ``rank_routes`` policy used by requests orders each alias, with
    hard floors, cooldowns, disabled routes and intelligence penalties applied.
    """
    current = time.time() if now is None else nonnegative(now, "now")
    routes = ledger.routes()
    availability = ledger.availability_map()
    disabled = ledger.disabled_route_ids()
    names = sorted(ALIAS_GROUPS) if aliases is None else aliases
    unknown = [name for name in names if name not in ALIAS_GROUPS]
    if unknown:
        raise ValueError("unknown alias in chain snapshot: " + ", ".join(sorted(unknown)))
    chains = {}
    for alias in names:
        group = ALIAS_GROUPS[alias]
        work = Work(group.profile, group.step, 1000, 1000,
                    min_intelligence=group.intelligence_floor,
                    intelligence_weight=group.intelligence_weight,
                    tier=group.tier)
        ranked = rank_routes(routes, work, ledger, free_only=True, weights=weights,
                             explore=False, include_infeasible=True,
                             disabled_ids=disabled)
        entries = []
        for item in ranked:
            health = availability.get(item.route.route_id, {})
            state = health.get("state", "healthy")
            entries.append({
                "route_id": item.route.route_id,
                "alias": item.route.alias,
                "provider_id": item.route.provider_id,
                "model_id": item.route.model_id,
                "free_class": item.route.free_class,
                "intelligence": item.intelligence,
                "intelligence_penalty": round(item.intelligence_penalty, 6),
                "score": None if not math.isfinite(item.score) else round(item.score, 6),
                "reason": item.reason,
                "available": math.isfinite(item.score) and state != "disabled",
                "availability": state,
            })
        chains[alias] = {
            "profile": group.profile,
            "step": group.step,
            "tier": group.tier,
            "intelligence_floor": group.intelligence_floor,
            "intelligence_weight": group.intelligence_weight,
            "order": [entry["route_id"] for entry in entries if entry["available"]],
            "entries": entries,
        }
    return {
        "generated_at": datetime.fromtimestamp(current, timezone.utc)
        .strftime("%Y-%m-%dT%H:%M:%SZ"),
        "aliases": len(names),
        "chains": chains,
    }


def refresh_chain_snapshots(ledger: QuotaLedger, *,
                            weights: Weights = Weights(),
                            now: float | None = None) -> dict:
    """Recompute and persist every alias chain snapshot."""
    snapshot = chain_snapshot(ledger, weights=weights, now=now)
    ledger.save_chain_snapshots(snapshot["chains"], now=now)
    return {"generated_at": snapshot["generated_at"], "aliases": snapshot["aliases"],
            "updated_at": time.time() if now is None else now}


class MaintenanceWorker:
    """One daemon thread for optional probes and chain refresh inside the sidecar."""

    def __init__(self, runtime: Runtime, config: ProbeConfig, *,
                 admin=None, weights: Weights = Weights()) -> None:
        if not config.enabled and not config.chain_refresh:
            raise ValueError("maintenance worker requires probe or chain refresh enabled")
        self.runtime, self.config = runtime, config
        self.admin, self.weights = admin, weights
        self._last: dict = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="sidecar-maintenance",
                                        daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10)
        if self._thread.is_alive():
            LOG.warning("maintenance worker did not stop before shutdown deadline")

    @property
    def last_cycle(self) -> dict:
        return dict(self._last)

    def _run(self) -> None:
        next_probe = 0.0
        next_chain = 0.0
        while not self._stop.is_set():
            mono = time.monotonic()
            if self.config.enabled and mono >= next_probe:
                try:
                    self._last = run_probe_cycle(
                        self.runtime, self.config,
                        admin=self.admin if self.config.reenable_channels else None)
                    if self._last["probed"]:
                        LOG.warning("probe cycle: probed=%s recovered=%s failed=%s",
                                    self._last["probed"], self._last["recovered"],
                                    self._last["failed"])
                except Exception:
                    LOG.warning("probe cycle failed without provider details")
                next_probe = mono + self.config.interval_seconds
            if (self.config.chain_refresh or self.config.enabled) and mono >= next_chain:
                try:
                    refresh_chain_snapshots(self.runtime.ledger, weights=self.weights)
                except Exception:
                    LOG.warning("chain snapshot refresh failed")
                next_chain = mono + self.config.chain_interval_seconds
            intervals = []
            if self.config.enabled:
                intervals.append(self.config.interval_seconds)
            if self.config.chain_refresh or self.config.enabled:
                intervals.append(self.config.chain_interval_seconds)
            self._stop.wait(min(intervals) if intervals else 5.0)
