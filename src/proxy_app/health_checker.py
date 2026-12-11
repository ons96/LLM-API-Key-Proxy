import asyncio
import logging
import os
import re
import time
from typing import Dict, Any, List
import litellm

logger = logging.getLogger(__name__)

# Dead g4f backends return 'Model not found' 500s on chat pings and
# destabilize the process at startup. Env-overridable comma list.
SKIP_DEFAULT = "g4f,g4f_ollama,g4f_nvidia,g4f_groq,g4f_pollinations"
_SECRET_IN_ERROR = re.compile(
    r"(?i)(api[_ -]?key|token|bearer)[=: ]+[A-Za-z0-9_./+=:-]+"
)

# #1449: a provider used to be judged on one model, so a provider whose entire
# catalog 404'd still reported OK. Probe a few models (bounded for the 512M
# unit) and report the aggregate.
HEALTH_PROBE_MODELS_DEFAULT = 3
MAX_PROBE_MODELS = 5

_AUTH_CODES = (401, 403)
_RATE_CODES = (429,)

# States exposed additively alongside the legacy "status" key.
STATE_HEALTHY = "healthy"
STATE_ALL_MODELS_FAILING = "all_models_failing"
STATE_AUTH_FAILING = "auth_failing"
STATE_RATE_LIMITED = "rate_limited"
STATE_UNREACHABLE = "unreachable"
STATE_SKIPPED = "skipped"


def _safe_error(error: object) -> str:
    """Prevent provider credentials from being copied into gateway logs."""
    return _SECRET_IN_ERROR.sub(r"\1=[REDACTED]", str(error))


def _dead_candidate(provider: str, model: str) -> bool:
    """True when router_core's dead-providers list blocks this pair.

    Lazy import + fail-open: a probe must never crash (or silently stop)
    because the blocklist file or router import is unavailable.
    """
    try:
        from proxy_app.router_core import _is_dead_candidate

        return bool(_is_dead_candidate(provider, model))
    except Exception:
        return False


def _status_code_of(error: object) -> int | None:
    """Best-effort HTTP status for any adapter error shape."""
    code = getattr(error, "status_code", None)
    if code is None:
        code = getattr(getattr(error, "response", None), "status_code", None)
    if isinstance(code, int):
        return code
    match = re.search(r"\b(4\d\d|5\d\d)\b", str(error))
    return int(match.group(1)) if match else None


class HealthChecker:
    """
    Background service to periodically check provider health.
    """

    def __init__(self, router_integration: Any, interval_seconds: int = 300) -> None:
        self.router_integration = router_integration
        self.interval_seconds = interval_seconds
        self.is_running = False
        self.provider_status: Dict[str, Dict[str, Any]] = {}

    async def start(self):
        """Start the background health check loop."""
        self.is_running = True
        asyncio.create_task(self._health_check_loop())
        logger.info(f"Health checker started (interval: {self.interval_seconds}s)")

    async def stop(self):
        """Stop the background loop."""
        self.is_running = False
        logger.info("Health checker stopped")

    async def _health_check_loop(self) -> None:
        """Main loop for health checks."""
        while self.is_running:
            try:
                await self._check_all_providers()
            except Exception as e:
                logger.error(f"Error in health check loop: {_safe_error(e)}")

            await asyncio.sleep(self.interval_seconds)

    async def _check_all_providers(self) -> None:
        """Ping all configured providers in parallel."""
        # Get active adapters/providers from integration
        adapters = self.router_integration.adapters
        skip = {
            s.strip()
            for s in os.environ.get("HEALTH_CHECK_SKIP", SKIP_DEFAULT).split(",")
            if s.strip()
        }
        if skip:
            logger.info(f"Health checks skipping {len(skip)} providers: {sorted(skip)}")

        probe_limit = self._probe_model_limit()

        async def check_single_provider(
            provider_name: str, adapter
        ) -> tuple[str, Dict[str, Any]]:
            """Check a single provider and return status."""
            try:
                models = await adapter.list_models()
                # Never probe models already confirmed dead: they only
                # produce guaranteed-failure rows (and penalty noise).
                live_models = [
                    m for m in models if not _dead_candidate(provider_name, m)
                ]
                if not live_models:
                    return provider_name, {
                        "status": "skipped",
                        "state": STATE_SKIPPED,
                        "reason": "all_models_dead",
                    }

                # Bounded: never probe a whole catalog inside the health loop.
                test_models = list(live_models[:probe_limit])
                probes = [
                    await self._probe_model(provider_name, model)
                    for model in test_models
                ]
                serving = [p for p in probes if p["ok"]]

                if serving:
                    state = STATE_HEALTHY
                    latency = min(p["latency_ms"] for p in serving)
                else:
                    state = self._failure_state(probes)
                    latency = None
                    logger.warning(
                        f"Health check {state} for {provider_name}: "
                        + ", ".join(
                            f"{p['model']} ({p['error'] or 'failed'})" for p in probes
                        )
                    )

                status = {
                    # Legacy key kept for existing consumers: only a provider
                    # with at least one serving model is "healthy".
                    "status": "healthy" if state == STATE_HEALTHY else "unhealthy",
                    "state": state,
                    "avg_latency_ms": latency,
                    "last_check": time.time(),
                    "model_used": test_models[0],
                    "models_probed": len(probes),
                    "models_ok": len(serving),
                    "probes": probes,
                }

                return provider_name, status

            except Exception as e:
                logger.warning(
                    f"Health check error for {provider_name}: {_safe_error(e)}"
                )
                return provider_name, {
                    "status": "error",
                    "state": STATE_UNREACHABLE,
                    "error": _safe_error(e),
                    "last_check": time.time(),
                }

        # Run all health checks in parallel
        tasks = [
            check_single_provider(name, adapter)
            for name, adapter in adapters.items()
            if name not in skip
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Update status for all providers
        for result in results:
            if isinstance(result, BaseException):
                logger.error(f"Health check task failed: {_safe_error(result)}")
                continue

            if not isinstance(result, tuple):
                logger.error(
                    f"Health check task returned unexpected type: {type(result)}"
                )
                continue

            provider_name, status = result
            self.provider_status[provider_name] = status

            # Persist to telemetry so router scoring + restart survival see
            # real health state. Maps "healthy" -> True, everything else
            # (unhealthy/error/skipped) -> False with the ping latency when
            # available.
            try:
                from rotator_library.telemetry import get_telemetry_manager

                is_healthy = status.get("status") == "healthy"
                latency = status.get("avg_latency_ms")
                get_telemetry_manager().update_provider_health(
                    provider=provider_name,
                    model=status.get("model_used"),
                    is_healthy=is_healthy,
                    failure_rate=0.0 if is_healthy else 1.0,
                )
                if latency is not None:
                    _ = latency  # available for future latency-aware scoring
            except Exception as e:
                logger.debug(f"Could not persist health for {provider_name}: {e}")

    @staticmethod
    def _probe_model_limit() -> int:
        """How many models to probe per provider (bounded for the 512M unit)."""
        try:
            limit = int(
                os.environ.get("HEALTH_PROBE_MODELS", HEALTH_PROBE_MODELS_DEFAULT)
            )
        except (TypeError, ValueError):
            limit = HEALTH_PROBE_MODELS_DEFAULT
        return max(1, min(limit, MAX_PROBE_MODELS))

    @staticmethod
    def _failure_state(probes: List[Dict[str, Any]]) -> str:
        """Name why every probed model failed, without bare "unhealthy"."""
        codes = [p.get("http_status") for p in probes]
        if probes and all(code in _AUTH_CODES for code in codes):
            return STATE_AUTH_FAILING
        if probes and all(code in _RATE_CODES for code in codes):
            return STATE_RATE_LIMITED
        return STATE_ALL_MODELS_FAILING

    async def _probe_model(self, provider: str, model: str) -> Dict[str, Any]:
        """Send one minimal request and record what happened."""
        started = time.time()
        request = {
            "model": f"{provider}/{model}",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 16,
            # Label probes so telemetry can tell them apart from real
            # traffic (caller=health_check); penalties skip them too.
            "stream": False,
            "metadata": {"caller": "health_check"},
        }

        adapter = self.router_integration.adapters.get(provider)
        if not adapter:
            return {
                "model": model,
                "ok": False,
                "http_status": None,
                "error": "no adapter",
                "latency_ms": (time.time() - started) * 1000,
            }

        try:
            await adapter.chat_completions(request)
            return {
                "model": model,
                "ok": True,
                "http_status": 200,
                "error": None,
                "latency_ms": (time.time() - started) * 1000,
            }
        except Exception as e:
            code = _status_code_of(e)
            logger.debug(f"Ping failed for {provider}/{model}: {_safe_error(e)}")
            return {
                "model": model,
                "ok": False,
                "http_status": code,
                "error": _safe_error(e)[:200],
                "latency_ms": (time.time() - started) * 1000,
            }

    async def _ping_provider(self, provider: str, model: str) -> bool:
        """Single-model ping kept for callers that only need a boolean."""
        return (await self._probe_model(provider, model))["ok"]

    def get_stats(self) -> Dict[str, Any]:
        """Return current health stats."""
        return self.provider_status
