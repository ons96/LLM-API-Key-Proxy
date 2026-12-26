"""
Core Router Module for Multi-Provider LLM Routing

Implements $0-only routing with virtual models, MoE support, and web-search augmentation.
Maintains OpenAI API compatibility throughout.
"""

import asyncio
import copy
import time
import json
import logging
import hashlib
import inspect
from typing import Dict, List, Optional, Any, AsyncGenerator, Union, Tuple
from dataclasses import dataclass, field
from enum import Enum
import yaml

from proxy_app.routing.yaml_cache import load_yaml_cached
from pathlib import Path
import os

import litellm
from fastapi import HTTPException
import httpx
from rotator_library.telemetry import get_telemetry_manager
from rotator_library.scoring_engine import get_scoring_engine
from .rate_limiter import REASON_RATE_LIMIT, REASON_USAGE_CAP

# Cached provider capability caps (context+rate-limit aware routing).
# Loaded once on first access; survives across requests.
_provider_caps: Optional[Dict[str, Any]] = None
_provider_caps_path = Path(__file__).resolve().parent.parent.parent / "config" / "provider_caps.yaml"


def _load_provider_caps() -> Dict[str, Any]:
    """Load per-provider caps. Returns empty dict on missing file."""
    global _provider_caps
    if _provider_caps is not None:
        return _provider_caps
    try:
        if _provider_caps_path.exists():
            with open(_provider_caps_path) as f:
                _provider_caps = yaml.safe_load(f) or {}
        else:
            _provider_caps = {}
    except Exception as exc:
        logger.warning(f"provider_caps.yaml load failed: {exc}")
        _provider_caps = {}
    return _provider_caps



# --- #813 fast-skip: cached dead_providers filter ---
_dead_providers_cache = None
_dead_providers_path = Path(__file__).resolve().parent.parent.parent / "config" / "dead_providers.yaml"

def _load_dead_providers():
    """Load blocked providers/models from the validated mapping policy."""
    global _dead_providers_cache
    if _dead_providers_cache is not None:
        return _dead_providers_cache
    # Test isolation: unit tests build their own mock router_models configs and
    # must not have the repo's real dead_providers.yaml blocklist applied to
    # them (a blocked provider name in a fixture gets silently dropped).
    if os.getenv("SKIP_REAL_DEAD_PROVIDERS", "false").lower() == "true":
        logger.info(
            "SKIP_REAL_DEAD_PROVIDERS=true - not loading config/dead_providers.yaml"
        )
        _dead_providers_cache = (set(), [], set(), [])
        return _dead_providers_cache
    try:
        if _dead_providers_path.exists():
            with open(_dead_providers_path) as f:
                cfg = yaml.safe_load(f) or {}
            blocked = {
                str(entry.get("provider", "")).strip().lower()
                for entry in cfg.get("blocked_providers", [])
                if isinstance(entry, dict) and entry.get("provider")
            }
            prefixes = [
                str(entry.get("prefix", "")).strip().lower()
                for entry in cfg.get("blocked_provider_prefixes", [])
                if isinstance(entry, dict) and entry.get("prefix")
            ]
            blocked_models = {
                (
                    str(entry.get("provider", "")).strip().lower(),
                    str(entry.get("model", "")).strip().lower(),
                )
                for entry in cfg.get("blocked_models", [])
                if isinstance(entry, dict)
                and entry.get("provider")
                and entry.get("model")
            }
            blocked_model_prefixes = [
                (
                    str(entry.get("provider", "")).strip().lower(),
                    str(entry.get("model_prefix", "")).strip().lower(),
                    {
                        str(model).strip().lower()
                        for model in entry.get("allow_models", [])
                    },
                )
                for entry in cfg.get("blocked_models", [])
                if isinstance(entry, dict)
                and entry.get("provider")
                and entry.get("model_prefix")
            ]
            _dead_providers_cache = (
                blocked,
                prefixes,
                blocked_models,
                blocked_model_prefixes,
            )
        else:
            _dead_providers_cache = (set(), [], set(), [])
    except Exception as exc:
        logger.warning(f"dead_providers.yaml load failed: {exc}")
        _dead_providers_cache = (set(), [], set(), [])
    return _dead_providers_cache

def _is_dead_candidate(provider: str, model: str) -> bool:
    """Check if provider/model is in dead_providers blocklist."""
    blocked, prefixes, blocked_models, blocked_model_prefixes = _load_dead_providers()
    provider = str(provider).strip().lower()
    model = str(model).strip().lower().rsplit("/", 1)[-1]
    if provider in blocked:
        return True
    for prefix in prefixes:
        if provider.startswith(prefix):
            return True
    if (provider, model) in blocked_models:
        return True
    for rule_provider, model_prefix, allow_models in blocked_model_prefixes:
        if provider == rule_provider and model.startswith(model_prefix):
            if model not in {allowed.rsplit("/", 1)[-1] for allowed in allow_models}:
                return True
    return False

logger = logging.getLogger(__name__)

from .litellm_fallback import build_litellm_fallback_kwargs  # noqa: E402


class ReservationDenied(HTTPException):
    """Local admission denial for one physical attempt (#374).

    Subclasses ``HTTPException`` so the outward 429 contract is unchanged, but
    callers that record provider health must re-raise it untouched: no
    upstream request was made, so the provider did not fail.
    """


class RequestDeadlineExceeded(HTTPException):
    """The absolute request deadline was reached (#384).

    Not a provider failure: callers must skip provider cooldown/health
    accounting and stop the request instead of trying more candidates.
    """


def _strip_cache_control(obj: Any) -> Any:
    """Recursively delete Anthropic `cache_control` keys from request payloads.

    opencode's Anthropic adapter stamps `cache_control:{type:ephemeral}` onto
    message blocks and tool_calls. OpenAI-compatible / Pydantic-strict downstreams
    reject this unknown nested field. Call this before dispatch to any
    non-Anthropic-native downstream (#346).
    """
    if isinstance(obj, dict):
        obj.pop("cache_control", None)
        for v in list(obj.values()):
            _strip_cache_control(v)
    elif isinstance(obj, list):
        for item in obj:
            _strip_cache_control(item)
    return obj


# Upper bound on an honored Retry-After hint. One long server hint must not
# park a candidate (or hold a request) for hours (#383).
MAX_RETRY_AFTER_S = int(os.environ.get("MAX_RETRY_AFTER_S", "300"))

# Output the caller did not cap, assumed when checking a daily token budget
# before dispatch (#375). Only used by the admission estimate.
DEFAULT_OUTPUT_TOKEN_ESTIMATE = int(
    os.environ.get("DEFAULT_OUTPUT_TOKEN_ESTIMATE", "512")
)


def _parse_retry_after(value: Any) -> Optional[int]:
    """Parse a Retry-After header value into whole seconds.

    Handles both RFC 7231 forms: delta-seconds (``"30"``) and HTTP-date
    (``"Wed, 21 Oct 2026 07:28:00 GMT"``). Returns ``None`` when the value is
    missing or unparseable so the caller can apply its own default; ``"0"``
    parses to 0 rather than being replaced by the default (#383). The result
    is clamped to ``[0, MAX_RETRY_AFTER_S]``.
    """
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None

    try:
        seconds = float(text)
    except ValueError:
        try:
            from datetime import timezone
            from email.utils import parsedate_to_datetime

            when = parsedate_to_datetime(text)
            if when is None:
                return None
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            seconds = when.timestamp() - time.time()
        except (TypeError, ValueError, OverflowError):
            return None

    if seconds != seconds:  # NaN
        return None
    return int(max(0.0, min(seconds, float(MAX_RETRY_AFTER_S))))


def _retry_after_from_error(error: Exception) -> Optional[int]:
    """Read Retry-After from whichever header container the error carries.

    LiteLLM exposes ``error.response.headers``; adapters and raw httpx errors
    may only expose ``error.headers`` (#383).
    """
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers is None:
        headers = getattr(error, "headers", None)
    if headers is None:
        return None
    try:
        value = headers.get("retry-after")
        if value is None:
            value = headers.get("Retry-After")
    except AttributeError:
        return None
    return _parse_retry_after(value)


class ProviderStatus(Enum):
    """Provider health status."""

    HEALTHY = "healthy"
    COOLDOWN = "cooldown"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"


# ponytail: same-upstream reactive retry (#435). Fallback chain is the
# cross-upstream retry layer (_stream_with_fallback advances candidates on
# failure). This loop wraps ONLY the pre-stream adapter/litellm acquisition
# call. Phase 2.A replaces hardcoded value with max_retries_for() per-request.
MAX_UPSTREAM_RETRIES = int(os.environ.get("MAX_UPSTREAM_RETRIES", "2"))  # retries after the first attempt
UPSTREAM_RETRY_BASE_MS = int(os.environ.get("UPSTREAM_RETRY_BASE_MS", "400"))


class ErrorCategory(Enum):
    """Error classification for routing decisions."""

    TRANSIENT = "transient"  # Retry same provider
    RATE_LIMIT = "rate_limit"  # Cooldown provider, try next
    AUTH_ERROR = "auth_error"  # Disable provider
    INVALID_REQUEST = "invalid_request"  # Fail immediately
    PROVIDER_ERROR = "provider_error"  # Try next provider


# #378: a 429 says "slow down", not "the allowance is spent". Throttling and
# concurrency wording must never mark a finite-credit key exhausted, because a
# transient 429 would then burn a one-time credit for a provider that was only
# busy. These marker sets are the single source of that distinction, used both
# for credit accounting and for usage-cap cooldowns.
_THROTTLE_MARKERS = (
    "rate limit",
    "rate_limit",
    "ratelimit",
    "too many requests",
    "concurrency",
    "capacity",
    "overloaded",
    "temporarily",
    "try again",
    "slow down",
    "busy",
    "1302",  # GLM-specific concurrency error
)
_QUOTA_SUBJECTS = (
    "quota",
    "credit",
    "allowance",
    "billing",
    "insufficient_quota",
    "daily",  # "daily limit reached" is exhaustion, not speed
)
_QUOTA_BREACHES = (
    "exceed",
    "exhaust",
    "insufficient",
    "spent",
    "used up",
    "reached",
    "out of",
    "depleted",
    "limit reached",
)


def quota_exhaustion_text(text: str) -> bool:
    """True only when the message says the allowance is spent, not that the
    upstream is busy (#378).

    A throttle marker always wins: "rate limit reached" and "concurrency
    exceeded" are backoff signals, never proof that a credit is gone. A quota
    subject plus a breach verb is the narrowest wording that still catches the
    real failures ("You exceeded your current quota", "daily limit reached",
    "insufficient_quota", "billing hard limit").
    """
    lowered = (text or "").lower()
    if not lowered:
        return False
    if any(marker in lowered for marker in _THROTTLE_MARKERS):
        return False
    has_subject = any(subject in lowered for subject in _QUOTA_SUBJECTS)
    return has_subject and any(breach in lowered for breach in _QUOTA_BREACHES)


def is_quota_exhaustion(error: Exception) -> bool:
    """Structured-first wrapper around :func:`quota_exhaustion_text`.

    Providers disagree about where the reason lives, so the structured fields
    are read before the exception message: a body/code that names the condition
    outranks any wording in ``str(error)``.
    """
    parts = []
    for attr in ("body", "error_body", "response_text", "code"):
        value = getattr(error, attr, None)
        if value:
            parts.append(str(value))
    parts.append(str(error))
    return quota_exhaustion_text(" ".join(parts))


@dataclass
class CapabilityRequirements:
    """Requirements extracted from incoming request."""

    needs_tools: bool = False
    needs_vision: bool = False
    needs_structured_output: bool = False
    needs_long_context: bool = False
    min_context_tokens: int = 0
    streaming: bool = False
    search_requested: bool = False
    moe_mode: bool = False


@dataclass
class ProviderMetrics:
    """Tracked metrics per provider/model combination."""

    cooldown_until: float = 0.0
    consecutive_failures: int = 0
    last_success_ts: float = 0.0
    last_error_ts: float = 0.0
    ewma_latency_ms: float = 0.0
    total_requests: int = 0
    total_errors: int = 0
    success_rate: float = 1.0

    def update_latency(self, latency_ms: float, alpha: float = 0.3):
        """Update EWMA latency."""
        if self.ewma_latency_ms == 0:
            self.ewma_latency_ms = latency_ms
        else:
            self.ewma_latency_ms = (alpha * latency_ms) + (
                (1 - alpha) * self.ewma_latency_ms
            )

    def record_success(self):
        """Record successful request."""
        self.last_success_ts = time.time()
        self.total_requests += 1
        self.consecutive_failures = 0
        self.update_success_rate()

    def record_error(self):
        """Record failed request."""
        self.last_error_ts = time.time()
        self.total_requests += 1
        self.total_errors += 1
        self.consecutive_failures += 1
        self.update_success_rate()

    def update_success_rate(self):
        """Update success rate."""
        if self.total_requests > 0:
            self.success_rate = (
                self.total_requests - self.total_errors
            ) / self.total_requests

    def is_healthy(self, current_time: Optional[float] = None) -> bool:
        """Check if provider is healthy (not in cooldown)."""
        if current_time is None:
            current_time = time.time()
        return current_time >= self.cooldown_until

    def set_cooldown(self, duration_seconds: int):
        """Set provider in cooldown."""
        self.cooldown_until = time.time() + duration_seconds
        logger.info(f"Provider set to cooldown for {duration_seconds}s")


@dataclass
class ProviderCandidate:
    """A provider candidate for routing."""

    provider: str
    model: str
    priority: int = 5
    capabilities: set[str] = field(default_factory=set)
    fallback_only: bool = False
    role: Optional[str] = None  # For MoE mode
    search_enabled: bool = False
    free_tier_only: bool = True
    # Effective limits are resolved during candidate construction so execution
    # uses the same model/candidate overrides the selector checked.
    rate_limits: Dict[str, Any] = field(default_factory=dict)

    def matches_requirements(self, requirements: CapabilityRequirements) -> bool:
        """Check if candidate matches capability requirements.

        If capabilities are empty (not explicitly declared), we trust the adapter
        to reject unsupported features at runtime (e.g., SupacoderAdapter rejects tools).
        """
        # If capabilities not explicitly declared, skip capability check
        # The adapter will handle unsupported features at runtime
        if not self.capabilities:
            return True

        if (
            requirements.needs_tools
            and "tools" not in self.capabilities
            and "function_calling" not in self.capabilities
        ):
            return False
        if requirements.needs_vision and "vision" not in self.capabilities:
            return False
        if (
            requirements.needs_structured_output
            and "structured_output" not in self.capabilities
        ):
            return False
        if requirements.needs_long_context and "long_context" not in self.capabilities:
            return False
        return True


@dataclass
class SearchProviderConfig:
    """Configuration for search providers."""

    name: str
    enabled: bool
    priority: int
    free_tier_only: bool
    paid_available: bool = False
    client: Optional[Any] = None


class SearchProvider:
    """Base class for search providers."""

    def __init__(self, config: SearchProviderConfig, api_key: Optional[str] = None):
        self.config = config
        self.api_key = api_key
        self.metrics = ProviderMetrics()

    async def search(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """Execute search query."""
        raise NotImplementedError

    def is_available(self, free_only_mode: bool) -> bool:
        """Check if provider is available given FREE_ONLY_MODE."""
        if not self.config.enabled:
            return False
        if free_only_mode and not self.config.free_tier_only:
            return False
        # Free tier providers don't need API keys
        if self.config.free_tier_only:
            return True
        return self.api_key is not None


class BraveSearchProvider(SearchProvider):
    """Brave Search API provider with multi-key support and credit tracking."""

    def __init__(
        self, config: SearchProviderConfig, api_keys: Optional[List[str]] = None
    ):
        super().__init__(config, api_keys[0] if api_keys else None)
        self.api_keys = api_keys or []
        self.current_key_index = 0

    def get_available_key(self) -> Optional[str]:
        """Get next available API key with credits."""
        if not self.api_keys:
            return None

        from rotator_library.telemetry import get_telemetry_manager

        telemetry = get_telemetry_manager()

        for i in range(len(self.api_keys)):
            idx = (self.current_key_index + i) % len(self.api_keys)
            key = self.api_keys[idx]
            if telemetry.check_search_credits_available(
                "brave", key, required_credits=1
            ):
                self.current_key_index = idx
                return key
        return None

    async def search(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """Execute Brave search with credit tracking."""
        api_key = self.get_available_key()
        if not api_key:
            raise ValueError("No Brave API key available with credits")

        start_time = time.time()
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    "https://api.search.brave.com/res/v1/web/search",
                    params={"q": query, "count": max_results},
                    headers={"X-Subscription-Token": api_key},
                )
                response.raise_for_status()
                data = response.json()

                latency_ms = (time.time() - start_time) * 1000
                self.metrics.update_latency(latency_ms)
                self.metrics.record_success()

                from rotator_library.telemetry import get_telemetry_manager

                telemetry = get_telemetry_manager()
                telemetry.record_search_usage(
                    "brave", api_key, "web_search", 1, query, True
                )

                results = []
                for result in data.get("web", {}).get("results", [])[:max_results]:
                    results.append(
                        {
                            "title": result.get("title"),
                            "url": result.get("url"),
                            "description": result.get("description"),
                            "source": "brave",
                        }
                    )

                return results

        except Exception as e:
            self.metrics.record_error()
            from rotator_library.telemetry import get_telemetry_manager

            telemetry = get_telemetry_manager()
            telemetry.record_search_usage(
                "brave", api_key, "web_search", 1, query, False, str(e)
            )
            if (
                "insufficient credits" in str(e).lower()
                or "quota exceeded" in str(e).lower()
            ):
                telemetry.mark_search_key_exhausted("brave", api_key)
            logger.error(f"Brave search failed: {e}")
            raise


class TavilySearchProvider(SearchProvider):
    """Tavily Search API provider with multi-key support and tier selection."""

    def __init__(
        self, config: SearchProviderConfig, api_keys: Optional[List[str]] = None
    ):
        super().__init__(config, api_keys[0] if api_keys else None)
        self.api_keys = api_keys or []
        self.current_key_index = 0

    def get_available_key(self) -> Optional[str]:
        """Get next available API key with credits."""
        if not self.api_keys:
            return None

        from rotator_library.telemetry import get_telemetry_manager

        telemetry = get_telemetry_manager()

        for i in range(len(self.api_keys)):
            idx = (self.current_key_index + i) % len(self.api_keys)
            key = self.api_keys[idx]
            if telemetry.check_search_credits_available(
                "tavily", key, required_credits=1
            ):
                self.current_key_index = idx
                return key

        return None

    async def search(
        self, query: str, max_results: int = 5, search_type: str = "basic"
    ) -> List[Dict[str, Any]]:
        """Execute Tavily search with tier selection."""
        api_key = self.get_available_key()
        if not api_key:
            raise ValueError("No Tavily API key available with credits")

        credits_cost = {
            "basic": 1,
            "advanced": 2,
            "research_mini": 4,
            "research_pro": 15,
        }.get(search_type, 1)

        start_time = time.time()
        try:
            async with httpx.AsyncClient() as client:
                endpoint = "https://api.tavily.com/search"
                payload = {
                    "api_key": api_key,
                    "query": query,
                    "max_results": max_results,
                    "include_answer": True,
                }

                if search_type == "advanced":
                    payload["search_depth"] = "advanced"
                elif search_type in ["research_mini", "research_pro"]:
                    endpoint = "https://api.tavily.com/research"
                    depth = "basic" if search_type == "research_mini" else "pro"
                    payload = {
                        "api_key": api_key,
                        "query": query,
                        "max_results": max_results,
                        "depth": depth,
                    }

                response = await client.post(endpoint, json=payload)
                response.raise_for_status()
                data = response.json()

                latency_ms = (time.time() - start_time) * 1000
                self.metrics.update_latency(latency_ms)
                self.metrics.record_success()

                from rotator_library.telemetry import get_telemetry_manager

                telemetry = get_telemetry_manager()
                telemetry.record_search_usage(
                    "tavily", api_key, search_type, credits_cost, query, True
                )

                results = []
                for result in data.get("results", [])[:max_results]:
                    results.append(
                        {
                            "title": result.get("title"),
                            "url": result.get("url"),
                            "content": result.get("content"),
                            "source": "tavily",
                        }
                    )

                return results

        except Exception as e:
            self.metrics.record_error()
            from rotator_library.telemetry import get_telemetry_manager

            telemetry = get_telemetry_manager()
            telemetry.record_search_usage(
                "tavily", api_key, search_type, credits_cost, query, False, str(e)
            )

            if (
                "insufficient credits" in str(e).lower()
                or "quota exceeded" in str(e).lower()
            ):
                telemetry.mark_search_key_exhausted("tavily", api_key)

            logger.error(f"Tavily search failed: {e}")
            raise


class ExaSearchProvider(SearchProvider):
    def __init__(
        self, config: SearchProviderConfig, api_keys: Optional[List[str]] = None
    ):
        super().__init__(config, api_keys[0] if api_keys else None)
        self.api_keys = api_keys or []
        self.current_key_index = 0

    def get_available_key(self) -> Optional[str]:
        if not self.api_keys:
            return None

        from rotator_library.telemetry import get_telemetry_manager

        telemetry = get_telemetry_manager()

        for i in range(len(self.api_keys)):
            idx = (self.current_key_index + i) % len(self.api_keys)
            key = self.api_keys[idx]
            if telemetry.check_search_credits_available("exa", key, required_credits=1):
                self.current_key_index = idx
                return key

        return None

    async def search(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        api_key = self.get_available_key()
        if not api_key:
            raise ValueError("No Exa API key available with credits")

        start_time = time.time()
        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    "https://api.exa.ai/search",
                    json={
                        "query": query,
                        "num_results": max_results,
                        "type": "auto",
                        "contents": {
                            "text": {"max_characters": 1000},
                            "highlights": True,
                        },
                    },
                    headers={
                        "x-api-key": api_key,
                        "Content-Type": "application/json",
                    },
                    timeout=30.0,
                )
                response.raise_for_status()
                data = response.json()

                latency_ms = (time.time() - start_time) * 1000
                self.metrics.update_latency(latency_ms)
                self.metrics.record_success()

                from rotator_library.telemetry import get_telemetry_manager

                telemetry = get_telemetry_manager()
                telemetry.record_search_usage("exa", api_key, "search", 1, query, True)

                results = []
                for result in data.get("results", [])[:max_results]:
                    results.append(
                        {
                            "title": result.get("title"),
                            "url": result.get("url"),
                            "content": result.get("text", ""),
                            "description": result.get("highlights", [""])[0]
                            if result.get("highlights")
                            else "",
                            "source": "exa",
                        }
                    )

                return results

        except Exception as e:
            self.metrics.record_error()
            from rotator_library.telemetry import get_telemetry_manager

            telemetry = get_telemetry_manager()
            telemetry.record_search_usage(
                "exa", api_key, "search", 1, query, False, str(e)
            )
            if (
                "insufficient credits" in str(e).lower()
                or "quota exceeded" in str(e).lower()
            ):
                telemetry.mark_search_key_exhausted("exa", api_key)
            logger.error(f"Exa search failed: {e}")
            raise


class JinaSearchProvider(SearchProvider):
    def __init__(
        self, config: SearchProviderConfig, api_keys: Optional[List[str]] = None
    ):
        super().__init__(config, api_keys[0] if api_keys else None)
        self.api_keys = api_keys or []

    async def search(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.api_keys:
            headers["Authorization"] = f"Bearer {self.api_keys[0]}"

        start_time = time.time()
        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    "https://s.jina.ai/",
                    json={"q": query},
                    headers=headers,
                    timeout=30.0,
                )
                response.raise_for_status()
                data = response.json()

                latency_ms = (time.time() - start_time) * 1000
                self.metrics.update_latency(latency_ms)
                self.metrics.record_success()

                results = []
                items = data if isinstance(data, list) else data.get("data", [])
                for result in items[:max_results]:
                    results.append(
                        {
                            "title": result.get("title", ""),
                            "url": result.get("url", ""),
                            "content": result.get(
                                "content", result.get("description", "")
                            ),
                            "source": "jina",
                        }
                    )

                return results

        except Exception as e:
            self.metrics.record_error()
            logger.error(f"Jina search failed: {e}")
            raise

    async def read_url(self, url: str) -> Dict[str, Any]:
        headers = {"Accept": "application/json"}
        if self.api_keys:
            headers["Authorization"] = f"Bearer {self.api_keys[0]}"

        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    f"https://r.jina.ai/{url}",
                    headers=headers,
                    timeout=30.0,
                )
                response.raise_for_status()
                data = response.json()

                return {
                    "title": data.get("title", ""),
                    "url": url,
                    "content": data.get("content", ""),
                    "source": "jina_reader",
                }

        except Exception as e:
            logger.error(f"Jina read failed: {e}")
            raise


class DuckDuckGoSearchProvider(SearchProvider):
    """DuckDuckGo Instant Answer API provider (free, no API key required)."""

    async def search(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        start_time = time.time()
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    "https://api.duckduckgo.com/",
                    params={"q": query, "format": "json", "no_html": 1},
                )
                response.raise_for_status()
                data = response.json()

                latency_ms = (time.time() - start_time) * 1000
                self.metrics.update_latency(latency_ms)
                self.metrics.record_success()

                results = []

                abstract = data.get("Abstract")
                if abstract:
                    results.append(
                        {
                            "title": data.get("Heading") or "Instant Answer",
                            "url": data.get("AbstractURL")
                            or data.get("AbstractSource"),
                            "content": abstract,
                            "description": data.get("AbstractText"),
                            "source": "duckduckgo",
                        }
                    )

                related_topics = data.get("RelatedTopics", [])
                for topic in related_topics[: max_results - len(results)]:
                    if isinstance(topic, dict):
                        text = topic.get("Text")
                        if text:
                            url = topic.get("FirstURL") if "FirstURL" in topic else None
                            results.append(
                                {
                                    "title": topic.get("FirstURL", text).split("/")[-1],
                                    "url": url,
                                    "content": text,
                                    "description": text,
                                    "source": "duckduckgo",
                                }
                            )

                return results[:max_results]

        except Exception as e:
            self.metrics.record_error()
            logger.error(f"DuckDuckGo search failed: {e}")
            raise


from .rate_limiter import RateLimitTracker
from .provider_adapter import ProviderAdapterFactory
from .model_registry import ModelRegistry


class RouterCore:
    def __init__(self, config_path: str = "config/router_config.yaml"):
        self.config_path = config_path
        self.config = self._load_config(self.config_path)

        self.free_only_mode = self.config.get("free_only_mode", False)
        # #384: routing timeout/retry bounds are deployment config, not just
        # unused YAML. Keep parsed values on the router for diagnostics/tests.
        routing_cfg = self.config.get("routing", {}) or {}
        try:
            max_timeout = float(routing_cfg.get("max_timeout_seconds", 120))
        except (TypeError, ValueError):
            max_timeout = 120.0
        if max_timeout <= 0:
            max_timeout = 120.0
        try:
            raw_default = routing_cfg.get("default_timeout_seconds")
            default_timeout = (
                float(raw_default) if raw_default is not None else max_timeout
            )
        except (TypeError, ValueError):
            default_timeout = max_timeout
        if default_timeout <= 0:
            default_timeout = max_timeout
        self.max_timeout_seconds = max(default_timeout, max_timeout)
        self.default_timeout_seconds = min(default_timeout, self.max_timeout_seconds)
        try:
            max_retries = int(
                routing_cfg.get(
                    "max_retries_per_candidate", MAX_UPSTREAM_RETRIES
                )
            )
        except (TypeError, ValueError):
            max_retries = MAX_UPSTREAM_RETRIES
        self.max_retries_per_candidate = max(0, max_retries)
        self.routing_config = routing_cfg
        self._request_deadlines: Dict[str, float] = {}

        self.provider_metrics: Dict[Tuple[str, str], ProviderMetrics] = {}
        self.metrics = (
            self.provider_metrics
        )  # Alias for backward compatibility if needed

        self.aliases: Dict[str, Any] = {}
        self.virtual_models: Dict[str, Dict[str, Any]] = {}
        self.search_providers: Dict[str, Any] = {}

        self.rate_limiter = RateLimitTracker()
        self.scoring_engine = get_scoring_engine(get_telemetry_manager())
        self.provider_configs = self.config.get("providers", {})
        self._providers_db_cache: Optional[dict] = None
        self.model_registry = ModelRegistry(self.config_path)

        self._initialize_components()

        # ponytail: #481 smart-routing stack (request_features -> tier ->
        # chain selector -> latency/emitter). Inert unless ROUTER_ENABLED=1 or
        # ROUTER_DRY_RUN=1; both off => zero imports, zero RSS cost.
        self._smart_fx: Optional[tuple] = None
        self._smart_selectors: Dict[str, Any] = {}
        self._smart_default: Any = None
        self._smart_output_est: Any = None
        self._smart_log_decision: Any = None
        self._router_enabled = os.environ.get("ROUTER_ENABLED", "0").lower() in (
            "1",
            "true",
            "yes",
        ) or os.environ.get("ROUTER_CUTOVER_ENABLED", "0").lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        self._router_dry_run = os.environ.get("ROUTER_DRY_RUN", "1").lower() in (
            "1",
            "true",
            "yes",
        )
        if self._router_enabled or self._router_dry_run:
            try:
                from proxy_app.routing.request_features import extract_request_features
                from proxy_app.routing.tier_classifier import (
                    classify_request,
                    load_model_scores,
                )
                from proxy_app.routing.chain_selector import (
                    ChainSelector,
                    load_capabilities,
                    to_debug_header,
                )
                from proxy_app.routing.latency_predictor import LatencyPredictor
                from proxy_app.routing.model_identity import ModelIdentityResolver
                from proxy_app.routing.output_estimator import OutputEstimator
                from proxy_app.routing.decision_observer import log_decision

                _base_dir = os.path.dirname(self.config_path)
                _model_scores = load_model_scores(
                    os.path.join(_base_dir, "model_rankings.yaml")
                )
                _capabilities = load_capabilities(
                    os.path.join(_base_dir, "providers_database.yaml"),
                    os.path.join(_base_dir, "model_capabilities.yaml"),
                )
                # Latency lookups are keyed by the upstream a gateway forwards
                # to, not by the gateway provider itself (#1443).
                _identity_resolver = ModelIdentityResolver.from_config(_base_dir)
                _predictor = LatencyPredictor(
                    identity_resolver=_identity_resolver, config_dir=_base_dir
                )
                _pins: Dict[str, Any] = {}
                try:
                    import yaml

                    _pins_path = os.path.join(_base_dir, "chain_pins.yaml")
                    with open(_pins_path, "r", encoding="utf-8"):
                        _pins = load_yaml_cached(_pins_path, {}) or {}
                except Exception:
                    _pins = {}
                for _vid, _pin_list in _pins.items():
                    if isinstance(_pin_list, list):
                        self._smart_selectors[_vid] = ChainSelector(
                            _model_scores, _capabilities, _predictor, _pin_list
                        )
                self._smart_default = ChainSelector(
                    _model_scores, _capabilities, _predictor, None
                )
                self._smart_output_est = OutputEstimator()
                self._smart_fx = (
                    extract_request_features,
                    classify_request,
                    to_debug_header,
                )
                self._smart_log_decision = log_decision
                logger.info(
                    "smart router enabled (ROUTER_ENABLED=%s, ROUTER_DRY_RUN=%s): "
                    "%d pinned selectors, %d ranked models",
                    self._router_enabled,
                    self._router_dry_run,
                    len(self._smart_selectors),
                    len(_model_scores),
                )
            except Exception as _smart_exc:
                self._smart_fx = None
                self._smart_log_decision = None
                logger.warning(
                    "smart router init failed, routing disabled: %r", _smart_exc
                )

    # ... existing code ...

    async def _update_metrics(
        self,
        provider: str,
        model: str,
        response_time: float,
        success: bool,
        error_category: Optional["ErrorCategory"] = None,
        response: Optional[Any] = None,
        api_key: Optional[str] = None,
    ):
        """Update metrics and rate limit tracking.

        ``response_time`` is milliseconds (all callers pass ms).
        """
        # Restore per-candidate ProviderMetrics recording (regression from the
        # adapter refactor: success/error/latency tracking drives the health
        # gate sorting at route_request and the stats the tests assert on).
        metrics = self._get_metrics(provider, model)
        metrics.update_latency(response_time)
        if success:
            metrics.record_success()
        else:
            metrics.record_error()

        input_tokens: int = 0
        output_tokens: int = 0
        usage = None

        if success and response:
            if hasattr(response, "usage"):
                usage = response.usage
            elif isinstance(response, dict):
                usage = response.get("usage")

            if usage is not None:
                if hasattr(usage, "prompt_tokens"):
                    input_tokens = int(usage.prompt_tokens or 0)
                    output_tokens = int(usage.completion_tokens or 0)
                elif isinstance(usage, dict):
                    input_tokens = int(
                        usage.get("prompt_tokens") or usage.get("input_tokens") or 0
                    )
                    output_tokens = int(
                        usage.get("completion_tokens")
                        or usage.get("output_tokens")
                        or 0
                    )

            total_tokens = input_tokens + output_tokens
            if total_tokens > 0:
                await self.rate_limiter.record_tokens(
                    provider, model, total_tokens, api_key=api_key
                )

        try:
            telemetry = get_telemetry_manager()
            # All callers already pass milliseconds (see docstring). The old
            # *1000 inflated stored latency 1000x and crushed TPS (#382).
            response_time_ms = int(response_time)
            tps: Optional[float] = None
            if output_tokens > 0 and response_time_ms > 0:
                tps = (output_tokens / response_time_ms) * 1000.0

            telemetry.record_call(
                provider=provider,
                model=model,
                success=success,
                response_time_ms=response_time_ms,
                error_reason=error_category.value if error_category else None,
                tokens_per_second=tps,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )

            if tps is not None:
                telemetry.record_tps(provider, model, tps)

        except Exception as telemetry_err:
            logger.debug(f"Telemetry record failed (non-fatal): {telemetry_err}")

    def _resolve_llm_api_keys(
        self, candidate_cfg: Dict[str, Any], provider: str
    ) -> List[str]:
        """Resolve all configured keys for a provider, base key first.

        Supports ``PROVIDER_API_KEY`` plus numbered ``PROVIDER_API_KEY_N``
        env vars, in numeric order. Values are deduplicated and never logged.
        """
        provider_cfg = self.config.get("providers", {}).get(provider, {})
        env_var = (candidate_cfg or {}).get("env_var") or provider_cfg.get("env_var")
        names: List[Tuple[int, str]] = []
        if env_var:
            names.append((0, env_var))
            prefix = f"{env_var}_"
            for name in os.environ:
                if not name.startswith(prefix):
                    continue
                suffix = name[len(prefix) :]
                if suffix.isdigit():
                    names.append((int(suffix), name))

        aliases = {
            "groq": ["GROQ_API_KEY"],
            "gemini": ["GEMINI_API_KEY"],
            "kilo": ["KILO_API_KEY"],
        }.get(provider, [])
        for alias in aliases:
            if alias != env_var:
                names.append((10_000, alias))

        keys: List[str] = []
        for _, name in sorted(names):
            value = os.getenv(name)
            if value and value not in keys:
                keys.append(value)
        return keys

    def _resolve_llm_api_key(
        self, candidate_cfg: Dict[str, Any], provider: str
    ) -> Optional[str]:
        """Backward-compatible single-key lookup (first configured key)."""
        keys = self._resolve_llm_api_keys(candidate_cfg, provider)
        return keys[0] if keys else None

    def _ensure_providers_db_loaded(self) -> None:
        """Load providers_database.yaml once into ``_providers_db_cache``."""
        if self._providers_db_cache is not None:
            return
        repo_root = Path(__file__).resolve().parents[2]
        db_path = repo_root / "config" / "providers_database.yaml"
        if not db_path.exists():
            db_path = Path("/home/ubuntu/LLM-API-Key-Proxy/config/providers_database.yaml")
        with open(db_path, "r") as fp:
            self._providers_db_cache = yaml.safe_load(fp) or {}

    def _providers_db_entries(self) -> Dict[str, Dict[str, Any]]:
        """Return providers_database.yaml entries keyed by provider id.

        The shipped file is ``providers:`` followed by a **list** of provider
        mappings, while fixtures and older caches hold the same data as an
        ``{id: cfg}`` mapping. Both shapes are accepted so a test double and
        the production file take one code path (#376).
        """
        try:
            self._ensure_providers_db_loaded()
        except Exception as exc:
            logger.debug(f"providers_database.yaml load failed: {exc}")
            return {}
        cache = self._providers_db_cache or {}
        providers = cache.get("providers", {}) if isinstance(cache, dict) else {}
        if isinstance(providers, list):
            return {
                str(entry["id"]): entry
                for entry in providers
                if isinstance(entry, dict) and entry.get("id")
            }
        if isinstance(providers, dict):
            return {k: v for k, v in providers.items() if isinstance(v, dict)}
        return {}

    def _get_provider_credit_cfg(self, provider: str) -> Dict[str, Any]:
        """Return providers_database.yaml config for credit taxonomy.

        The catalogue nests the taxonomy under ``free_quota`` (``free_type``,
        ``initial_allowance``, ``reset_period``). Those three are lifted to the
        top level so callers keep one lookup path and a nested value is not
        mistaken for a missing one (#376).
        """
        try:
            self._ensure_providers_db_loaded()
            entry = self._providers_db_entries().get(provider, {})
            if not entry:
                return {}
            cfg = dict(entry)
            quota = entry.get("free_quota")
            if isinstance(quota, dict):
                for key in ("free_type", "initial_allowance", "reset_period"):
                    if cfg.get(key) is None and quota.get(key) is not None:
                        cfg[key] = quota[key]
            return cfg
        except Exception as exc:
            logger.debug(f"_get_provider_credit_cfg({provider}) failed: {exc}")
            return {}

    def _check_credit_exhaustion(
        self, candidate_cfg: Dict[str, Any], provider: str, api_key: Optional[str]
    ) -> bool:
        """Return True if the candidate can be used given credit-exhaustion state.

        - unlimited_rate_limited / freemium / missing -> True (backwards-compat)
        - one_time_credit + is_exhausted -> False (permanently exhausted, skip)
        - daily_renewable + is_exhausted:
            * if reset_date passed: reset_daily_llm_provider_credits + recheck -> True/False
            * else -> False (wait for daily reset)

        # ponytail: O(1) per-call DB hit + occasional reset write. Acceptable while
        # gateway uses SQLite on /dev/shm; if telemetry moves to network store,
        # switch to a background cron driving reset_daily_llm_provider_credits.
        """
        provider_cfg = self.config.get("providers", {}).get(provider, {})
        db_cfg = self._get_provider_credit_cfg(provider)
        free_type = (
            candidate_cfg.get("free_type")
            or provider_cfg.get("free_type")
            or db_cfg.get("free_type", "unlimited_rate_limited")
        )
        if free_type not in ("one_time_credit", "daily_renewable"):
            return True
        if not api_key:
            # No key resolved: don't block on credits we can't track.
            return True
        try:
            from rotator_library.telemetry import get_telemetry_manager

            tm = get_telemetry_manager()
            status = tm.get_llm_provider_credit_status(provider, api_key)
            # Lazy-register if row was default (free_type defaults to unlimited).
            if status.get("free_type", "unlimited_rate_limited") == "unlimited_rate_limited":
                # We only know the free_type from the config; persist it so future
                # checks skip the lazy-register path. Use a sane default allowance.
                free_quota = (
                    candidate_cfg.get("free_quota")
                    or provider_cfg.get("free_quota")
                    or db_cfg.get("free_quota")
                )
                initial_allowance = (
                    free_quota.get("initial_allowance")
                    if isinstance(free_quota, dict)
                    and free_quota.get("initial_allowance") is not None
                    else candidate_cfg.get(
                        "initial_allowance",
                        provider_cfg.get(
                            "initial_allowance", db_cfg.get("initial_allowance", -1.0)
                        ),
                    )
                )
                reset_period = (
                    candidate_cfg.get("reset_period")
                    or provider_cfg.get("reset_period")
                    or db_cfg.get("reset_period")
                    or ("daily" if free_type == "daily_renewable" else "never")
                )
                # A daily-renewable key with no reset_date can never be reset by
                # the exhaustion check below, so it stays blocked forever. Stamp
                # the next UTC midnight at registration (#376).
                reset_date = None
                if reset_period == "daily":
                    from datetime import datetime, timedelta

                    now = datetime.utcnow()
                    reset_date = (
                        now.replace(hour=0, minute=0, second=0, microsecond=0)
                        + timedelta(days=1)
                    ).isoformat()
                tm.register_llm_provider_credits(
                    provider=provider,
                    api_key=api_key,
                    free_type=free_type,
                    initial_allowance=initial_allowance,
                    reset_period=reset_period,
                    reset_date=reset_date,
                )
                status = tm.get_llm_provider_credit_status(provider, api_key)

            if status.get("is_exhausted"):
                if free_type == "daily_renewable":
                    reset_date = status.get("reset_date")
                    if reset_date:
                        try:
                            from datetime import datetime

                            passed = datetime.fromisoformat(reset_date) <= datetime.utcnow()
                        except (ValueError, TypeError):
                            passed = False
                        if passed:
                            tm.reset_daily_llm_provider_credits(
                                provider=provider, api_key=api_key
                            )
                            return tm.check_llm_provider_available(provider, api_key)
                # one_time_credit exhausted, or daily_renewable not yet reset.
                return False
            return tm.check_llm_provider_available(provider, api_key)
        except Exception as exc:
            # Telemetry must never block routing. Treat any failure as "available".
            logger.debug(f"Credit check failed (non-fatal, treating as available): {exc}")
            return True

    def _ledger(self):
        """Process-wide quota ledger (lazy; degrades to a no-op if unusable)."""
        from proxy_app.routing import quota_ledger

        return quota_ledger.get_ledger()

    async def _check_conditions(
        self, candidate_cfg: Dict[str, Any], provider: str, model: str
    ) -> bool:
        """Check rate limits AND credit exhaustion for a candidate."""
        provider_cfg = self.config.get("providers", {}).get(provider, {})
        api_keys = self._resolve_llm_api_keys(candidate_cfg, provider)
        if (
            provider_cfg.get("env_var")
            and not provider_cfg.get("no_api_key_required", False)
            and not api_keys
        ):
            logger.info("Skipping %s/%s: API key unavailable", provider, model)
            return False

        # Quota ledger: a provider whose allowance was already reported spent
        # stays out of the candidate list until its reset, instead of being
        # rediscovered with another doomed attempt (task-board #1470).
        decision = self._ledger().decide(provider, model)
        if decision.should_fallback:
            logger.info(f"Skipping {provider}/{model}: {decision.reason}")
            return False

        limits = self._compute_rate_limits(provider, model, candidate_cfg)

        # Pick the first key under its limits. Execution reserves it atomically;
        # this check only decides whether the candidate is worth enqueueing.
        selected_key: Optional[str] = None
        if api_keys:
            allowed = False
            for key in api_keys:
                allowed, _ = await self.rate_limiter.can_use_provider(
                    provider, model, limits, api_key=key
                )
                if allowed:
                    selected_key = key
                    break
            if not allowed:
                return False
        else:
            can_use = await self.rate_limiter.can_use_provider(provider, model, limits)
            if isinstance(can_use, tuple):
                if not can_use[0]:
                    return False
            elif not can_use:
                return False

        # Credit / quota exhaustion check (task-board #290 Phase 2).
        if not self._check_credit_exhaustion(candidate_cfg, provider, selected_key):
            logger.info(
                f"Skipping {provider}/{model}: credits exhausted (will retry after daily reset)"
            )
            return False
        return True

    async def _reserve_api_key(
        self,
        provider: str,
        model: str,
        candidate_cfg: Dict[str, Any],
        limits: Dict[str, Any],
    ) -> Tuple[bool, Optional[str], str]:
        """Atomically reserve the first configured key under its limits.

        Returns ``(allowed, api_key, reason)``. Keyless providers reserve the
        aggregate provider/model counter with ``api_key=None``.
        """
        api_keys = self._resolve_llm_api_keys(candidate_cfg, provider)
        if not api_keys:
            allowed, reason = await self.rate_limiter.reserve_request(
                provider, model, limits
            )
            return allowed, None, reason

        last_reason = ""
        for key in api_keys:
            allowed, reason = await self.rate_limiter.reserve_request(
                provider, model, limits, api_key=key
            )
            if allowed:
                return True, key, ""
            last_reason = reason
        return False, None, last_reason

    async def _reserve_for_attempt(
        self,
        candidate: ProviderCandidate,
        provider_cfg: Dict[str, Any],
        request_id: str,
        attempt: int,
    ) -> Optional[str]:
        """Reserve capacity for one physical upstream call (#374).

        Called immediately before each adapter or LiteLLM invocation, so a
        retry after a 429/transient error spends a second RPM/daily slot instead
        of reusing the single slot reserved before the loop.

        Conservative policy: only a call that could reach the network is
        charged. A ``ProviderAdapterFactory`` ``ValueError`` happens before
        dispatch, so the LiteLLM fallback in the same attempt reuses this
        reservation rather than spending another.

        ``RateLimitTracker.reserve_request`` holds a single-process lock, so
        concurrent attempts cannot overrun the last slot.

        Raises ``ReservationDenied`` when no key has capacity; the caller must
        not dispatch.
        """
        limits = candidate.rate_limits or self._compute_rate_limits(
            candidate.provider, candidate.model, provider_cfg
        )
        allowed, api_key, reason = await self._reserve_api_key(
            candidate.provider, candidate.model, provider_cfg, limits
        )
        if allowed:
            return api_key
        logger.info(
            f"[{request_id}] admission denied for "
            f"{candidate.provider}/{candidate.model} attempt={attempt + 1}: "
            f"{reason}"
        )
        raise ReservationDenied(
            status_code=429,
            detail=(
                f"No API key under rate limits for "
                f"{candidate.provider}/{candidate.model}: {reason}"
            ),
        )

    def _has_multiple_api_keys(self, provider: str) -> bool:
        """Whether a provider has independent keys that can survive a 429."""
        provider_cfg = self.config.get("providers", {}).get(provider, {})
        return len(self._resolve_llm_api_keys(provider_cfg, provider)) > 1

    def _is_provider_allowed_in_free_mode(self, provider: str) -> bool:
        """Check if a provider is allowed under FREE_ONLY_MODE.

        Respects the safety.forbidden_providers_under_free_mode list and provider's
        free_tier configuration.
        """
        forbidden = self.config.get("safety", {}).get("forbidden_providers_under_free_mode", [])
        if provider in forbidden:
            return False
        if self.free_only_mode:
            provider_cfg = self.provider_configs.get(provider, {})
            if not provider_cfg.get("free_tier", False):
                return False
        return True

    def _compute_rate_limits(
        self, provider: str, model: str, candidate_cfg: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Return effective rate limits (rpm/tpm/daily/daily_tokens) for provider/model.

        Priority order:
        1) provider config base limits
        2) provider config model_overrides
        3) candidate conditions (max_*)
        """

        def _apply(src: Any) -> None:
            if not isinstance(src, dict):
                return
            for key in ("rpm", "tpm", "daily", "daily_requests", "daily_tokens"):
                if src.get(key) is not None:
                    limits["daily" if key == "daily_requests" else key] = src[key]

        limits: Dict[str, Any] = {}
        provider_cfg = self.provider_configs.get(provider, {})
        rate_limits = provider_cfg.get("rate_limits", {})
        # providers_database.yaml carries the measured free-tier limits. It is
        # the base layer, not a replacement: router_config.yaml stays the
        # deployment-specific override, so a deliberately tightened value there
        # still wins (#376).
        db_limits = self._get_provider_credit_cfg(provider).get("rate_limits") or {}

        # 1) catalogue limits, then deployment config base limits
        _apply(db_limits)
        _apply(rate_limits)

        # 2) model-specific overrides: catalogue first, config last
        if isinstance(db_limits, dict):
            _apply((db_limits.get("model_overrides") or {}).get(model, {}))
        _apply((rate_limits.get("model_overrides") or {}).get(model, {}))

        # Candidate-level caps
        conditions = candidate_cfg.get("conditions", {})
        if "max_rpm" in conditions:
            limits["rpm"] = conditions["max_rpm"]
        if "max_tpm" in conditions:
            limits["tpm"] = conditions["max_tpm"]
        if "max_daily_requests" in conditions:
            limits["daily"] = conditions["max_daily_requests"]
        if "max_daily_tokens" in conditions:
            limits["daily_tokens"] = conditions["max_daily_tokens"]

        return limits

    def _prepare_candidate_payload(
        self,
        request: Dict[str, Any],
        candidate: ProviderCandidate,
        request_id: str,
    ) -> Dict[str, Any]:
        """Build the per-candidate upstream payload.

        Deep-copies the caller's request first: ``_strip_cache_control`` walks
        nested structures, so sharing them across candidates mutated the
        original payload (candidate A's strip removed candidate B's directives)
        and leaked into retries (#386). An explicit caller ``max_tokens`` is
        forwarded unchanged — provider/model limits belong to context
        admission, not to a silent global rewrite (#372).
        """
        payload = copy.deepcopy(
            {
                k: v
                for k, v in request.items()
                if not k.startswith("_") and k != "stream"
            }
        )
        payload["model"] = f"{candidate.provider}/{candidate.model}"
        _strip_cache_control(payload)
        # ponytail: stash prefix_hash so telemetry can upsert
        # prefix_cache_state. _prefix_hash reads stable blocks (system prompt +
        # tool schemas) from the untouched original request.
        prefix_hash = self._prefix_hash(request)
        if prefix_hash:
            payload.setdefault("metadata", {})["prefix_hash"] = prefix_hash
        return payload

    async def _preflight_token_budget(
        self,
        candidate: ProviderCandidate,
        provider_cfg: Dict[str, Any],
        request: Dict[str, Any],
        api_key: Optional[str],
        request_id: str,
    ) -> None:
        """Reject a request the remaining daily token budget cannot hold (#375).

        The estimate is the same char/4 heuristic used for context admission
        plus the allowed output (``max_tokens``, or DEFAULT_OUTPUT_TOKEN_ESTIMATE
        when the caller sets none). Nothing is deducted: the real usage is
        settled once when the response or stream finishes.
        """
        limits = candidate.rate_limits or self._compute_rate_limits(
            candidate.provider, candidate.model, provider_cfg
        )
        if not limits.get("daily_tokens"):
            return
        allowed_output = request.get("max_tokens") or request.get(
            "max_completion_tokens"
        )
        estimated = self._estimate_input_tokens(request) + int(
            allowed_output or DEFAULT_OUTPUT_TOKEN_ESTIMATE
        )
        ok, reason = await self.rate_limiter.has_token_headroom(
            candidate.provider,
            candidate.model,
            limits,
            estimated,
            api_key=api_key,
        )
        if not ok:
            logger.info(
                f"[{request_id}] rejected before dispatch: {candidate.provider}/"
                f"{candidate.model} needs ~{estimated} tokens ({reason})"
            )
            # Local admission denial: subclass of HTTPException so the outward
            # 429 contract is unchanged, but candidate loops must skip this
            # provider without recording a provider failure (#374).
            raise ReservationDenied(
                status_code=429,
                detail=(
                    f"Daily token budget for {candidate.provider}/"
                    f"{candidate.model} would be exceeded: {reason}"
                ),
            )

    async def _execute_single_candidate(
        self, candidate: ProviderCandidate, request: Dict[str, Any], request_id: str
    ) -> Any:
        """Execute request against a single candidate."""
        provider_cfg = self.config.get("providers", {}).get(candidate.provider, {})
        api_key: Optional[str] = None

        start_time = time.time()
        try:
            # Handle search if needed and enabled
            if candidate.search_enabled and request.get("_search_query"):
                # ... (search logic would go here)
                pass

            # Deep-copied, per-candidate sanitized payload (#386).
            request_clean = self._prepare_candidate_payload(
                request, candidate, request_id
            )

            logger.info(
                f"[{request_id}] Executing via {candidate.provider}/{candidate.model}"
            )

            # Try adapter creation for all providers (config-driven)
            api_base = provider_cfg.get("base_url")
            model_list = provider_cfg.get("free_tier_models", [])

            # ponytail: reactive same-upstream retry, non-stream path. Mirrors
            # _stream_with_fallback. Only transient+rate_limit retryable; AUTH
            # / INVALID_REQUEST / PROVIDER_ERROR re-raise to outer per-candidate
            # loop (which advances to next candidate). Retry-After header wins.
            max_tries = self.max_retries_for(candidate.provider, candidate.model, request, request_id
            )
            self._ensure_deadline(request, request_id)
            for attempt in range(max_tries + 1):
                self._assert_deadline(request, request_id)
                # #375: reject an over-budget request before it spends an RPM slot.
                await self._preflight_token_budget(
                    candidate, provider_cfg, request, None, request_id
                )
                # #374: each physical upstream call needs its own admission.
                api_key = await self._reserve_for_attempt(
                    candidate, provider_cfg, request_id, attempt
                )
                if api_key:
                    # Re-check the exact per-key bucket once the key is chosen.
                    await self._preflight_token_budget(
                        candidate, provider_cfg, request, api_key, request_id
                    )
                try:
                    try:
                        adapter = ProviderAdapterFactory.create_adapter(
                            candidate.provider,
                            api_key,
                            api_base,
                            model_list,
                            provider_cfg.get("extra_headers"),
                        )
                        response = await adapter.chat_completions(request_clean)
                    except ValueError:
                        # Fallback to LiteLLM direct usage for providers without an adapter.
                        # See `build_litellm_fallback_kwargs` docstring for rationale.
                        fallback_kwargs = build_litellm_fallback_kwargs(
                            request_clean,
                            candidate.provider,
                            candidate.model,
                            api_key,
                            api_base,
                            provider_cfg.get("extra_headers"),
                        )
                        response = await litellm.acompletion(
                            **fallback_kwargs, stream=False
                        )
                    break  # Success — exit retry loop.
                except ValueError:
                    # Adapter resolution itself failed (no provider adapter
                    # registered). Not retryable — re-raise to outer handler.
                    raise
                except Exception as exc:
                    category, retry_after_s = await self._classify_error(exc)
                    retryable = category in (
                        ErrorCategory.TRANSIENT,
                        ErrorCategory.RATE_LIMIT,
                    )
                    if not retryable or attempt >= max_tries:
                        raise
                    if retry_after_s is not None:
                        wait_ms = int(retry_after_s * 1000)
                    else:
                        wait_ms = min(UPSTREAM_RETRY_BASE_MS * (2 ** attempt), 3200)
                    logger.info(
                        f"[{request_id}] retry upstream (non-stream) "
                        f"attempt={attempt + 1}/{max_tries + 1} "
                        f"provider={candidate.provider} model={candidate.model} "
                        f"category={category.value} wait_ms={wait_ms} "
                        f"err={exc!r}"
                    )
                    # #384: publish the cooldown before the wait, not after
                    # the last attempt, so a concurrent request is rejected
                    # immediately instead of dispatching into the same 429.
                    remaining_ms = max(
                        0, int(self._remaining_seconds(request, request_id) * 1000)
                    )
                    self._assert_deadline(request, request_id)
                    wait_ms = min(wait_ms, remaining_ms)
                    self._publish_retry_cooldown(
                        candidate.provider, candidate.model, wait_ms / 1000.0
                    )
                    await asyncio.sleep(wait_ms / 1000.0)
                    continue

            # Record success
            elapsed_ms = (time.time() - start_time) * 1000
            await self._update_metrics(
                candidate.provider,
                candidate.model,
                elapsed_ms,
                True,
                response=response,
                api_key=api_key,
            )
            try:
                from rotator_library.telemetry import get_telemetry_manager

                get_telemetry_manager().record_llm_call_outcome(
                    provider=candidate.provider,
                    api_key=api_key or "",
                    success=True,
                    model=candidate.model,
                )
            except Exception as telemetry_err:
                logger.debug(f"LLM credit decrement failed (non-fatal): {telemetry_err}")
            return response

        except RequestDeadlineExceeded:
            raise
        except ReservationDenied:
            # Local admission denial: nothing was dispatched, so the provider
            # must not be charged for a failure (#374).
            raise
        except Exception as e:
            # Record failure
            error_type = (await self._classify_error(e))[0]

            if error_type == ErrorCategory.RATE_LIMIT:
                await self.rate_limiter.record_rate_limit_hit(
                    candidate.provider,
                    candidate.model,
                    api_key=api_key,
                )

            await self._update_metrics(
                candidate.provider,
                candidate.model,
                (time.time() - start_time) * 1000,
                False,
                error_type,
                api_key=api_key,
            )
            # Only a structured/daily exhaustion signal may mark a finite-credit
            # key exhausted. A bare 429 is a throttle, and charging it as
            # exhaustion would burn a one-time credit for a provider that was
            # merely busy (#378).
            exhausted = error_type == ErrorCategory.RATE_LIMIT and is_quota_exhaustion(e)
            try:
                from rotator_library.telemetry import get_telemetry_manager

                get_telemetry_manager().record_llm_call_outcome(
                    provider=candidate.provider,
                    api_key=api_key or "",
                    success=False,
                    error_type="quota_exceeded" if exhausted else None,
                    model=candidate.model,
                )
            except Exception as telemetry_err:
                logger.debug(f"LLM credit mark failed (non-fatal): {telemetry_err}")
            logger.warning(
                f"[{request_id}] Candidate {candidate.provider}/{candidate.model} failed: {e} ({error_type.value})"
            )
            raise e

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        try:
            data = load_yaml_cached(config_path, None)
            if data is not None:
                return data
            raise ValueError("empty config")
        except Exception as e:
            logger.warning(f"Failed to load config from {config_path}: {e}")
            # Return default config - minimal cooldowns for instant fallback
            return {
                "free_only_mode": True,
                "routing": {
                    "default_cooldown_seconds": 0.5,
                    "rate_limit_cooldown_seconds": 5,
                },
            }

    def _plan_policy_dispatch(self, candidates, features):
        """#1413: plan the routing-policy ordering. Returns None when inert.

        Default-off via ``L4_POLICY_DISPATCH``. Anything unexpected degrades to
        None, which means the existing candidate order stands.
        """
        try:
            from proxy_app.routing.policy_dispatch import (
                plan_dispatch,
                policy_dispatch_enabled,
            )

            if not policy_dispatch_enabled():
                return None
            from proxy_app.routing.routing_policy import load_routing_policy

            policy = load_routing_policy(
                os.path.join(
                    os.path.dirname(self.config_path), "routing_policy.yaml"
                )
            )
            category = getattr(getattr(features, "task_class", None), "value", None)
            return plan_dispatch(
                [(c.provider, c.model) for c in candidates],
                category,
                policy,
                enabled=True,
            )
        except Exception as exc:
            logger.debug(
                "policy dispatch skipped: %s: %s", type(exc).__name__, exc
            )
            return None

    def _initialize_components(self):
        """Initialize all router components."""
        self._initialize_search_providers()
        self._initialize_virtual_models()
        self._load_new_virtual_models()  # NEW: Load from config/virtual_models.yaml
        self._load_aliases()  # NEW: Load aliases from config/aliases.yaml
        logger.info(f"Router initialized with FREE_ONLY_MODE={self.free_only_mode}")

    def _load_new_virtual_models(self):
        """Load virtual models from config/virtual_models.yaml."""
        # Test isolation: unit tests build their own mock router_models configs
        # and must not have the repo's real virtual_models.yaml merged over
        # them (it would inject real provider chains and break hermetic tests).
        if os.getenv("SKIP_REAL_VIRTUAL_MODELS", "false").lower() == "true":
            logger.info("SKIP_REAL_VIRTUAL_MODELS=true — not loading config/virtual_models.yaml")
            return
        root_dir = Path(__file__).resolve().parent.parent.parent
        vm_path = root_dir / "config" / "virtual_models.yaml"

        if vm_path.exists():
            try:
                with open(vm_path, "r"):
                    data = load_yaml_cached(str(vm_path), {}) or {}
                    new_models = data.get("virtual_models", {})
                    # Convert new format to internal format if needed, or just merge
                    # The internal format expects a dictionary of model_id -> config
                    # The new format is model_id -> {description, fallback_chain, settings}
                    # The old format used 'candidates' instead of 'fallback_chain'.
                    # We can normalize this.
                    for model_id, model_cfg in new_models.items():
                        if "fallback_chain" in model_cfg:
                            # Map fallback_chain to candidates for compatibility
                            model_cfg["candidates"] = model_cfg["fallback_chain"]
                        self.virtual_models[model_id] = model_cfg

                logger.info(f"Loaded {len(new_models)} virtual models from {vm_path}")

                providers_cfg = data.get("providers", {})
                reset_windows = {}
                for prov_name, prov_cfg in providers_cfg.items():
                    rw = prov_cfg.get("reset_window")
                    if rw and isinstance(rw, dict):
                        reset_windows[prov_name] = rw
                if reset_windows:
                    self.rate_limiter.configure_reset_windows(reset_windows)
            except Exception as e:
                logger.error(f"Failed to load virtual models: {e}")
        else:
            logger.warning(f"Virtual models config not found at {vm_path}")

    def _load_aliases(self):
        """Load virtual model aliases from config/aliases.yaml."""
        # Use path relative to this file to be CWD-independent
        root_dir = Path(__file__).resolve().parent.parent.parent
        alias_path = root_dir / "config" / "aliases.yaml"

        self.aliases = {}
        if alias_path.exists():
            try:
                with open(alias_path, "r"):
                    data = load_yaml_cached(str(alias_path), {}) or {}
                    self.aliases = data.get("aliases", {})
                logger.info(f"Loaded {len(self.aliases)} aliases from {alias_path}")
            except Exception as e:
                logger.error(f"Failed to load aliases: {e}")
        else:
            logger.warning(f"Alias config not found at {alias_path}")

    def _resolve_alias(self, model_id: str) -> List[Dict[str, str]]:
        """Resolve a model alias to a list of candidate dicts."""
        if model_id in self.aliases:
            return self.aliases[model_id].get("candidates", [])
        return []

    def _initialize_search_providers(self):
        """Initialize search providers."""
        search_config = self.config.get("search", {})
        provider_configs = search_config.get("providers", [])

        for provider_cfg in provider_configs:
            name = provider_cfg.get("name")
            enabled = provider_cfg.get("enabled", False)

            if not enabled:
                continue

            config = SearchProviderConfig(
                name=name,
                enabled=enabled,
                priority=provider_cfg.get("priority", 1),
                free_tier_only=provider_cfg.get("free_only", True),
                paid_available=provider_cfg.get("paid_available", False),
            )

            # Get API key from environment
            env_var_map = {
                "brave": "BRAVE_API_KEY",
                "tavily": "TAVILY_API_KEY",
                "exa": "EXA_API_KEY",
                "jina": "JINA_API_KEY",
            }

            # Get API key(s) from environment
            env_var = env_var_map.get(name, "")
            api_keys = []

            # Check for multiple API keys (TAVILY_API_KEY_1, TAVILY_API_KEY_2, etc.)
            if env_var:
                for i in range(1, 10):  # Check up to 9 keys
                    key_env = f"{env_var}_{i}" if i > 1 else env_var
                    key = os.getenv(key_env)
                    if key:
                        api_keys.append(key)

            # Register keys with telemetry and initialize providers
            if api_keys:
                try:
                    from rotator_library.telemetry import get_telemetry_manager

                    telemetry = get_telemetry_manager()

                    if name == "brave":
                        for key in api_keys:
                            telemetry.register_search_api_key(
                                "brave", key, monthly_allowance=2000
                            )
                        self.search_providers[name] = BraveSearchProvider(
                            config, api_keys
                        )
                    elif name == "tavily":
                        for key in api_keys:
                            telemetry.register_search_api_key(
                                "tavily", key, monthly_allowance=1000
                            )
                        self.search_providers[name] = TavilySearchProvider(
                            config, api_keys
                        )
                    elif name == "exa":
                        for key in api_keys:
                            telemetry.register_search_api_key(
                                "exa", key, monthly_allowance=1000
                            )
                        self.search_providers[name] = ExaSearchProvider(
                            config, api_keys
                        )
                    elif name == "jina":
                        for key in api_keys:
                            telemetry.register_search_api_key(
                                "jina", key, monthly_allowance=1000000
                            )
                        self.search_providers[name] = JinaSearchProvider(
                            config, api_keys
                        )
                except ImportError:
                    # Fallback if telemetry not available
                    logger.warning("Telemetry not available, skipping credit tracking")
                    if name == "brave":
                        self.search_providers[name] = BraveSearchProvider(
                            config, api_keys
                        )
                    elif name == "tavily":
                        self.search_providers[name] = TavilySearchProvider(
                            config, api_keys
                        )
                    elif name == "exa":
                        self.search_providers[name] = ExaSearchProvider(
                            config, api_keys
                        )
                    elif name == "jina":
                        self.search_providers[name] = JinaSearchProvider(
                            config, api_keys
                        )
            elif name == "duckduckgo":
                # DuckDuckGo doesn't require API key
                self.search_providers[name] = DuckDuckGoSearchProvider(config, None)
            elif name == "jina":
                # Jina works without API key (20 RPM), better with key (500 RPM)
                self.search_providers[name] = JinaSearchProvider(config, [])
            else:
                logger.warning(f"No API keys found for search provider: {name}")

        logger.info(f"Initialized {len(self.search_providers)} search providers")

    def _initialize_virtual_models(self):
        """Initialize virtual router models."""
        self.virtual_models = self.config.get("router_models", {})
        logger.info(f"Initialized {len(self.virtual_models)} virtual models")

    def get_virtual_model_names(self) -> List[str]:
        """Get list of virtual model names."""
        return list(self.virtual_models.keys())

    # ----- Phase 2.A: cache-aware retry + prefix-cache affinity -----

    def _estimate_input_tokens(self, request: Dict[str, Any]) -> int:
        """Cheap token estimate. ponytail: char/4*1.2 heuristic, sub-ms,
        no resident tokenizer (954MB VPS can't afford tiktoken model load).
        Replace with tiktoken if a tokenizer is added in the future."""
        try:
            return int(len(json.dumps(request.get("messages", []))) * 0.3)
        except (TypeError, ValueError):
            return 0

    def _prefix_hash(self, request: Dict[str, Any]) -> Optional[str]:
        """Stable hash over the cacheable prefix of a request. We hash the
        first 8K chars of concatenated system-role message contents plus the
        JSON-serialized tools array. Stable blocks (system prompt, tool
        schemas) are what Anthropic/OpenAI prompt-cache hangs off, so the
        prefix hash is the unit of cache affinity. Returns None when there
        is no stable prefix (no system msg, no tools)."""
        import hashlib

        parts: List[str] = []
        for m in request.get("messages", []):
            if m.get("role") == "system":
                c = m.get("content")
                if isinstance(c, str):
                    parts.append(c[:8192])
                elif isinstance(c, list):
                    # Concatenate text blocks only.
                    for blk in c:
                        if isinstance(blk, dict) and blk.get("type") == "text":
                            parts.append(str(blk.get("text", ""))[:8192])
        tools = request.get("tools")
        if tools:
            try:
                parts.append(json.dumps(tools, sort_keys=True)[:8192])
            except (TypeError, ValueError):
                pass
        if not parts:
            return None
        return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]

    def _prompt_cache_lookup(
        self, prefix_hash: str
    ) -> Optional[Tuple[str, str]]:
        """Look up the (provider, model) that last returned a cache hit for
        this prefix hash, within the cache TTL window. Returns None when cold
        or expired. ponytail: read-only sqlite query; add an LRU in-memory
        cache if this lookup becomes a hot path under concurrency."""
        import sqlite3
        import time

        db_path = os.environ.get(
            "TELEMETRY_DB_PATH", "/dev/shm/telemetry.db"
        )
        if not os.path.exists(db_path):
            return None
        try:
            conn = sqlite3.connect(db_path, timeout=0.2)
            cur = conn.cursor()
            # Anthropic 5min default, Gemini 3-5min, OpenAI 1hr. 300s is the
            # conservative floor.
            # #387: several rows can match one prefix hash; the newest one is
            # the only defensible answer without an ORDER BY.
            cur.execute(
                "SELECT provider, model, last_seen_ts FROM prefix_cache_state "
                "WHERE prefix_hash = ? AND last_seen_ts > ? "
                "ORDER BY last_seen_ts DESC LIMIT 1",
                (prefix_hash, time.time() - 300),
            )
            row = cur.fetchone()
            conn.close()
            if row:
                return (row[0], row[1])
        except sqlite3.Error:
            pass
        return None

    def max_retries_for(
        self,
        provider: str,
        model: str,
        request: Dict[str, Any],
        request_id: str,
    ) -> int:
        """Per-candidate dynamic retry budget. Replaces hardcoded
        MAX_UPSTREAM_RETRIES for the inner retry loop.

        Goal: cache warm -> retry harder (cache_read is 0.1x-0.5x base input,
        so a warm retry is nearly free). Cache cold + paid + slow TTFT ->
        fallback to next candidate fast. The deployment config value
        ``routing.max_retries_per_candidate`` is the hard upper bound (#384).

        ponytail:=[
          base = 2                                  # current default
          cache warm (cached_tokens>0 last req) -> +2
          free provider (cost ratio <0.5/Mtok)   -> +1
          TTFT >15s AND has alt in fallback chain -> -1
          penalty_score >5                        -> -1
          >120K input tokens estimated            -> -1  # latency compounds
          clamp [1, 4]
        ]
        """
        configured_max = max(0, getattr(
            self, "max_retries_per_candidate", MAX_UPSTREAM_RETRIES
        ))
        base = min(configured_max, MAX_UPSTREAM_RETRIES)

        # Cache-warm bonus: look up prefix hash for this request.
        ph = self._prefix_hash(request)
        if ph is not None:
            cached = self._prompt_cache_lookup(ph)
            if cached and cached[0] == provider and cached[1] == model:
                base += 2

        # Free-provider bonus: cost ratio <0.5/Mtok. Provider-level free_tier
        # OR model listed in free_tier_models (model-specific list must
        # actually contain the routed model, not just be non-empty).
        provider_cfg = self.config.get("providers", {}).get(provider, {})
        free_models = provider_cfg.get("free_tier_models") or []
        if provider_cfg.get("free_tier") or model in free_models:
            base += 1

        # TTFT penalty: if avg TTFT for (p, m) is >15s and chain is multi,
        # drop a retry to fallback faster.
        try:
            metrics = self._get_metrics(provider, model)
            # ewma_latency_ms is the metric we have; approximate TTFT proxy
            # when dedicated TTFT metric is absent.
            if (
                metrics.ewma_latency_ms > 0
                and metrics.ewma_latency_ms > 15000
            ):
                base -= 1
        except Exception:
            pass

        # Penalty score: heavy recent penalty -> fallback faster.
        try:
            penalty = self.penalty_store.get_penalty(provider, model)
            if penalty > 5.0:
                base -= 1
        except Exception:
            pass

        # Long context: latency compounds >120K.
        if self._estimate_input_tokens(request) > 120_000:
            base -= 1

        return max(0, min(configured_max, 4, base))

    # ----- end Phase 2.A helpers -----

    def _get_metrics(self, provider: str, model: str) -> ProviderMetrics:
        """Get or create metrics for provider/model pair."""
        key = (provider, model)
        if key not in self.provider_metrics:
            self.provider_metrics[key] = ProviderMetrics()
        return self.provider_metrics[key]

    async def _classify_error(
        self, error: Exception
    ) -> Tuple[ErrorCategory, Optional[int]]:
        """Classify error and determine retry behavior."""
        error_str = str(error).lower()

        # #756: HTTP status codes take precedence over message keywords.
        # A 404 was previously misclassified as RATE_LIMIT when the message
        # contained a keyword like "limit"/"capacity", causing ~30s of
        # pointless retries for a model that is simply gone. Status-code
        # checks are unambiguous; keywords remain the fallback for errors
        # without a real HTTP response (wrapped exceptions, etc.).
        status_code = getattr(error, "status_code", None)
        if status_code is not None:
            try:
                status_code = int(status_code)
            except (TypeError, ValueError):
                status_code = None
        if status_code is not None:
            if status_code == 404:
                # Model/provider gone — skip immediately, never retry.
                return ErrorCategory.PROVIDER_ERROR, None
            if status_code == 402:
                # Payment required: the key has no credit for this provider.
                # Permanent, so never retry it as a transient fault.
                return ErrorCategory.PROVIDER_ERROR, None
            if status_code == 429:
                retry_after = _retry_after_from_error(error)
                return ErrorCategory.RATE_LIMIT, (
                    retry_after if retry_after is not None else 10
                )
            if status_code in (500, 501, 502, 503, 504):
                return ErrorCategory.TRANSIENT, None
            if status_code in (401, 403):
                return ErrorCategory.AUTH_ERROR, None
            if status_code == 400:
                return ErrorCategory.INVALID_REQUEST, None
            if status_code == 422:
                return ErrorCategory.INVALID_REQUEST, None

        # Rate limit and usage/quota errors (includes GLM-specific patterns)
        if any(
            keyword in error_str
            for keyword in [
                "rate_limit",
                "too many requests",
                "429",
                "quota",
                "usage",
                "exceeded",
                "exhausted",
                "limit",
                "daily",
                "insufficient",
                "1302",  # GLM-specific concurrency/usage error code
                "concurrency",
                "resource_exhausted",
                "capacity",
            ]
        ):
            retry_after = _retry_after_from_error(error)
            return ErrorCategory.RATE_LIMIT, (
                retry_after if retry_after is not None else 10
            )

        # Authentication errors
        if any(
            keyword in error_str
            for keyword in [
                "unauthorized",
                "invalid_api_key",
                "api_key_invalid",
                "invalid api key",
                "api key not valid",
                "authentication credentials",
                "unauthenticated",
                "access token",
                "401",
                "403",
            ]
        ):
            return ErrorCategory.AUTH_ERROR, None

        # Transient errors (including 500 - server errors should retry)
        if any(
            keyword in error_str
            for keyword in ["timeout", "connection", "503", "502", "504", "500"]
        ):
            return ErrorCategory.TRANSIENT, None

        # Invalid request
        if any(keyword in error_str for keyword in ["bad request", "invalid", "400"]):
            return ErrorCategory.INVALID_REQUEST, None

        # Missing model errors - should try next provider (check lowercase for truncated errors)
        if any(
            keyword in error_str.lower()
            for keyword in [
                "model not found",
                "does not exist",
                "does not ex",
                "not found",
                "404",
                "not supported",
                "unsupported model",
            ]
        ):
            return ErrorCategory.PROVIDER_ERROR, None

        # Default to provider error (fall through to try next provider)
        return ErrorCategory.PROVIDER_ERROR, None

    def _publish_retry_cooldown(
        self, provider: str, model: str, wait_seconds: float
    ) -> None:
        """Publish a cooldown before the router waits, so siblings see it.

        The inner retry loop sleeps on a transient/429 error. Without this the
        shared health state only learns about the failure after the last
        attempt, so concurrent requests keep dispatching to a provider we
        already know is throttled (#384). Idempotent: it only extends.
        """
        if wait_seconds <= 0:
            return
        metrics = self._get_metrics(provider, model)
        until = time.time() + float(wait_seconds)
        if until > metrics.cooldown_until:
            metrics.cooldown_until = until

    async def _apply_error_cooldown(
        self,
        provider: str,
        model: str,
        error_category: ErrorCategory,
        retry_after: Optional[int],
        error_text: str,
    ) -> None:
        """Apply cooldown/blocking decisions based on classified errors."""
        if error_category == ErrorCategory.RATE_LIMIT:
            # Usage caps (the allowance is spent) vs temporary throttling.
            # Concurrency and rate-limit wording must not become a usage-cap
            # block, or one busy minute looks like an exhausted provider (#378).
            reason = (
                REASON_USAGE_CAP
                if quota_exhaustion_text(error_text)
                else REASON_RATE_LIMIT
            )
            # The per-key execution path already recorded the hit against the
            # exact key. Do not duplicate it as an aggregate, provider-wide
            # block when sibling keys can still serve the request.
            multi_key = self._has_multiple_api_keys(provider)
            if not multi_key:
                await self.rate_limiter.record_rate_limit_hit(
                    provider,
                    model,
                    retry_after=float(retry_after or 0.5),
                    reason=reason,
                )
            metrics = self._get_metrics(provider, model)
            if not multi_key:
                metrics.cooldown_until = time.time() + float(retry_after or 0.5)
            # Only a real usage cap goes in the ledger. A bare 429 is a
            # throttle: recording it as exhaustion would drop a merely busy
            # provider for the rest of the day (#378, #1470).
            if reason == REASON_USAGE_CAP:
                self._ledger().record_429(
                    provider,
                    model,
                    retry_after_s=float(retry_after) if retry_after else None,
                )
        elif error_category == ErrorCategory.AUTH_ERROR:
            metrics = self._get_metrics(provider, model)
            metrics.cooldown_until = time.time() + 60  # Auth errors take longer to fix
        elif error_category == ErrorCategory.TRANSIENT:
            metrics = self._get_metrics(provider, model)
            metrics.cooldown_until = time.time() + 0.5  # Instant retry for transient

    def _extract_requirements(self, request: Dict[str, Any]) -> CapabilityRequirements:
        """Extract capability requirements from request."""
        req = CapabilityRequirements()

        # Check for tools/functions
        if "tools" in request or "functions" in request:
            req.needs_tools = True

        # Check for vision (image content)
        messages = request.get("messages", [])
        for message in messages:
            if isinstance(message.get("content"), list):
                for content_item in message["content"]:
                    if (
                        isinstance(content_item, dict)
                        and content_item.get("type") == "image_url"
                    ):
                        req.needs_vision = True
                        break

        # Check for structured output
        if "response_format" in request and request["response_format"] != {
            "type": "text"
        }:
            req.needs_structured_output = True

        # Check streaming
        req.streaming = request.get("stream", False)

        # Check MoE mode
        model = request.get("model", "")
        if model in self.virtual_models and self.virtual_models[model].get("moe_mode"):
            req.moe_mode = True

        # Check for search indicators in prompt
        last_message = messages[-1] if messages else {}
        if isinstance(last_message.get("content"), str):
            content = last_message["content"].lower()
            search_indicators = [
                "latest",
                "recent",
                "current",
                "news",
                "shopping",
                "best",
                "top",
                "compare",
                "vs",
                "sources",
                "citations",
                "search",
                "web search",
                "look up",
                "lookup",
            ]
            req.search_requested = any(
                indicator in content for indicator in search_indicators
            )

        # Estimate context size for routing decisions (char/4 heuristic + 20% headroom).
        # ponytail: char/4 is a conservative estimator; sub-ms cost, sufficient
        # for routing decisions. Replace with tiktoken if tokenizer available later.
        all_content: list[str] = []
        for msg in messages:
            if isinstance(msg.get("content"), str):
                all_content.append(msg["content"])
            elif isinstance(msg.get("content"), list):
                for item in msg["content"]:
                    if isinstance(item, dict) and item.get("type") == "text":
                        all_content.append(item.get("text", ""))
            # #380: assistant tool-call arguments are part of the prompt the
            # upstream has to fit into its context window.
            for tool_call in msg.get("tool_calls") or []:
                if not isinstance(tool_call, dict):
                    continue
                arguments = (tool_call.get("function") or {}).get("arguments")
                if isinstance(arguments, str):
                    all_content.append(arguments)
                elif arguments is not None:
                    try:
                        all_content.append(json.dumps(arguments, sort_keys=True))
                    except (TypeError, ValueError):
                        pass
        # #380: tool/function schemas are sent on every request and can be tens
        # of KB; the old estimator ignored them completely.
        for schema_key in ("tools", "functions"):
            schema = request.get(schema_key)
            if schema:
                try:
                    all_content.append(json.dumps(schema, sort_keys=True))
                except (TypeError, ValueError):
                    pass
        estimated_input = int(sum(len(c) for c in all_content) / 4 * 1.2)
        # #380: the upstream must hold the reply as well as the prompt. A caller
        # max_tokens that pushes input+output past the window is rejected at
        # admission instead of costing an upstream 400 after dispatch.
        allowance = request.get("max_tokens") or request.get("max_completion_tokens")
        if isinstance(allowance, int) and allowance > 0:
            estimated_input += allowance
        req.min_context_tokens = estimated_input

        return req

    @staticmethod
    def _fits_context_window(estimated_tokens: int, limit: int) -> bool:
        """Inclusive fit: a request exactly at the limit is admitted (#380)."""
        return estimated_tokens <= limit

    def _model_context_limit(
        self, provider: str, model: str, provider_caps: Dict[str, Any]
    ) -> int:
        """Return the smallest defensible context window for provider/model.

        A provider-family cap is an upper bound, not the model's window: Groq's
        family cap is 131072 while ``llama-3.1-8b-instant`` is 8192, so using
        the family value admits requests the model must reject upstream (#380).

        Priority: the catalogue's per-model ``context`` (measured), then the
        provider adapter's model table, then the family cap as a last resort.
        """
        cache = getattr(self, "_model_ctx_cache", None)
        if cache is None:
            cache = self._model_ctx_cache = {}
        key = (provider, model)
        if key in cache:
            return cache[key]

        limit: Optional[int] = None
        entry = self._providers_db_entries().get(provider, {})
        for candidate_model in entry.get("free_models") or []:
            if not isinstance(candidate_model, dict):
                continue
            model_id = str(candidate_model.get("id") or "")
            if not model_id:
                continue
            if model_id != model and model_id.split("/")[-1] != model.split("/")[-1]:
                continue
            context = candidate_model.get("context")
            if isinstance(context, int) and context > 0:
                limit = context
                break

        if limit is None:
            try:
                from .provider_adapter import ProviderAdapterFactory

                adapter = ProviderAdapterFactory.create_adapter(provider, model_list=[model])
                caps = adapter.get_model_capabilities(model.split("/")[-1])
                if caps is not None and caps.max_context_tokens:
                    limit = int(caps.max_context_tokens)
            except Exception as exc:
                logger.debug(f"model context lookup failed for {provider}/{model}: {exc}")

        if limit is None:
            family_cap = (provider_caps.get(provider, {}) or {}).get("max_context_tokens")
            limit = int(family_cap) if isinstance(family_cap, int) and family_cap > 0 else 8192

        cache[key] = limit
        return limit

    async def _get_candidates(
        self, model_id: str, requirements: CapabilityRequirements
    ) -> List[ProviderCandidate]:
        """Get candidate providers for the requested model."""
        candidates = []
        # #381: recorded so the caller can explain a no-fit chain instead of
        # dispatching a candidate that already failed the context check.
        self._last_oversized: list = []

        if model_id in self.virtual_models:
            # Virtual model - get configured candidates
            virtual_cfg = self.virtual_models[model_id]
            # Support both 'candidates' (old) and 'fallback_chain' (new) keys
            chain = virtual_cfg.get("fallback_chain", virtual_cfg.get("candidates", []))

            # Apply telemetry-aware intelligent ranking if enabled
            if virtual_cfg.get("auto_order", False):
                try:
                    scored = self.scoring_engine.rank_models_for_virtual(
                        model_id,
                        [
                            (candidate["provider"], candidate["model"])
                            for candidate in chain
                        ],
                    )
                    score_map = {
                        (score.provider, score.model): idx
                        for idx, score in enumerate(scored)
                    }
                    chain = sorted(
                        chain,
                        key=lambda candidate: score_map.get(
                            (candidate["provider"], candidate["model"]),
                            len(score_map),
                        ),
                    )
                except Exception as exc:
                    # #1122: keep the static chain. It is generated by
                    # scripts/reorder_chains.py, which already blends quality
                    # (W_QUALITY) with telemetry -- strictly better than a
                    # second, conflicting ordering policy on the error path.
                    logger.warning(
                        f"Telemetry-aware scoring failed for {model_id}; keeping static chain order: {exc}"
                    )

            # ponytail: penalty sort — healthiest first, penalized last. Never removes;
            # just reorders. Disabled if PENALTY_ENABLED=0. Additive on top of auto_order.
            # Global lock on penalty_store._lock; fine for our candidate-count (~5-10).
            if os.environ.get("PENALTY_ENABLED", "1") != "0":
                try:
                    from .penalty_store import PenaltyStore
                    pairs = [(c["provider"], c["model"]) for c in chain]
                    scored = PenaltyStore.get().score_chain(pairs)
                    # scored is sorted ASC by penalty (healthiest first).
                    score_index = {(p, m): i for i, (p, m, _s) in enumerate(scored)}
                    chain = sorted(
                        chain,
                        key=lambda c: score_index.get((c["provider"], c["model"]), len(score_index)),
                    )
                except Exception as exc:
                    logger.debug(f"penalty sort skipped for {model_id}: {exc}")

            _oversized: list[tuple[str, str, int]] = []

            # ponytail: #813 fast-skip — remove dead providers before iterating.
            # Uses cached dead_providers.yaml; O(n) over chain (~10 entries).
            chain = [c for c in chain if not _is_dead_candidate(c.get("provider",""), c.get("model",""))]

            for candidate_cfg in chain:
                # Check FREE_ONLY_MODE restrictions
                if self.free_only_mode and not candidate_cfg.get(
                    "free_tier_only", True
                ):
                    continue

                # Check forbidden providers
                forbidden = self.config.get("safety", {}).get(
                    "forbidden_providers_under_free_mode", []
                )
                if self.free_only_mode and candidate_cfg["provider"] in forbidden:
                    continue

                # Check conditions (NEW)
                if not await self._check_conditions(
                    candidate_cfg, candidate_cfg["provider"], candidate_cfg["model"]
                ):
                    continue

                # Context-size pre-filter. Skip providers that can't fit
                # the request, falling back to the largest-cap one later.
                # ponytail: char/4 heuristic, sub-ms, no resident tokenizer.
                # Replace with tiktoken if tokenizer added later (ceiling:
                # needs a model file loaded in memory).
                _caps = _load_provider_caps()
                _max_ctx = self._model_context_limit(
                    candidate_cfg["provider"], candidate_cfg["model"], _caps
                )
                if not self._fits_context_window(
                    requirements.min_context_tokens, _max_ctx
                ):
                    _oversized.append(
                        (candidate_cfg["provider"], candidate_cfg["model"], _max_ctx)
                    )
                    logger.info(
                        f"[{model_id}] context-size skip "
                        f"{candidate_cfg["provider"]}/{candidate_cfg["model"]}: "
                        f"req est {requirements.min_context_tokens} > cap {_max_ctx}"
                    )
                    continue

                candidate = ProviderCandidate(
                    provider=candidate_cfg["provider"],
                    model=candidate_cfg["model"],
                    priority=candidate_cfg.get("priority", 5),
                    capabilities=set(candidate_cfg.get("capabilities", [])),
                    fallback_only=candidate_cfg.get("fallback_only", False),
                    role=candidate_cfg.get("role"),
                    search_enabled=candidate_cfg.get("search_enabled", False),
                    rate_limits=self._compute_rate_limits(
                        candidate_cfg["provider"],
                        candidate_cfg["model"],
                        candidate_cfg,
                    ),
                )

                if candidate.matches_requirements(requirements):
                    candidates.append(candidate)

            # #381: never reinstate an oversized candidate. Dispatching a
            # request the provider cannot hold only burns an upstream call and
            # returns a provider-side 400. The caller turns an empty result
            # into a 400 naming the estimate and the largest cap seen.
            self._last_oversized = list(_oversized)
            if _oversized:
                logger.warning(
                    f"[{model_id}] all {len(_oversized)} chain steps exceeded "
                    f"context window ({requirements.min_context_tokens} tokens); "
                    f"returning no candidates (#381)"
                )
        else:
            # Direct model reference - parse provider/model format
            if "/" in model_id:
                provider, model = model_id.split("/", 1)
                if self._is_provider_allowed_in_free_mode(provider):
                    candidates.append(
                        ProviderCandidate(provider=provider, model=model, priority=5)
                    )
            else:
                # Use model registry to find supporting providers
                providers = self.model_registry.get_providers(model_id)

                if providers:
                    for provider_name in providers:
                        if not self._is_provider_allowed_in_free_mode(provider_name):
                            continue
                        candidates.append(
                            ProviderCandidate(
                                provider=provider_name, model=model_id, priority=5
                            )
                        )
                else:
                    # Fallback to hardcoded providers if registry has no match
                    for provider_name in [
                        "groq",
                        "gemini",
                        "g4f",
                        "g4f_ollama",
                        "g4f_pollinations",
                        "g4f_nvidia",
                        "g4f_gemini",
                        "g4f_groq",
                    ]:
                        if not self._is_provider_allowed_in_free_mode(provider_name):
                            continue
                        candidates.append(
                            ProviderCandidate(
                                provider=provider_name, model=model_id, priority=5
                            )
                        )

        # Remove repeated upstream pairs before the fallback loop. Virtual-model
        # aliases and registry fallback paths can contribute the same pair more
        # than once; first-seen metadata and priority remain authoritative.
        unique_candidates = []
        seen_pairs = set()
        for candidate in candidates:
            pair = (candidate.provider, candidate.model)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            unique_candidates.append(candidate)

        # Sort by priority
        unique_candidates.sort(key=lambda c: c.priority)
        return unique_candidates

    def _should_perform_search(self, requirements: CapabilityRequirements) -> bool:
        """Determine if search should be performed."""
        if not self.search_providers:
            return False

        search_config = self.config.get("search", {})
        if (
            not search_config.get("default_enabled", False)
            and not requirements.search_requested
        ):
            return False

        return True

    def _determine_search_tier(
        self, query: str, messages: Optional[List[Dict[str, Any]]] = None
    ) -> str:
        """Determine appropriate search tier based on query complexity."""
        query_lower = query.lower()

        # Research tier indicators - deep investigation needed
        research_indicators = [
            "research",
            "comprehensive analysis",
            "detailed report",
            "in-depth",
            "systematic review",
            "meta-analysis",
            "literature review",
            "white paper",
            "case study",
            "comparative study",
            "benchmark",
            "evaluation framework",
        ]

        # Advanced tier indicators - more than basic facts
        advanced_indicators = [
            "current events",
            "latest news",
            "recent developments",
            "breaking",
            "this week",
            "this month",
            "2024",
            "2025",
            "analysis",
            "compare",
            "pros and cons",
            "advantages",
            "disadvantages",
            "market trends",
            "industry outlook",
            "competitive landscape",
            "technical specifications",
        ]

        # Check if query is from coding context
        coding_indicators = [
            "code",
            "programming",
            "bug",
            "error",
            "function",
            "api",
            "library",
            "framework",
            "documentation",
            "syntax",
            "implementation",
            "algorithm",
        ]

        is_coding = any(ind in query_lower for ind in coding_indicators)
        needs_research = any(ind in query_lower for ind in research_indicators)
        needs_advanced = any(ind in query_lower for ind in advanced_indicators)

        # Check message history for context
        if messages and len(messages) > 0:
            for msg in messages[-3:]:  # Check last 3 messages for context
                if isinstance(msg.get("content"), str):
                    content = msg["content"].lower()
                    if any(ind in content for ind in research_indicators):
                        needs_research = True
                    if any(ind in content for ind in coding_indicators):
                        is_coding = True

        # Determine tier
        if needs_research:
            # Coding queries usually don't need full research, use mini
            return "research_mini" if is_coding else "research_pro"
        elif needs_advanced:
            return "advanced"
        else:
            return "basic"

    async def search(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """Run a search through the configured providers (#1123).

        Unlike the chat path this bypasses `_should_perform_search`: the caller
        asked for a search explicitly, so the per-request opt-in gate does not
        apply. Providers are still tried in priority order with cooldowns.
        """
        results = await self._perform_search(query, force=True)
        return results[: max(0, max_results)]

    async def _perform_search(
        self,
        query: str,
        messages: Optional[List[Dict[str, Any]]] = None,
        force: bool = False,
    ) -> List[Dict[str, Any]]:
        """Perform search using available providers with intelligent tier selection."""
        if not force and not self._should_perform_search(CapabilityRequirements()):
            return []

        # Determine search tier
        search_tier = self._determine_search_tier(query, messages)
        logger.info(f"Selected search tier: {search_tier} for query: {query[:50]}...")

        # Get sorted providers by priority (now: tavily -> brave -> duckduckgo)
        available_providers = [
            p
            for p in self.search_providers.values()
            if p.is_available(self.free_only_mode) and p.metrics.is_healthy()
        ]
        available_providers.sort(key=lambda p: p.config.priority)

        for provider in available_providers:
            provider_name = provider.config.name

            try:
                # Tavily supports tier selection
                if provider_name == "tavily" and hasattr(provider, "search"):
                    results = await provider.search(
                        query, max_results=5, search_type=search_tier
                    )
                    logger.info(f"Search successful via Tavily ({search_tier})")
                    return results

                # Brave and DuckDuckGo only support basic search
                elif provider_name in ["brave", "duckduckgo"]:
                    # If we wanted research/advanced but only have basic providers left
                    if (
                        search_tier in ["research_pro", "research_mini"]
                        and provider_name == "brave"
                    ):
                        logger.info(
                            "Falling back to Brave web search (research tier not available)"
                        )

                    results = await provider.search(query, max_results=5)
                    logger.info(f"Search successful via {provider_name}")
                    return results

            except Exception as e:
                logger.warning(f"Search via {provider_name} failed: {e}")
                provider.metrics.record_error()
                provider.metrics.set_cooldown(60)

                # If Tavily failed due to credits, try next provider immediately
                if provider_name == "tavily" and (
                    "credits" in str(e).lower() or "quota" in str(e).lower()
                ):
                    logger.info(
                        "Tavily credits exhausted, falling back to next provider"
                    )
                    continue

        logger.warning("All search providers failed or have no credits")
        return []

    def _format_search_results(self, results: List[Dict[str, Any]]) -> str:
        """Format search results for prompt injection."""
        if not results:
            return ""

        formatted = "\n\n<search_results>\n"
        for i, result in enumerate(results, 1):
            formatted += f"[{i}] {result.get('title', 'No title')}\n"
            formatted += f"URL: {result.get('url', 'No URL')}\n"
            desc = result.get("description") or result.get("content", "")
            if desc:
                formatted += f"Description: {desc[:200]}...\n"
            formatted += "\n"
        formatted += "</search_results>\n"

        return formatted

    async def execute_moe(
        self, router_cfg: Dict[str, Any], request: Dict[str, Any], request_id: str
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Execute MoE (Mixture of Experts) mode."""
        max_experts = router_cfg.get("max_experts", 3)
        aggregator_model = router_cfg.get(
            "aggregator_model", "groq/llama-3.3-70b-versatile"
        )

        # Get all candidates and use first N as experts (simpler than filtering by role)
        all_candidates = await self._get_candidates(
            request.get("model", ""), self._extract_requirements(request)
        )

        # Use first N candidates as experts (already sorted by priority)
        expert_candidates = list(all_candidates)[:max_experts]

        if not expert_candidates:
            raise ValueError("No expert candidates available for MoE mode")

        logger.info(f"MoE mode: Running {len(expert_candidates)} experts")

        # Execute experts in parallel
        expert_tasks = []
        for i, candidate in enumerate(expert_candidates):
            expert_request = request.copy()
            expert_request["model"] = f"{candidate.provider}/{candidate.model}"
            expert_request["stream"] = False  # Non-streaming for experts

            task = asyncio.create_task(
                self._execute_single_candidate(
                    candidate, expert_request, f"{request_id}-expert-{i}"
                ),
                name=f"expert-{i}-{candidate.provider}",
            )
            expert_tasks.append((candidate, task))

        expert_results = []
        for candidate, task in expert_tasks:
            try:
                result = await task
                expert_results.append(
                    {
                        "provider": candidate.provider,
                        "model": candidate.model,
                        "role": getattr(candidate, "role", None),
                        "output": result["choices"][0]["message"]["content"]
                        if result.get("choices")
                        else "",
                    }
                )
            except Exception as e:
                logger.error(f"Expert {candidate.provider} failed: {e}")
                expert_results.append(
                    {
                        "provider": candidate.provider,
                        "model": candidate.model,
                        "role": getattr(candidate, "role", None),
                        "error": str(e),
                    }
                )

        # Prepare aggregator prompt
        aggregator_messages = [
            {
                "role": "system",
                "content": "You are an expert aggregator synthesizing responses from multiple AI experts. "
                "Analyze the different expert opinions below and provide a comprehensive, "
                "well-reasoned synthesis. Note any disagreements and explain the consensus or "
                "majority view. If some experts failed, acknowledge this and work with "
                "the available responses.",
            },
            {
                "role": "user",
                "content": f"Original question: {request.get('messages', [{}])[-1].get('content', '')}\n\n"
                f"<expert_responses>\n"
                f"{json.dumps(expert_results, indent=2)}\n"
                f"</expert_responses>",
            },
        ]

        aggregator_request = {
            "model": aggregator_model,
            "messages": aggregator_messages,
            "stream": request.get("stream", False),
            "temperature": 0.3,  # Lower temperature for synthesis
        }

        # Execute aggregator
        provider_name, model_name = aggregator_model.split("/", 1)
        aggregator_candidates = await self._get_candidates(
            aggregator_model, self._extract_requirements(aggregator_request)
        )
        aggregator_candidate = next(
            (
                c
                for c in aggregator_candidates
                if c.provider == provider_name and c.model == model_name
            ),
            None,
        )

        if not aggregator_candidate:
            raise ValueError(f"Aggregator model {aggregator_model} not available")

        # Stream aggregator response
        if aggregator_request["stream"]:
            async for chunk in self._execute_single_candidate_stream(
                aggregator_candidate, aggregator_request, f"{request_id}-aggregator"
            ):
                yield chunk
        else:
            result = await self._execute_single_candidate(
                aggregator_candidate, aggregator_request, f"{request_id}-aggregator"
            )
            yield result

    async def _execute_single_candidate_stream(
        self, candidate: ProviderCandidate, request: Dict[str, Any], request_id: str
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Execute a single candidate (streaming)."""
        start_time = time.time()
        metrics = self._get_metrics(candidate.provider, candidate.model)
        provider_cfg = self.config.get("providers", {}).get(candidate.provider, {})
        api_key: Optional[str] = None

        try:
            # Per-candidate deep-copied payload: model override + cache strip
            # must not leak into other candidates (#386).
            request_clean = self._prepare_candidate_payload(
                request, candidate, request_id
            )

            logger.info(
                f"[{request_id}] Streaming {candidate.provider}/{candidate.model}"
            )

            # Prefer provider adapters for config-driven OpenAI-compatible routes.
            # Direct LiteLLM streaming needs explicit custom_llm_provider/api_base
            # for many free providers; adapters already normalize that metadata.
            api_base = provider_cfg.get("base_url")
            model_list = provider_cfg.get("free_tier_models", [])

            # ponytail: same-upstream reactive retry (#435 + Phase 2.A). Wraps
            # ONLY pre-stream adapter+litellm acquisition. Mid-stream errors
            # (after response starts yielding) propagate to
            # _stream_with_fallback's per-candidate catch — SSE chunks already
            # emitted, in-place retry UNSUPPORTED.
            max_tries = self.max_retries_for(candidate.provider, candidate.model, request, request_id
            )
            self._ensure_deadline(request, request_id)
            for attempt in range(max_tries + 1):
                self._assert_deadline(request, request_id)
                # #375: reject an over-budget request before it spends an RPM slot.
                await self._preflight_token_budget(
                    candidate, provider_cfg, request, None, request_id
                )
                # #374: each physical upstream call needs its own admission.
                api_key = await self._reserve_for_attempt(
                    candidate, provider_cfg, request_id, attempt
                )
                if api_key:
                    # Re-check the exact per-key bucket once the key is chosen.
                    await self._preflight_token_budget(
                        candidate, provider_cfg, request, api_key, request_id
                    )
                try:
                    try:
                        adapter = ProviderAdapterFactory.create_adapter(
                            candidate.provider,
                            api_key,
                            api_base,
                            model_list,
                            provider_cfg.get("extra_headers"),
                        )
                        response = await adapter.chat_completions(
                            request_clean, stream=True
                        )
                    except ValueError:
                        # Fallback to LiteLLM direct usage for providers without an adapter.
                        # See `build_litellm_fallback_kwargs` docstring for rationale.
                        fallback_kwargs = build_litellm_fallback_kwargs(
                            request_clean,
                            candidate.provider,
                            candidate.model,
                            api_key,
                            api_base,
                            provider_cfg.get("extra_headers"),
                        )
                        response = await litellm.acompletion(
                            **fallback_kwargs, stream=True
                        )
                    break  # Acquisition succeeded — proceed to stream.
                except ValueError:
                    # Adapter resolution itself failed (no provider adapter
                    # registered). Not retryable — re-raise to outer handler.
                    raise
                except Exception as exc:
                    category, retry_after_s = await self._classify_error(exc)
                    retryable = category in (
                        ErrorCategory.TRANSIENT,
                        ErrorCategory.RATE_LIMIT,
                    )
                    if not retryable or attempt >= max_tries:
                        raise
                    # Retry-After header (s) overrides backoff when present.
                    if retry_after_s is not None:
                        wait_ms = int(retry_after_s * 1000)
                    else:
                        wait_ms = min(UPSTREAM_RETRY_BASE_MS * (2 ** attempt), 3200)
                    logger.info(
                        f"[{request_id}] retry upstream "
                        f"attempt={attempt + 1}/{max_tries + 1} "
                        f"provider={candidate.provider} model={candidate.model} "
                        f"category={category.value} wait_ms={wait_ms} "
                        f"err={exc!r}"
                    )
                    # #384: same contract on the stream path — publish before
                    # the wait so sibling requests skip this provider.
                    remaining_ms = max(
                        0, int(self._remaining_seconds(request, request_id) * 1000)
                    )
                    self._assert_deadline(request, request_id)
                    wait_ms = min(wait_ms, remaining_ms)
                    self._publish_retry_cooldown(
                        candidate.provider, candidate.model, wait_ms / 1000.0
                    )
                    await asyncio.sleep(wait_ms / 1000.0)
                    continue

            chunk_count = 0
            # #375: streams used to reach success without any usage, so
            # record_tokens never ran. Accumulate upstream usage when the
            # provider sends it and fall back to an estimate otherwise.
            stream_input_tokens = 0
            stream_output_tokens = 0
            stream_text_chars = 0
            async for chunk in response:
                chunk_count += 1
                # Convert chunk to dict if necessary
                if hasattr(chunk, "model_dump"):
                    chunk_dict = chunk.model_dump(exclude_unset=True, exclude_none=True)
                elif hasattr(chunk, "dict"):
                    chunk_dict = chunk.dict()
                elif hasattr(chunk, "__dict__"):
                    chunk_dict = {k: v for k, v in chunk.__dict__.items() if not k.startswith("_")}
                else:
                    chunk_dict = chunk

                usage = chunk_dict.get("usage")
                if isinstance(usage, dict):
                    stream_input_tokens = int(
                        usage.get("prompt_tokens")
                        or usage.get("input_tokens")
                        or stream_input_tokens
                    )
                    stream_output_tokens = int(
                        usage.get("completion_tokens")
                        or usage.get("output_tokens")
                        or stream_output_tokens
                    )
                elif usage is not None and hasattr(usage, "prompt_tokens"):
                    stream_input_tokens = int(usage.prompt_tokens or 0)
                    stream_output_tokens = int(usage.completion_tokens or 0)

                choices = chunk_dict.get("choices") or []
                if choices:
                    delta = (choices[0] or {}).get("delta") or {}
                    content = delta.get("content")
                    if isinstance(content, str):
                        stream_text_chars += len(content)
                    elif isinstance(content, list):
                        for block in content:
                            if isinstance(block, dict):
                                stream_text_chars += len(str(block.get("text", "")))

                # Check for error in chunk
                if "error" in chunk_dict:
                    raise Exception(
                        f"Provider returned error in stream: {chunk_dict['error']}"
                    )

                yield chunk_dict

            if chunk_count == 0:
                raise Exception("Stream ended with no chunks")

            latency_ms = (time.time() - start_time) * 1000
            if stream_input_tokens == 0 and stream_output_tokens == 0:
                # No usage chunk from this provider: estimate so the budget
                # still moves. Char/4 matches the input heuristic (#375).
                stream_input_tokens = self._estimate_input_tokens(request)
                stream_output_tokens = max(1, stream_text_chars // 4)
            await self._update_metrics(
                candidate.provider,
                candidate.model,
                latency_ms,
                True,
                response={
                    "usage": {
                        "prompt_tokens": stream_input_tokens,
                        "completion_tokens": stream_output_tokens,
                    }
                },
                api_key=api_key,
            )

            try:
                from rotator_library.telemetry import get_telemetry_manager

                get_telemetry_manager().record_llm_call_outcome(
                    provider=candidate.provider,
                    api_key=api_key or "",
                    success=True,
                    model=candidate.model,
                )
            except Exception as telemetry_err:
                logger.debug(f"LLM credit decrement failed (non-fatal): {telemetry_err}")

            logger.info(
                f"[{request_id}] Stream success: {candidate.provider}/{candidate.model} ({latency_ms:.1f}ms)"
            )

        except RequestDeadlineExceeded:
            raise
        except ReservationDenied:
            # Local admission denial: nothing was dispatched, so the provider
            # must not be charged for a failure (#374).
            raise
        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000

            error_classification = await self._classify_error(e)
            error_category = error_classification[0]
            retry_after = error_classification[1]

            # A provider with multiple keys can continue on a sibling key, so a
            # single key's 429 must not put the whole candidate in cooldown.
            if not self._has_multiple_api_keys(candidate.provider):
                if retry_after:
                    metrics.set_cooldown(retry_after)
                elif error_category == ErrorCategory.RATE_LIMIT:
                    metrics.set_cooldown(
                        self.config.get("routing", {}).get(
                            "rate_limit_cooldown_seconds", 300
                        )
                    )

            if error_category == ErrorCategory.RATE_LIMIT:
                await self.rate_limiter.record_rate_limit_hit(
                    candidate.provider,
                    candidate.model,
                    api_key=api_key,
                )

            await self._update_metrics(
                candidate.provider,
                candidate.model,
                latency_ms,
                False,
                error_category,
                api_key=api_key,
            )

            try:
                from rotator_library.telemetry import get_telemetry_manager

                get_telemetry_manager().record_llm_call_outcome(
                    provider=candidate.provider,
                    api_key=api_key or "",
                    success=False,
                    error_type="quota_exceeded"
                    if error_category == ErrorCategory.RATE_LIMIT
                    else None,
                    model=candidate.model,
                )
            except Exception as telemetry_err:
                logger.debug(f"LLM credit mark failed (non-fatal): {telemetry_err}")

            logger.error(
                f"[{request_id}] Stream error {candidate.provider}/{candidate.model}: {e} ({error_category.value})"
            )
            raise e

    async def _stream_with_fallback(
        self,
        candidates: List[ProviderCandidate],
        request: Dict[str, Any],
        request_id: str,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Execute streaming with fallback logic."""
        last_error = None
        # #370: once a chunk reached the client, another upstream's completion
        # can no longer be appended to it. Failover is safe only pre-output.
        emitted = False

        self._ensure_deadline(request, request_id)
        for candidate in candidates:
            self._assert_deadline(request, request_id)
            try:
                # Search injection logic
                request_to_use = request
                if candidate.search_enabled:
                    search_query = request.get("messages", [{}])[-1].get("content", "")
                    if isinstance(search_query, str) and len(search_query) > 0:
                        search_results = await self._perform_search(search_query)
                        if search_results:
                            modified_request = request.copy()
                            modified_messages = modified_request.get(
                                "messages", []
                            ).copy()
                            last_message = modified_messages[-1].copy()
                            search_content = self._format_search_results(search_results)
                            if isinstance(last_message.get("content"), str):
                                last_message["content"] += search_content
                            elif isinstance(last_message.get("content"), list):
                                last_message["content"].append(
                                    {"type": "text", "text": search_content}
                                )
                            modified_messages[-1] = last_message
                            modified_request["messages"] = modified_messages
                            request_to_use = modified_request

                async for chunk in self._execute_single_candidate_stream(
                    candidate, request_to_use, request_id
                ):
                    emitted = True
                    yield chunk

                return

            except RequestDeadlineExceeded:
                raise
            except ReservationDenied as e:
                # Local admission denial (#374): nothing was dispatched, so the
                # provider is healthy. Skip to the next candidate without a
                # cooldown, rate-limit hit or failure record.
                last_error = e
                logger.info(
                    f"[{request_id}] Stream candidate {candidate.provider}/{candidate.model} "
                    f"skipped by local admission: {e.detail}"
                )
                continue

            except Exception as e:
                last_error = e
                error_category, retry_after = await self._classify_error(e)
                error_str = str(e).lower()

                await self._apply_error_cooldown(
                    candidate.provider,
                    candidate.model,
                    error_category,
                    retry_after,
                    error_str,
                )

                if emitted:
                    logger.error(
                        f"[{request_id}] Stream candidate "
                        f"{candidate.provider}/{candidate.model} failed after output "
                        f"was emitted; not failing over (#370): {e}"
                    )
                    raise

                logger.warning(
                    f"[{request_id}] Stream candidate {candidate.provider}/{candidate.model} failed "
                    f"({error_category.value}), trying next..."
                )
                continue

        # All stream candidates failed. Retry-until-done logic happens in route_request wrapper.
        if last_error:
            raise last_error
        raise HTTPException(status_code=503, detail="All stream providers failed")

    def _timeout_seconds_for(self, request: Dict[str, Any]) -> float:
        """Resolve the request timeout from the deployment config (#384)."""
        raw = request.get("_timeout_seconds", request.get("timeout_seconds"))
        try:
            value = float(raw) if raw is not None else self.default_timeout_seconds
        except (TypeError, ValueError):
            value = self.default_timeout_seconds
        if value <= 0:
            value = self.default_timeout_seconds
        return max(0.001, min(value, self.max_timeout_seconds))

    def _ensure_deadline(
        self, request: Dict[str, Any], request_id: str
    ) -> float:
        """Set one monotonic deadline per request trace, preserving copies."""
        deadline = self._request_deadlines.get(request_id)
        if deadline is not None:
            return deadline
        deadline = time.monotonic() + self._timeout_seconds_for(request)
        self._request_deadlines[request_id] = deadline
        return deadline

    def _remaining_seconds(
        self, request: Dict[str, Any], request_id: str
    ) -> float:
        return self._ensure_deadline(request, request_id) - time.monotonic()

    def _assert_deadline(self, request: Dict[str, Any], request_id: str) -> None:
        if self._remaining_seconds(request, request_id) <= 0:
            logger.warning(f"[{request_id}] request deadline exceeded")
            raise RequestDeadlineExceeded(
                status_code=504, detail="Request deadline exceeded"
            )

    async def _with_deadline_cleanup(
        self,
        generator: AsyncGenerator[Dict[str, Any], None],
        request_id: str,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Keep the deadline alive for a stream and clear it on close."""
        try:
            async for chunk in generator:
                yield chunk
        finally:
            self._request_deadlines.pop(request_id, None)

    async def route_request(
        self, request: Dict[str, Any], request_id: str
    ) -> Union[Dict[str, Any], AsyncGenerator[Dict[str, Any], None]]:
        """Main routing entry point.

        If GATEWAY_RETRY_UNTIL_DONE=true and all candidates fail, retry the whole
        chain with exponential backoff (3 attempts, so 2s then 4s; the last
        attempt does not sleep). Streaming requests are retried the same way,
        but only until the first chunk reaches the client (#385).

        On the stream path the inner call returns a generator that has not
        started, so provider errors surface on the first iteration. The chain
        retry therefore wraps the generator instead of the call.
        """
        request = dict(request)
        is_root = request_id not in self._request_deadlines
        self._ensure_deadline(request, request_id)
        try:
            if os.getenv("GATEWAY_RETRY_UNTIL_DONE", "false").lower() == "true":
                result = await self._route_with_retry(
                    request, request_id, max_retries=3
                )
            else:
                result = await self._route_request_inner(request, request_id)
        except Exception:
            if is_root:
                self._request_deadlines.pop(request_id, None)
            raise
        if inspect.isasyncgen(result):
            if is_root:
                return self._with_deadline_cleanup(result, request_id)
            return result
        if is_root:
            self._request_deadlines.pop(request_id, None)
        return result

    async def _route_with_retry(
        self, request: Dict[str, Any], request_id: str, max_retries: int = 3
    ) -> Union[Dict[str, Any], AsyncGenerator[Dict[str, Any], None]]:
        """Retry whole chain if all candidates fail. Backoff: 2s, then 4s.

        ``max_retries`` counts attempts; the last attempt does not sleep. A
        non-streaming failure raises here. On the stream path
        ``_route_request_inner`` returns a lazy generator, so the failures show
        up during iteration and ``_stream_with_chain_retry`` owns the retries
        (#385).
        """
        last_err = None
        for attempt in range(1, max_retries + 1):
            try:
                result = await self._route_request_inner(request, request_id)
                if inspect.isasyncgen(result):
                    return self._stream_with_chain_retry(
                        request, request_id, result, max_retries
                    )
                return result
            except RequestDeadlineExceeded:
                raise
            except Exception as e:
                last_err = e
                if attempt >= max_retries:
                    logger.error(
                        f"[{request_id}] GATEWAY_RETRY_UNTIL_DONE: all {max_retries} attempts exhausted, giving up: {str(e)[:200]}"
                    )
                    raise
                backoff = 2.0 * (2 ** (attempt - 1))
                remaining = self._remaining_seconds(request, request_id)
                if remaining <= 0:
                    raise RequestDeadlineExceeded(
                        status_code=504, detail="Request deadline exceeded"
                    )
                backoff = min(backoff, remaining)
                logger.warning(
                    f"[{request_id}] GATEWAY_RETRY_UNTIL_DONE: attempt {attempt}/{max_retries} failed, "
                    f"sleeping {backoff}s before retry: {str(e)[:100]}"
                )
                await asyncio.sleep(backoff)
        raise last_err  # unreachable, but satisfies type checker

    async def _stream_with_chain_retry(
        self,
        request: Dict[str, Any],
        request_id: str,
        first_stream: AsyncGenerator[Dict[str, Any], None],
        max_retries: int = 3,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Iterate a stream and retry the whole chain before the first chunk (#385).

        ``first_stream`` is the generator from attempt 1, whose body has not run
        yet. Retry is only safe while the client has seen nothing. Once a chunk
        is yielded, a later failure is raised and never replayed (#370).
        """
        last_err: Optional[Exception] = None
        stream: Optional[AsyncGenerator[Dict[str, Any], None]] = first_stream
        for attempt in range(1, max_retries + 1):
            try:
                if stream is None:
                    stream = await self._route_request_inner(request, request_id)
                if not inspect.isasyncgen(stream):
                    # A provider answered without a stream; nothing to retry.
                    yield stream
                    return
                iterator = stream.__aiter__()
                first_chunk = await iterator.__anext__()
            except StopAsyncIteration:
                return
            except RequestDeadlineExceeded:
                raise
            except Exception as e:
                last_err = e
                if attempt >= max_retries:
                    logger.error(
                        f"[{request_id}] GATEWAY_RETRY_UNTIL_DONE: all "
                        f"{max_retries} stream attempts exhausted, giving up: "
                        f"{str(e)[:200]}"
                    )
                    raise
                stream = None
                remaining = self._remaining_seconds(request, request_id)
                if remaining <= 0:
                    raise RequestDeadlineExceeded(
                        status_code=504, detail="Request deadline exceeded"
                    )
                backoff = min(2.0 * (2 ** (attempt - 1)), remaining)
                logger.warning(
                    f"[{request_id}] GATEWAY_RETRY_UNTIL_DONE: stream attempt "
                    f"{attempt}/{max_retries} failed before output, sleeping "
                    f"{backoff}s before retry: {str(e)[:100]}"
                )
                await asyncio.sleep(backoff)
                continue

            yield first_chunk
            async for chunk in iterator:
                yield chunk
            return
        raise last_err  # unreachable, but satisfies type checker

    async def _alias_stream_with_fallback(
        self,
        request: Dict[str, Any],
        request_id: str,
        alias_model: str,
        candidates: List[Dict[str, str]],
        initial_stream: AsyncGenerator[Dict[str, Any], None],
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Stream an alias request with per-candidate failover.

        For streaming requests, route_request returns an async generator that
        has not started yet; provider errors surface during iteration, after
        the alias loop has already returned. This wrapper restores chain
        failover by moving to the next alias candidate when the current
        stream errors, mirroring _stream_with_fallback's semantics.
        """
        last_error = None
        stream = initial_stream
        # #370: alias failover is only safe before the first emitted chunk.
        emitted = False
        self._ensure_deadline(request, request_id)

        for idx, candidate_cfg in enumerate(candidates):
            self._assert_deadline(request, request_id)
            if idx > 0:
                candidate_request = request.copy()
                candidate_request["model"] = (
                    f"{candidate_cfg['provider']}/{candidate_cfg['model']}"
                )
                try:
                    logger.info(
                        f"[{request_id}] Alias '{alias_model}' -> Trying "
                        f"{candidate_cfg['provider']}/{candidate_cfg['model']}"
                    )
                    stream = await self.route_request(candidate_request, request_id)
                except RequestDeadlineExceeded:
                    raise
                except Exception as e:
                    last_error = e
                    logger.warning(
                        f"[{request_id}] Alias chain: {candidate_cfg['provider']}/"
                        f"{candidate_cfg['model']} failed: {e}"
                    )
                    continue

            try:
                async for chunk in stream:
                    emitted = True
                    yield chunk
                return
            except Exception as e:
                last_error = e
                if emitted:
                    logger.error(
                        f"[{request_id}] Alias chain stream: "
                        f"{candidate_cfg['provider']}/{candidate_cfg['model']} "
                        f"failed after output was emitted; not failing over "
                        f"(#370): {e}"
                    )
                    raise
                logger.warning(
                    f"[{request_id}] Alias chain stream: {candidate_cfg['provider']}/"
                    f"{candidate_cfg['model']} failed: {e}"
                )
                continue

        logger.error(
            f"[{request_id}] All candidates for alias '{alias_model}' failed."
        )
        if last_error:
            raise last_error
        raise HTTPException(
            status_code=503, detail=f"All providers for alias '{alias_model}' failed"
        )

    async def _route_request_inner(
        self, request: Dict[str, Any], request_id: str
    ) -> Union[Dict[str, Any], AsyncGenerator[Dict[str, Any], None]]:
        """Main routing entry point (inner)."""
        self._ensure_deadline(request, request_id)
        self._assert_deadline(request, request_id)
        model_id = request.get("model", "")

        # --- NEW: Alias Resolution & Chain Fallback Logic ---
        alias_candidates = self._resolve_alias(model_id)
        if alias_candidates:
            logger.info(
                f"[{request_id}] Resolving alias '{model_id}' to {len(alias_candidates)} candidates"
            )
            last_error = None

            for candidate_cfg in alias_candidates:
                self._assert_deadline(request, request_id)
                # Construct temporary request for this candidate
                candidate_request = request.copy()
                candidate_provider = candidate_cfg["provider"]
                candidate_model = candidate_cfg["model"]

                # Override model field to be explicit "provider/model" for internal routing
                candidate_request["model"] = f"{candidate_provider}/{candidate_model}"

                try:
                    logger.info(
                        f"[{request_id}] Alias '{model_id}' -> Trying {candidate_provider}/{candidate_model}"
                    )

                    # Recursively call route_request (but now with a resolved explicit model)
                    # We avoid infinite recursion because the new model id (e.g. "openai/gpt-4")
                    # won't match an alias key in the next pass.
                    result = await self.route_request(candidate_request, request_id)

                    if inspect.isasyncgen(result):
                        # Streaming: the generator has not started, so provider
                        # errors would surface after this loop returns. Hand the
                        # chain to the wrapper so failover still happens.
                        return self._alias_stream_with_fallback(
                            request, request_id, model_id, alias_candidates, result
                        )
                    return result

                except RequestDeadlineExceeded:
                    raise
                except Exception as e:
                    last_error = e
                    logger.warning(
                        f"[{request_id}] Alias chain: {candidate_provider}/{candidate_model} failed: {e}"
                    )

                    # Check if we should abort chain (e.g. Auth Error on a paid provider might mean stop,
                    # but for now we assume failover is desired)
                    continue

            # If alias chain exhausted
            logger.error(
                f"[{request_id}] All candidates for alias '{model_id}' failed."
            )
            if last_error:
                raise last_error
            raise HTTPException(
                status_code=503, detail=f"All providers for alias '{model_id}' failed"
            )

        # --- End Alias Logic ---

        # Extract requirements
        requirements = self._extract_requirements(request)

        # Check for MoE mode
        if model_id in self.virtual_models and self.virtual_models[model_id].get(
            "moe_mode"
        ):
            logger.info(f"[{request_id}] MoE mode requested for {model_id}")
            return self.execute_moe(self.virtual_models[model_id], request, request_id)

        # Get candidates
        candidates = await self._get_candidates(model_id, requirements)

        if not candidates:
            oversized = getattr(self, "_last_oversized", None) or []
            if oversized:
                provider, model, cap = max(oversized, key=lambda item: item[2])
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Request does not fit any provider context window for "
                        f"model {model_id}: estimated "
                        f"{requirements.min_context_tokens} input tokens; largest "
                        f"cap {cap} ({provider}/{model})"
                    ),
                )
            raise HTTPException(
                status_code=400,
                detail=f"No suitable providers found for model: {model_id}",
            )

        # Filter candidates by health and FREE_ONLY_MODE
        # Set GATEWAY_FORCE_TRY_COOLDOWN=true to ignore cooldown (try all)
        force_try_cooldown = os.getenv("GATEWAY_FORCE_TRY_COOLDOWN", "false").lower() == "true"
        available_candidates = []
        # #1448: keep the reason for every dropped candidate. When the chain ends
        # empty the caller otherwise gets a bare string and has to re-run the
        # gate probes by hand to learn why nothing was usable.
        rejected: List[Dict[str, str]] = []
        for candidate in candidates:
            metrics = self._get_metrics(candidate.provider, candidate.model)
            if not metrics.is_healthy():
                if force_try_cooldown:
                    logger.debug(
                        f"[{request_id}] Candidate {candidate.provider}/{candidate.model} in cooldown but force-try enabled"
                    )
                else:
                    logger.debug(
                        f"[{request_id}] Candidate {candidate.provider}/{candidate.model} in cooldown"
                    )
                    rejected.append(
                        {
                            "provider": candidate.provider,
                            "model": candidate.model,
                            "reason": "in cooldown",
                        }
                    )
                    continue

            # Check FREE_ONLY_MODE
            if self.free_only_mode:
                provider_config = self.config.get("providers", {}).get(
                    candidate.provider, {}
                )
                if not provider_config.get("enabled", False):
                    rejected.append(
                        {
                            "provider": candidate.provider,
                            "model": candidate.model,
                            "reason": "provider disabled",
                        }
                    )
                    continue

                # Check if provider has any free tier models
                free_models = provider_config.get("free_tier_models", [])
                if free_models and candidate.model not in free_models:
                    # Allow if no free model filter specified or model is in free list
                    logger.debug(
                        f"[{request_id}] Candidate {candidate.provider}/{candidate.model} not in free tier list"
                    )
                    rejected.append(
                        {
                            "provider": candidate.provider,
                            "model": candidate.model,
                            "reason": "not in free-tier model list",
                        }
                    )
                    continue

            available_candidates.append(candidate)

        if not available_candidates:
            # #1448: at WARNING, because this request is failing and the reason
            # list is the only explanation that survives the request.
            if rejected:
                logger.warning(
                    f"[{request_id}] No usable candidates for {model_id}: "
                    + ", ".join(
                        f"{r['provider']}/{r['model']} ({r['reason']})"
                        for r in rejected[:10]
                    )
                    + (f" ... {len(rejected) - 10} more" if len(rejected) > 10 else "")
                )
            raise HTTPException(
                status_code=503,
                detail={
                    "message": "No healthy providers available for the request",
                    "model": model_id,
                    "rejected": rejected[:20],
                },
            )

        # Sort by success rate and latency
        available_candidates.sort(
            key=lambda c: (
                -self._get_metrics(c.provider, c.model).success_rate,
                self._get_metrics(c.provider, c.model).ewma_latency_ms
                if self._get_metrics(c.provider, c.model).ewma_latency_ms > 0
                else float("inf"),
            )
        )

        # Phase 2.A cache-warm lookup (#1564): the smart selector decides
        # whether a warm prompt cache may keep the same model, using
        # quality-eligible candidates and a time margin. When the smart stack
        # is off, keep the legacy unconditional bump.
        _warm_cache = None
        try:
            prefix_hash = self._prefix_hash(request)
            if prefix_hash:
                _warm_cache = self._prompt_cache_lookup(prefix_hash)
            if self._smart_fx is None and _warm_cache:
                warm_provider, warm_model = _warm_cache
                for idx, c in enumerate(available_candidates):
                    if c.provider == warm_provider and c.model == warm_model and idx > 0:
                        available_candidates.insert(0, available_candidates.pop(idx))
                        logger.info(
                            f"[{request_id}] cache-warm sort bump (legacy): "
                            f"promoted {warm_provider}/{warm_model} idx {idx} -> 0"
                        )
                        break
        except Exception as _bump_exc:
            logger.debug(
                f"[{request_id}] cache-warm lookup skipped: "
                f"{type(_bump_exc).__name__}: {_bump_exc!r}"
            )

        # #1413: the policy plan is filled in below, either by the smart-routing
        # block (which already classified the request) or by its own classify
        # pass when that stack is inert. None means "nothing to apply".
        _policy_plan = None

        # ponytail: #481 smart-routing hook. Classify request -> pick chain via
        # ChainSelector (capability mask + tier floor + predicted E[time]).
        # ROUTER_ENABLED=1 reorders candidates; dry-run only logs X-Route-Chain.
        if self._smart_fx is not None:
            try:
                _extract, _classify, _fmt = self._smart_fx
                _features = _extract(request)
                # Reuse the classification the smart stack just computed rather
                # than classifying twice (#1413).
                _policy_plan = self._plan_policy_dispatch(
                    available_candidates, _features
                )
                _tier = _classify(
                    _features, header_override=request.get("x-route-tier")
                )
                # #479: per-task-class max_tokens budget ("speed guarantee").
                # Computed whenever the smart-router stack is active; the
                # outgoing request is mutated only in ROUTER_ENABLED mode
                # (dry-run just logs X-Route-Max-Tokens). Never overrides an
                # explicit client-supplied max_tokens.
                try:
                    from proxy_app.routing.token_budget import (
                        apply_token_budget,
                        FALLBACK_CONTEXT_LIMIT,
                    )

                    _caps = _load_provider_caps()
                    _ctxs = [
                        ((_caps.get(c.provider, {}) or {}).get("max_context_tokens", 0))
                        for c in available_candidates
                    ]
                    _ctx_limit = max([x for x in _ctxs if x] or [FALLBACK_CONTEXT_LIMIT])
                    _budget_hdr = apply_token_budget(
                        request,
                        _features,
                        _ctx_limit,
                        tier=int(_tier),
                        budget_config=os.path.join(
                            os.path.dirname(self.config_path), "token_budget.yaml"
                        ),
                        enabled=self._router_enabled,
                    )
                    if _budget_hdr:
                        logger.info("[%s] X-Route-Max-Tokens: %s", request_id, _budget_hdr)
                except Exception as _budget_exc:
                    logger.debug(
                        "[%s] token budget skipped: %s", request_id, _budget_exc
                    )
                _selector = self._smart_selectors.get(
                    request.get("model", ""), self._smart_default
                )
                _out_tokens = (
                    self._smart_output_est.estimate(_features.task_class)
                    if self._smart_output_est is not None
                    else 200
                )
                _result = _selector.select(
                    _features,
                    _tier,
                    [
                        {
                            "provider": c.provider,
                            "model": c.model,
                            "priority": c.priority,
                        }
                        for c in available_candidates
                    ],
                    session_key=request.get("session_id"),
                    warm_cache=_warm_cache,
                    output_tokens=_out_tokens,
                )
                _header = _fmt(_result, request.get("model", ""))
                logger.info("[%s] X-Route-Chain: %s", request_id, _header)
                if _warm_cache is not None:
                    logger.info(
                        "[%s] cache-affinity: warm=%s/%s decision=%s tier=%s",
                        request_id,
                        _warm_cache[0],
                        _warm_cache[1],
                        _result.cache_decision or "none",
                        int(_tier),
                    )
                if self._smart_log_decision is not None:
                    try:
                        self._smart_log_decision(
                            _result,
                            request.get("model", ""),
                            _tier,
                            request=request,
                            request_id=request_id,
                        )
                    except Exception as _observe_exc:
                        logger.debug(
                            "[%s] smart routing observation skipped: %s: %s",
                            request_id,
                            type(_observe_exc).__name__,
                            _observe_exc,
                        )
                if self._router_enabled and not _result.static_fallback:
                    _order = {
                        f"{c.provider}|{c.model}": i
                        for i, c in enumerate(_result.chain)
                    }
                    _esc = {f"{c.provider}|{c.model}" for c in _result.escalation}
                    available_candidates.sort(
                        key=lambda c: (
                            _order.get(
                                f"{c.provider}|{c.model}",
                                len(_result.chain)
                                + (0 if f"{c.provider}|{c.model}" in _esc else 1),
                            ),
                            c.priority,
                        )
                    )
            except Exception as _smart_exc:
                logger.debug(
                    "[%s] smart routing skipped: %s: %s",
                    request_id,
                    type(_smart_exc).__name__,
                    _smart_exc,
                )

        # #1413: apply the policy ordering. A no-op unless L4_POLICY_DISPATCH is
        # on and the policy names a candidate that already survived health,
        # quota and cooldown filtering above - the hook never adds a provider.
        if _policy_plan is None and self._smart_fx is None:
            try:
                from proxy_app.routing.request_features import (
                    extract_request_features,
                )

                _policy_plan = self._plan_policy_dispatch(
                    available_candidates, extract_request_features(request)
                )
            except Exception as _policy_exc:
                logger.debug(
                    "[%s] policy dispatch skipped: %s: %s",
                    request_id,
                    type(_policy_exc).__name__,
                    _policy_exc,
                )
        if _policy_plan is not None and _policy_plan.changed:
            try:
                from proxy_app.routing.policy_dispatch import apply_plan

                available_candidates = apply_plan(available_candidates, _policy_plan)
                _policy_md = _policy_plan.metadata()
                _lp = request.get("litellm_params")
                if isinstance(_lp, dict) and isinstance(_lp.get("metadata"), dict):
                    _lp["metadata"].update(_policy_md)
                logger.info(
                    "[%s] policy dispatch: category=%s target=%s resolved=%s",
                    request_id,
                    _policy_plan.category,
                    _policy_plan.policy_target,
                    _policy_plan.resolved_target,
                )
            except Exception as _policy_exc:
                logger.debug(
                    "[%s] policy dispatch skipped: %s: %s",
                    request_id,
                    type(_policy_exc).__name__,
                    _policy_exc,
                )

        if requirements.streaming:
            return self._stream_with_fallback(available_candidates, request, request_id)

        # Try candidates in order
        last_error = None
        for i, candidate in enumerate(available_candidates):
            self._assert_deadline(request, request_id)
            try:
                # Check if search augmentation needed
                if requirements.search_requested or candidate.search_enabled:
                    search_query = request.get("messages", [{}])[-1].get("content", "")
                    if isinstance(search_query, str) and len(search_query) > 0:
                        search_results = await self._perform_search(search_query)
                        if search_results:
                            # Inject search results into last message
                            modified_request = request.copy()
                            modified_messages = modified_request.get(
                                "messages", []
                            ).copy()
                            last_message = modified_messages[-1].copy()

                            search_content = self._format_search_results(search_results)
                            if isinstance(last_message.get("content"), str):
                                last_message["content"] += search_content
                            elif isinstance(last_message.get("content"), list):
                                last_message["content"].append(
                                    {"type": "text", "text": search_content}
                                )

                            modified_messages[-1] = last_message
                            modified_request["messages"] = modified_messages
                            request = modified_request

                # Execute request (non-stream path)
                response = await self._execute_single_candidate(
                    candidate, request, request_id
                )

                # #373: return the response as-is. Auto-continuation used to
                # replace a truncated response (dropping its id, usage and tool
                # calls) with a second call's output. Clients can handle
                # finish_reason="length" themselves.
                return response

            except RequestDeadlineExceeded:
                raise
            except ReservationDenied as e:
                # Local admission denial (#374): nothing was dispatched, so the
                # provider is healthy. Skip to the next candidate without a
                # cooldown, rate-limit hit or failure record.
                last_error = e
                logger.info(
                    f"[{request_id}] Candidate {candidate.provider}/{candidate.model} "
                    f"skipped by local admission: {e.detail}"
                )
                continue

            except Exception as e:
                last_error = e
                error_category, retry_after = await self._classify_error(e)
                error_str = str(e).lower()

                await self._apply_error_cooldown(
                    candidate.provider,
                    candidate.model,
                    error_category,
                    retry_after,
                    error_str,
                )

                logger.warning(
                    f"[{request_id}] Candidate {candidate.provider}/{candidate.model} failed: {error_category} - {str(e)[:100]}"
                )

                if error_category == ErrorCategory.AUTH_ERROR:
                    logger.warning(
                        f"[{request_id}] Auth error for {candidate.provider}/{candidate.model} - trying next provider"
                    )
                    continue

                if error_category == ErrorCategory.INVALID_REQUEST:
                    logger.warning(
                        f"[{request_id}] Request error is recoverable - trying next provider"
                    )
                    continue

                if error_category == ErrorCategory.TRANSIENT:
                    await asyncio.sleep(0.25)
                    logger.warning(
                        f"[{request_id}] Transient error (500/timeout) - trying next provider"
                    )
                    continue

                # For PROVIDER_ERROR and anything else, also continue
                logger.warning(f"[{request_id}] Provider error - trying next provider")
                continue

        # All candidates failed. Retry-until-done logic happens in route_request wrapper.
        if last_error:
            raise last_error
        else:
            raise HTTPException(
                status_code=503, detail="All provider candidates failed"
            )

    def get_model_list(self) -> List[Dict[str, Any]]:
        """Get list of available models for /v1/models endpoint."""
        models = []
        current_time = int(time.time())

        # Add virtual models
        for model_id, config in self.virtual_models.items():
            models.append(
                {
                    "id": model_id,
                    "object": "model",
                    "created": current_time,
                    "owned_by": "router",
                    "description": config.get("description", ""),
                    "routing_type": "virtual",
                }
            )

        # Add real models from providers (simplified - in real implementation would query providers)
        providers = self.config.get("providers", {})
        for provider_name, provider_config in providers.items():
            if not provider_config.get("enabled", False):
                continue

            free_models = provider_config.get("free_tier_models", [])
            for model in free_models:
                if self.free_only_mode and model not in free_models:
                    continue

                models.append(
                    {
                        "id": f"{provider_name}/{model}",
                        "object": "model",
                        "created": current_time,
                        "owned_by": provider_name,
                        "capabilities": self._infer_capabilities(provider_name, model),
                    }
                )

        return models

    def _infer_capabilities(self, provider: str, model: str) -> List[str]:
        """Infer model capabilities from provider and model name."""
        capabilities = ["text"]

        model_lower = model.lower()

        if "vision" in model_lower or any(
            x in model_lower for x in ["claude-3", "gemini-pro", "gpt-4"]
        ):
            capabilities.append("vision")

        if "function" in model_lower or any(
            x in model_lower for x in ["claude", "gpt", "gemini", "llama"]
        ):
            capabilities.extend(["tools", "function_calling"])

        if "pro" in model_lower or "large" in model_lower:
            capabilities.append("long_context")

        return capabilities

    def get_health_status(self) -> Dict[str, Any]:
        """Get health status of all providers."""
        providers_status: Dict[str, Dict[str, Any]] = {}
        search_status: Dict[str, Dict[str, Any]] = {}
        status: Dict[str, Any] = {
            "free_only_mode": self.free_only_mode,
            "providers": providers_status,
            "search_providers": search_status,
            "timestamp": time.time(),
        }

        # Provider metrics
        for (provider, model), metrics in self.provider_metrics.items():
            if provider not in providers_status:
                providers_status[provider] = {}

            providers_status[provider][model] = {
                "status": ProviderStatus.HEALTHY.value
                if metrics.is_healthy()
                else ProviderStatus.COOLDOWN.value,
                "success_rate": metrics.success_rate,
                "ewma_latency_ms": metrics.ewma_latency_ms,
                "consecutive_failures": metrics.consecutive_failures,
                "total_requests": metrics.total_requests,
                "cooldown_until": metrics.cooldown_until,
            }

        # Search provider metrics
        for name, provider in self.search_providers.items():
            search_status[name] = {
                "status": ProviderStatus.HEALTHY.value
                if provider.metrics.is_healthy()
                else ProviderStatus.COOLDOWN.value,
                "success_rate": provider.metrics.success_rate,
                "enabled": provider.config.enabled,
                "available": provider.is_available(self.free_only_mode),
            }

        return status
