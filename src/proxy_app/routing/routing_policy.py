"""Loader for ``config/routing_policy.yaml`` - the L4 meta-loop write surface (#1412).

The nightly meta-loop (task-board #1411) may rewrite exactly one file. This
module is its only reader, so a proposal that is malformed, out of schema, or
names a category the gateway cannot classify must degrade to "no policy"
rather than to a broken request path.

Invariants:

* :func:`load_routing_policy` never raises. Every error path returns the empty
  policy, which means "follow the existing default chain".
* The shipped default file has no categories, so loading it cannot change a
  routing decision (asserted in ``tests/test_routing_policy.py``).
* Parsing goes through :mod:`proxy_app.routing.yaml_cache`, so an edited file
  is picked up by mtime on the next call without a process restart. This is
  what keeps the file safe under ``config_watcher.py``'s hot-reload path.

No behaviour is wired here; the classify-then-dispatch hook is #1413 and the
routing-decision telemetry rows are #1414.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .yaml_cache import load_yaml_cached

logger = logging.getLogger(__name__)

DEFAULT_POLICY_PATH = "config/routing_policy.yaml"
SUPPORTED_VERSION = 1

# Ceilings that keep a hostile or buggy proposal from bloating the request
# path. Both are far above anything the current router needs.
MAX_TARGETS_PER_CATEGORY = 8
MAX_TARGET_LENGTH = 128
MAX_TOKENS_CEILING = 2_000_000

# Mirrors request_features.TaskClass. Kept as a literal so the loader stays
# importable on its own; test_routing_policy.py asserts the two stay in sync.
KNOWN_CATEGORIES: Tuple[str, ...] = (
    "agentic-multi-step",
    "code-edit",
    "code-gen",
    "file-analysis",
    "greeting",
    "reasoning",
    "short-qa",
    "summarization",
    "vision-caption",
)

# Why a policy ended up as it did; surfaced for telemetry (#1414) and logs.
REASON_DEFAULT = "default"      # no path configured: use the empty policy
REASON_LOADED = "loaded"        # file parsed and validated
REASON_MISSING = "missing"      # file absent: first boot, or never written
REASON_INVALID = "invalid"      # parse or schema error: fell back to empty
REASON_VERSION = "unsupported"  # version is not SUPPORTED_VERSION


@dataclass(frozen=True)
class PolicyTarget:
    """One ordered routing hint inside a category."""

    target: str
    max_tokens: Optional[int] = None
    latency_hint: Optional[str] = None


@dataclass(frozen=True)
class RoutingPolicy:
    """Immutable, empty-safe view of routing_policy.yaml."""

    version: int = SUPPORTED_VERSION
    categories: Mapping[str, Tuple[PolicyTarget, ...]] = field(default_factory=dict)
    source: str = ""
    reason: str = REASON_DEFAULT

    def targets_for(self, category: Optional[str]) -> Tuple[PolicyTarget, ...]:
        """Ordered targets for `category`; empty when unknown or unset."""
        if not category:
            return ()
        return self.categories.get(str(category).strip().lower(), ())

    @property
    def is_empty(self) -> bool:
        return not self.categories


EMPTY_POLICY = RoutingPolicy()


def empty_policy(source: str = "", reason: str = REASON_DEFAULT) -> RoutingPolicy:
    """The safe policy: no category hints, so the default chain applies."""
    return RoutingPolicy(source=source, reason=reason)


def _coerce_target(value: Any) -> Optional[PolicyTarget]:
    """Accept ``"provider/model"`` or ``{target:, max_tokens:, latency_hint:}``."""
    if isinstance(value, str):
        text: Any = value
        extra: Mapping[str, Any] = {}
    elif isinstance(value, Mapping):
        text = value.get("target") or value.get("model") or value.get("virtual_model")
        extra = value
    else:
        return None

    if not isinstance(text, str):
        return None
    target = text.strip()
    if not target or len(target) > MAX_TARGET_LENGTH:
        return None

    return PolicyTarget(
        target=target,
        max_tokens=_coerce_max_tokens(extra.get("max_tokens")),
        latency_hint=_coerce_hint(extra.get("latency_hint")),
    )


def _coerce_max_tokens(raw: Any) -> Optional[int]:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)) and 0 < raw <= MAX_TOKENS_CEILING:
        return int(raw)
    return None


def _coerce_hint(raw: Any) -> Optional[str]:
    if isinstance(raw, str) and raw.strip():
        return raw.strip()[:32]
    return None


def _coerce_category(raw: Any) -> Tuple[PolicyTarget, ...]:
    """Normalise one category body into ordered targets.

    Accepted shapes::

        "provider/model"
        ["provider/model", "other/model"]
        {"targets": [...], "max_tokens": 1024, "latency_hint": "low"}
        {"target": "provider/model", "max_tokens": 1024}   # single target

    Category-level ``max_tokens``/``latency_hint`` apply to any target that
    does not set its own.
    """
    default_tokens: Optional[int] = None
    default_hint: Optional[str] = None

    if isinstance(raw, Mapping):
        entries: Any = raw.get("targets")
        if entries is None:
            entries = [raw]
        default_tokens = _coerce_max_tokens(raw.get("max_tokens"))
        default_hint = _coerce_hint(raw.get("latency_hint"))
    else:
        entries = raw

    if isinstance(entries, str):
        entries = [entries]
    if not isinstance(entries, Sequence) or isinstance(entries, (bytes, bytearray)):
        return ()

    out = []
    for entry in entries:
        target = _coerce_target(entry)
        if target is None:
            continue
        if default_tokens is not None and target.max_tokens is None:
            target = replace(target, max_tokens=default_tokens)
        if default_hint is not None and target.latency_hint is None:
            target = replace(target, latency_hint=default_hint)
        out.append(target)
        if len(out) >= MAX_TARGETS_PER_CATEGORY:
            break
    return tuple(out)


def parse_routing_policy(data: Any, source: str = "") -> RoutingPolicy:
    """Validate already-parsed YAML. Never raises; bad input -> empty policy."""
    if not isinstance(data, Mapping):
        logger.warning("routing_policy: %s is not a mapping; using defaults", source or "input")
        return empty_policy(source, REASON_INVALID)

    version = data.get("version", SUPPORTED_VERSION)
    if isinstance(version, bool) or not isinstance(version, int) or version != SUPPORTED_VERSION:
        logger.warning(
            "routing_policy: unsupported version %r in %s; using defaults",
            version,
            source or "input",
        )
        return empty_policy(source, REASON_VERSION)

    raw_categories = data.get("categories", {})
    if raw_categories is None:
        raw_categories = {}
    if not isinstance(raw_categories, Mapping):
        logger.warning("routing_policy: categories is not a mapping in %s", source or "input")
        return empty_policy(source, REASON_INVALID)

    categories: Dict[str, Tuple[PolicyTarget, ...]] = {}
    for raw_name, raw_body in raw_categories.items():
        if not isinstance(raw_name, str):
            continue
        name = raw_name.strip().lower()
        if name not in KNOWN_CATEGORIES:
            # Forward-compatible: a new category is ignored, not fatal.
            logger.info("routing_policy: ignoring unknown category %r", raw_name)
            continue
        targets = _coerce_category(raw_body)
        if targets:
            categories[name] = targets

    return RoutingPolicy(
        version=SUPPORTED_VERSION,
        categories=categories,
        source=source,
        reason=REASON_LOADED,
    )


def load_routing_policy(path: Optional[str] = None) -> RoutingPolicy:
    """Load and validate the policy file. Never raises.

    Returns the empty policy when the file is missing, unparseable, or does not
    match the schema, so the caller always has a usable object and the default
    chain stays in charge.
    """
    target_path = path or os.environ.get("ROUTING_POLICY_PATH") or DEFAULT_POLICY_PATH
    try:
        if not os.path.exists(target_path):
            return empty_policy(target_path, REASON_MISSING)
        data = load_yaml_cached(target_path, default=None)
        if data is None:
            # Existing but empty document: valid, and means "no hints".
            return empty_policy(target_path, REASON_LOADED)
        return parse_routing_policy(data, source=target_path)
    except Exception:  # pragma: no cover - defensive: the request path must not die
        logger.warning("routing_policy: failed to load %s", target_path, exc_info=True)
        return empty_policy(target_path, REASON_INVALID)
