"""Sidecar model groups, intelligence tiers and ranking ingest (stdlib only).

The legacy gateway keeps virtual model groups in ``config/virtual_models.yaml``
and per-group intelligence floors in ``config/tier_config.yaml``. This module
keeps that meaning in the sidecar without PyYAML or new services:

* every accepted alias maps to one :class:`AliasGroup` (profile, step hint,
  tier label, minimum intelligence score and intelligence exponent ``w``);
* gateway ranking files can be read into a plain score table (0..1) and saved
  as a small JSON snapshot that the standard-library sidecar can load;
* route scores live in their own ledger table, not in ``routes.metadata``, so
  an older release can still read the same database for rollback.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import tempfile

MAX_SNAPSHOT_BYTES = 2 * 1024 * 1024
MAX_RANKING_BYTES = 16 * 1024 * 1024
MAX_MODELS = 100_000

PROFILES = frozenset({"auto-coding", "auto-chat"})


@dataclass(frozen=True)
class AliasGroup:
    """Routing meaning of one model alias: capability plus intelligence tier."""

    profile: str
    step: str
    tier: str = ""
    intelligence_floor: float = 0.0
    intelligence_weight: float = 0.0

    def __post_init__(self) -> None:
        if self.profile not in PROFILES:
            raise ValueError("unknown alias profile")
        if not isinstance(self.step, str) or not self.step or len(self.step) > 32:
            raise ValueError("invalid alias step")
        if not isinstance(self.tier, str) or len(self.tier) > 32:
            raise ValueError("invalid tier label")
        for name in ("intelligence_floor", "intelligence_weight"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(name + " must be a finite non-negative number")
        if self.intelligence_floor > 1:
            raise ValueError("intelligence_floor must be between 0 and 1")


# Floors and exponents mirror the gateway's config/tier_config.yaml. Aliases
# that the gateway did not list use its default tier (w=2, I_floor=0.30).
# Public sidecar profiles keep floor 0 so they keep any-tier behavior.
_LEGACY_GROUPS: dict[str, AliasGroup] = {
    "title-fast": AliasGroup("auto-chat", "chat", "fast", 0.10, 1),
    "chat-rp": AliasGroup("auto-chat", "chat", "fast", 0.10, 1),
    "chat-fast": AliasGroup("auto-chat", "chat", "fast", 0.20, 1),
    "chat-smart": AliasGroup("auto-chat", "chat", "smart", 0.45, 2),
    "chat-elite": AliasGroup("auto-chat", "chat", "elite", 0.55, 3),
    "coding-fast": AliasGroup("auto-coding", "implement", "fast", 0.20, 1),
    "coding-smart": AliasGroup("auto-coding", "implement", "smart", 0.45, 2),
    "coding-elite": AliasGroup("auto-coding", "implement", "elite", 0.55, 3),
    "agent-explore": AliasGroup("auto-coding", "explore", "fast", 0.20, 1),
    "agent-librarian": AliasGroup("auto-coding", "explore", "standard", 0.35, 2),
    "agent-build": AliasGroup("auto-coding", "implement", "smart", 0.45, 2),
    "agent-oracle": AliasGroup("auto-coding", "plan", "elite", 0.55, 3),
    "agent-metis": AliasGroup("auto-coding", "plan", "elite", 0.55, 3),
    "agent-momus": AliasGroup("auto-coding", "final-review", "standard", 0.40, 2),
    "glm5-elite": AliasGroup("auto-coding", "implement", "standard", 0.40, 2),
    "coding-free": AliasGroup("auto-coding", "implement", "standard", 0.30, 2),
    "safe-coding": AliasGroup("auto-coding", "implement", "standard", 0.30, 2),
    "p0-minimax-m3": AliasGroup("auto-coding", "implement", "standard", 0.30, 2),
}
_PUBLIC_GROUPS: dict[str, AliasGroup] = {
    "auto": AliasGroup("auto-chat", "chat"),
    "auto-chat": AliasGroup("auto-chat", "chat"),
    "auto-code": AliasGroup("auto-coding", "implement"),
    "auto-coding": AliasGroup("auto-coding", "implement"),
}
ALIAS_GROUPS: dict[str, AliasGroup] = {**_PUBLIC_GROUPS, **_LEGACY_GROUPS}

_ID_LINE = re.compile(r"^\s*-\s+id:\s*(.+?)\s*$")
_FIELD_LINE = re.compile(
    r"^\s*(intelligence_score|composite_score):\s*([-+]?[0-9]+(?:\.[0-9]+)?)\s*$"
)
_TOP_LINE = re.compile(r"^([A-Za-z_][A-Za-z0-9_-]*):\s*$")
_PARENS = re.compile(r"\s*\([^)]*\)")


def alias_group(alias: str) -> AliasGroup:
    """Return the group for an accepted alias; reject unknown names."""
    if not isinstance(alias, str) or alias not in ALIAS_GROUPS:
        raise ValueError("unknown model alias")
    return ALIAS_GROUPS[alias]


def _ranking_id(raw: str) -> str:
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1].strip()
    if not value or len(value) > 512 or any(ord(char) < 32 for char in value):
        raise ValueError("invalid ranking model id")
    return value


def parse_rankings_yaml(text: str) -> dict[str, float]:
    """Read model ids and intelligence scores from the gateway ranking files.

    Supports the two formats already in ``config/``: coding rankings with
    ``scores.composite_score`` and chat rankings with ``intelligence_score``.
    Scores are 0-100 in the files and are returned normalized to 0-1. A record
    with both fields prefers ``intelligence_score`` (the AA index prior).
    """
    if not isinstance(text, str):
        raise ValueError("ranking file must be text")
    scores: dict[str, float] = {}
    section = ""
    current: str | None = None
    intelligence: float | None = None
    composite: float | None = None

    def flush() -> None:
        nonlocal current, intelligence, composite
        if current is not None:
            chosen = intelligence if intelligence is not None else composite
            if chosen is not None and chosen > 0:
                value = min(1.0, chosen / 100.0)
                scores[current] = max(scores.get(current, 0.0), value)
        current, intelligence, composite = None, None, None

    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        top = _TOP_LINE.match(line)
        if top:
            flush()
            section = top.group(1)
            continue
        if section != "models":
            continue
        match = _ID_LINE.match(line)
        if match:
            flush()
            current = _ranking_id(match.group(1))
            continue
        field = _FIELD_LINE.match(line)
        if field and current is not None:
            number = float(field.group(2))
            if not math.isfinite(number) or number <= 0:
                continue
            if field.group(1) == "intelligence_score":
                intelligence = number if intelligence is None else max(intelligence, number)
            else:
                composite = number if composite is None else max(composite, number)
    flush()
    return scores


def load_rankings(path: str | Path) -> dict[str, float]:
    """Read one ranking YAML file with a bounded size."""
    target = Path(path).expanduser()
    if not target.is_file() or target.stat().st_size > MAX_RANKING_BYTES:
        raise ValueError("ranking file is missing or too large")
    try:
        text = target.read_text("utf-8")
    except (OSError, UnicodeDecodeError):
        raise ValueError("ranking file is not readable text") from None
    return parse_rankings_yaml(text)


def merge_rankings(*tables: dict[str, float]) -> dict[str, float]:
    """Merge score tables left to right; later sources win per model id."""
    result: dict[str, float] = {}
    for table in tables:
        for model, score in table.items():
            if (isinstance(score, bool) or not isinstance(score, (int, float))
                    or not math.isfinite(score) or not 0 < score <= 1):
                raise ValueError("intelligence scores must be between 0 and 1")
            result[model] = float(score)
    if len(result) > MAX_MODELS:
        raise ValueError("too many ranked models")
    return result


def _normalized_keys(value: str) -> tuple[str, ...]:
    low = value.strip().lower()
    without_parens = _PARENS.sub("", low).strip()
    seen: list[str] = []
    pending = [low, without_parens]
    while pending:
        item = pending.pop(0).strip()
        if not item or item in seen:
            continue
        seen.append(item)
        if "/" in item:
            pending.append(item.rsplit("/", 1)[-1])
        if ":" in item:
            pending.append(item.split(":", 1)[0])
    return tuple(seen)


def intelligence_index(scores: dict[str, float]) -> dict[str, float]:
    """Index scores by exact and bare model names for tolerant matching."""
    index: dict[str, float] = {}
    for model, score in scores.items():
        if not isinstance(model, str) or not model:
            continue
        for key in _normalized_keys(model):
            index[key] = max(index.get(key, 0.0), float(score))
    return index


def resolve_score(model_id: str, index: dict[str, float]) -> float | None:
    """Match a route model id to the best available normalized score."""
    if not isinstance(model_id, str) or not model_id:
        return None
    for key in _normalized_keys(model_id):
        if key in index:
            return index[key]
    return None


def _valid_score(value: object) -> bool:
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and 0 <= value <= 1)


def load_snapshot(path: str | Path) -> dict[str, float]:
    """Load a committed intelligence snapshot ``{models: {id: score}}``."""
    target = Path(path).expanduser()
    if not target.is_file() or target.stat().st_size > MAX_SNAPSHOT_BYTES:
        raise ValueError("intelligence snapshot is missing or too large")
    try:
        raw = json.loads(target.read_text("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        raise ValueError("intelligence snapshot is not valid JSON") from None
    if not isinstance(raw, dict) or raw.get("version") != 1:
        raise ValueError("unsupported intelligence snapshot")
    models = raw.get("models")
    if not isinstance(models, dict) or len(models) > MAX_MODELS:
        raise ValueError("invalid intelligence snapshot models")
    scores: dict[str, float] = {}
    for model, score in models.items():
        if not isinstance(model, str) or not 0 < len(model) <= 512 or not _valid_score(score) or score <= 0:
            raise ValueError("invalid intelligence snapshot score")
        scores[model] = float(score)
    return scores


def write_snapshot(path: str | Path, scores: dict[str, float],
                   sources: list[str], *, generated: str | None = None) -> None:
    """Write an intelligence snapshot atomically."""
    for model, score in scores.items():
        if not isinstance(model, str) or not 0 < len(model) <= 512 or not _valid_score(score) or score <= 0:
            raise ValueError("invalid intelligence score")
    if len(scores) > MAX_MODELS:
        raise ValueError("too many ranked models")
    target = Path(path).expanduser()
    payload = {
        "version": 1,
        "generated": generated or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sources": [str(item)[:512] for item in sources],
        "scale": "0-1",
        "models": dict(sorted(scores.items())),
    }
    encoded = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp = tempfile.mkstemp(dir=target.parent, prefix=".intelligence-")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, target)
    except BaseException:
        try:
            os.unlink(temp)
        except OSError:
            pass
        raise
