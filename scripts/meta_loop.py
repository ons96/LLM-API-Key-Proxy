#!/usr/bin/env python3
"""Nightly meta-loop: telemetry -> proposed config -> verification.

The loop runs on a free public runner so the gateway box never pays for the
reasoning step:

    aggregate   telemetry snapshot (JSON or SQLite) -> scorecard
    propose     scorecard + config -> proposed config (writes config/** only)
    verify      proposed config -> pass/fail report
    record      persist the run state under config/meta_loop/
    guard       fail when the working tree changed outside the allowed prefixes

Nothing here talks to a paid API and nothing prints secret values: the scorecard
is derived from telemetry only.

Usage:
    python scripts/meta_loop.py aggregate --telemetry snap.json --out scorecard.json
    python scripts/meta_loop.py propose --scorecard scorecard.json \
        --config config/virtual_models.yaml
    python scripts/meta_loop.py verify --config config/virtual_models.yaml
    python scripts/meta_loop.py guard --allow config
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    import yaml
except ImportError as exc:  # pragma: no cover - dependency guard
    print(f"ERROR: PyYAML required: {exc}", file=sys.stderr)
    sys.exit(1)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "config" / "virtual_models.yaml"
DEFAULT_ROUTER_CONFIG = REPO_ROOT / "config" / "router_config.yaml"
STATE_DIR = REPO_ROOT / "config" / "meta_loop"

# The scorecard is only comparable with another scorecard produced against the
# same golden pins, so every card carries the version (#1459).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from golden_lock import evaluator_version  # noqa: E402

MIN_SAMPLES = int(os.getenv("META_LOOP_MIN_SAMPLES", "5"))
LOOKBACK_HOURS = int(os.getenv("META_LOOP_LOOKBACK_HOURS", "24"))
# Hard cost ceiling (#1424), USD per blended million tokens. A candidate whose
# priciest target projects above this is rejected before verification: passing
# every schema check says nothing about whether the config is affordable.
DEFAULT_COST_CEILING_USD = float(os.getenv("META_LOOP_COST_CEILING_USD", "0.50"))
LOOP_POLICY_PATH = REPO_ROOT / "config" / "loop_policy.yaml"

ENTRY_RE = re.compile(r"^(?P<indent>\s*)- provider:\s*(?P<provider>.*?)\s*$")
MODEL_RE = re.compile(r"^(?P<indent>\s*)model:\s*(?P<model>.*?)\s*$")
PRIORITY_RE = re.compile(r"^(?P<indent>\s*)priority:\s*(?P<priority>\d+)\s*$")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _key(provider: str, model: str) -> str:
    return f"{provider}/{model}"


def _latency_score(avg_latency_ms: float) -> float:
    """Map latency to [0, 1]: 0 ms -> 1.0, 30 s -> 0.5."""
    if avg_latency_ms <= 0:
        return 1.0
    return 1.0 / (1.0 + (avg_latency_ms / 10000.0))


def _percentile(values: List[float], quantile: float) -> Optional[float]:
    """Nearest-rank percentile. None for an empty sample.

    Nearest-rank rather than interpolated: with a handful of calls per model we
    want p95 to be an observed latency, not a number no request ever saw.
    """
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(quantile * len(ordered)) - 1))
    return round(ordered[index], 2)


def _composite(
    success_rate: float,
    avg_latency_ms: float,
    usd_per_mtok: Optional[float] = None,
) -> float:
    """Quality score, with a penalty for models that actually cost money.

    Free and unpriced models score exactly as they did before: this is a
    free-tier gateway, so reweighting quality against cost for everyone would
    move every chain for no benefit. A priced model instead pays a factor of
    ``1 / (1 + usd_per_mtok)`` -- $1 per 1M tokens halves the score -- so it
    has to be genuinely better to outrank a free peer rather than merely
    faster. Unpriced is not penalised: we do not know the price, and the
    scorecard's unpriced_rate already flags the gap.
    """
    score = 0.8 * success_rate + 0.2 * _latency_score(avg_latency_ms)
    if usd_per_mtok and usd_per_mtok > 0:
        score /= 1.0 + float(usd_per_mtok)
    return round(score, 6)


def _model_entry(
    provider: str,
    model: str,
    samples: int,
    successes: int,
    avg_latency_ms: float,
) -> Dict[str, Any]:
    success_rate = successes / samples if samples else 0.0
    return {
        "provider": provider,
        "model": model,
        "samples": samples,
        "successes": successes,
        "success_rate": round(success_rate, 6),
        "avg_latency_ms": round(avg_latency_ms, 2),
        "score": _composite(success_rate, avg_latency_ms),
    }


# ---------------------------------------------------------------------------
# aggregate
# ---------------------------------------------------------------------------


def _rows_from_json(payload: Any) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Return (raw rows, pre-aggregated model stats) for a JSON snapshot."""
    rows: List[Dict[str, Any]] = []
    pre_aggregated: Dict[str, Dict[str, Any]] = {}

    if payload is None:
        return rows, pre_aggregated

    if isinstance(payload, list):
        candidates = payload
    elif isinstance(payload, dict):
        candidates = payload.get("rows") or []
        providers = payload.get("providers")
        if isinstance(providers, dict):
            for name, stats in providers.items():
                if not isinstance(stats, dict):
                    continue
                provider = stats.get("provider") or name.split("/")[0]
                model = stats.get("model") or "/".join(name.split("/")[1:])
                total = int(stats.get("total_calls") or 0)
                successful = int(
                    stats.get("successful_calls")
                    if stats.get("successful_calls") is not None
                    else round((stats.get("success_rate") or 0.0) * total)
                )
                pre_aggregated[_key(provider, model)] = _model_entry(
                    provider,
                    model,
                    total,
                    successful,
                    float(stats.get("avg_latency_ms") or 0.0),
                )
    else:
        return rows, pre_aggregated

    for item in candidates:
        if not isinstance(item, dict):
            continue
        provider = item.get("provider")
        model = item.get("model")
        if not provider or not model:
            continue
        rows.append(item)
    return rows, pre_aggregated


def _rows_from_sqlite(path: Path) -> List[Dict[str, Any]]:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        # Pick the first table that actually carries provider/model rather than
        # the first that exists: a database holding both tables would otherwise
        # read whichever name is listed first and silently aggregate nothing.
        table = None
        columns: set = set()
        for candidate in ("api_calls", "llm_events"):
            if candidate not in tables:
                continue
            candidate_columns = {
                row[1] for row in conn.execute(f"PRAGMA table_info({candidate})")
            }
            if {"provider", "model"}.issubset(candidate_columns):
                table = candidate
                columns = candidate_columns
                break
        if table is None:
            return []
        provider_col = "provider"
        model_col = "model"
        success_col = "success" if "success" in columns else None
        latency_col = "response_time_ms" if "response_time_ms" in columns else None
        # Token columns feed the cost projection (#1416). The live schema names
        # them input_tokens/output_tokens; older snapshots and exports use
        # prompt_tokens/completion_tokens. Absent columns read as zero tokens.
        prompt_col = next(
            (name for name in ("prompt_tokens", "input_tokens") if name in columns),
            None,
        )
        completion_col = next(
            (
                name
                for name in ("completion_tokens", "output_tokens")
                if name in columns
            ),
            None,
        )
        # api_calls names it cost_estimate_usd, llm_events names it cost_usd;
        # either is the per-call spend the price table would otherwise recompute.
        recorded_cost_col = next(
            (
                name
                for name in ("cost_estimate_usd", "cost_usd")
                if name in columns
            ),
            None,
        )
        request_col = (
            "request_id"
            if "request_id" in columns
            else ("rid" if "rid" in columns else None)
        )
        select = [provider_col, model_col]
        select.append(success_col if success_col else "1")
        select.append(latency_col if latency_col else "0")
        select.append(prompt_col if prompt_col else "0")
        select.append(completion_col if completion_col else "0")
        select.append(recorded_cost_col if recorded_cost_col else "NULL")
        select.append(request_col if request_col else "NULL")
        rows = []
        for row in conn.execute(f"SELECT {', '.join(select)} FROM {table}"):
            rows.append(
                {
                    "provider": row[0],
                    "model": row[1],
                    "success": bool(row[2]),
                    "response_time_ms": row[3] or 0,
                    "prompt_tokens": row[4] or 0,
                    "completion_tokens": row[5] or 0,
                    "cost_estimate_usd": row[6],
                    "request_id": row[7],
                }
            )
        return rows
    finally:
        conn.close()


def _price_table() -> Any:
    """Load the static price table (#1416).

    A missing table or a broken import prices nothing: every model then shows
    ``cost_usd: null`` and the scorecard's unpriced_rate is 1.0, which is the
    honest answer -- a silent 0.0 would make the loop think free-tier traffic
    was the whole story.
    """
    sys.path.insert(0, str(REPO_ROOT / "src"))
    try:
        from proxy_app.telemetry.costs import PriceTable
    except Exception:  # pragma: no cover - import guard
        return None
    return PriceTable.load()


def _policy_ceiling(path: Optional[Path] = None) -> Optional[float]:
    """USD/Mtok cap from ``config/loop_policy.yaml``.

    The policy file is the configured source; the env constant is only a
    fallback for a missing or unreadable file. ``enabled: false`` means no cap.
    """
    policy_path = path or LOOP_POLICY_PATH
    if not policy_path.exists():
        return DEFAULT_COST_CEILING_USD
    try:
        data = yaml.safe_load(policy_path.read_text()) or {}
    except Exception:
        return DEFAULT_COST_CEILING_USD
    section = data.get("cost_ceiling")
    if not isinstance(section, dict):
        return DEFAULT_COST_CEILING_USD
    if section.get("enabled") is False:
        return None
    value = section.get("max_usd_per_mtok")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return DEFAULT_COST_CEILING_USD
    return float(value)


def _load_price_table(path: Optional[Path] = None) -> Any:
    """PriceTable for an explicit path, or the repository default."""
    table = _price_table()
    if path is None:
        return table
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from proxy_app.telemetry.costs import PriceTable

    return PriceTable.load(path)


def _candidate_targets(config_path: Path) -> List[str]:
    """Every provider/model a candidate config can serve, sorted."""
    with config_path.open() as handle:
        data = yaml.safe_load(handle) or {}
    targets = set()
    for spec in (data.get("virtual_models") or {}).values():
        if not isinstance(spec, dict):
            continue
        for entry in spec.get("fallback_chain") or []:
            if not isinstance(entry, dict):
                continue
            provider = entry.get("provider")
            model = entry.get("model")
            if provider and model:
                targets.add(_key(str(provider), str(model)))
    return sorted(targets)


def _blend_weights(scorecard: Dict[str, Any]) -> Tuple[int, int]:
    """Prompt/completion mix actually observed, so the projection prices real
    traffic shape instead of an arbitrary 50/50 split."""
    prompt = completion = 0
    for entry in (scorecard.get("models") or {}).values():
        prompt += int(entry.get("prompt_tokens") or 0)
        completion += int(entry.get("completion_tokens") or 0)
    if prompt + completion == 0:
        return 1, 1
    return prompt, completion


def project_cost(
    config_path: Path,
    scorecard: Dict[str, Any],
    table: Optional[Any] = None,
    ceiling_usd: Optional[float] = None,
) -> Dict[str, Any]:
    """Project the unit price of a candidate config and test it against a cap.

    Every price is USD per million tokens, blended with the token mix the
    scorecard observed. An unpriced target stays unpriced: it is counted and
    never silently read as 0.0, so a table gap cannot look like a free model.
    """
    table = table if table is not None else _price_table()
    prompt, completion = _blend_weights(scorecard)
    denom = prompt + completion

    targets: Dict[str, Dict[str, Any]] = {}
    priced: List[float] = []
    unpriced: List[str] = []
    for target in _candidate_targets(config_path):
        rates = table.rates(target) if table is not None else None
        if rates is None:
            targets[target] = {"usd_per_mtok": None, "priced": False}
            unpriced.append(target)
            continue
        input_rate, output_rate = rates
        unit = (prompt * input_rate + completion * output_rate) / denom
        targets[target] = {"usd_per_mtok": round(unit, 6), "priced": True}
        priced.append(unit)

    over = [
        target
        for target, info in targets.items()
        if ceiling_usd is not None
        and info["priced"]
        and (info["usd_per_mtok"] or 0.0) > ceiling_usd
    ]
    return {
        "generated_at": _now_iso(),
        "config": str(config_path),
        "ceiling_usd_per_mtok": ceiling_usd,
        "ok": not over,
        "over_ceiling": over,
        "max_usd_per_mtok": round(max(priced), 6) if priced else None,
        "mean_usd_per_mtok": round(sum(priced) / len(priced), 6) if priced else None,
        "priced_targets": len(priced),
        "unpriced_targets": len(unpriced),
        "unpriced_rate": (
            round(len(unpriced) / len(targets), 6) if targets else 0.0
        ),
        "targets": targets,
    }


def aggregate(
    telemetry: Optional[Path],
    out_path: Optional[Path] = None,
    report_path: Optional[Path] = None,
    prices: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a scorecard from a telemetry snapshot."""
    rows: List[Dict[str, Any]] = []
    pre_aggregated: Dict[str, Dict[str, Any]] = {}
    source = "none"

    if telemetry is not None and telemetry.exists():
        source = str(telemetry)
        if telemetry.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
            rows = _rows_from_sqlite(telemetry)
        else:
            with telemetry.open() as handle:
                rows, pre_aggregated = _rows_from_json(json.load(handle))

    stats: Dict[str, Dict[str, Any]] = dict(pre_aggregated)
    # Latency samples per model feed p50/p95; they are dropped from the written
    # scorecard so a large snapshot does not become a large JSON file.
    latencies: Dict[str, List[float]] = {}
    # request_id -> attempt count, for the fallback rate. Only populated when
    # the snapshot records request ids.
    attempts: Dict[str, int] = {}
    for row in rows:
        provider = str(row.get("provider"))
        model = str(row.get("model"))
        key = _key(provider, model)
        entry = stats.get(key)
        if entry is None:
            entry = _model_entry(provider, model, 0, 0, 0.0)
            stats[key] = entry
        entry["samples"] += 1
        if row.get("success"):
            entry["successes"] += 1
        entry["prompt_tokens"] = entry.get("prompt_tokens", 0) + int(
            row.get("prompt_tokens") or 0
        )
        entry["completion_tokens"] = entry.get("completion_tokens", 0) + int(
            row.get("completion_tokens") or 0
        )
        recorded = row.get("cost_estimate_usd")
        if recorded is not None:
            entry["recorded_cost_usd"] = entry.get("recorded_cost_usd", 0.0) + float(
                recorded
            )
        latency = row.get("response_time_ms") or 0
        latencies.setdefault(key, []).append(float(latency))
        request_id = row.get("request_id")
        if request_id:
            attempts[str(request_id)] = attempts.get(str(request_id), 0) + 1
        entry["avg_latency_ms"] = round(
            (entry["avg_latency_ms"] * (entry["samples"] - 1) + float(latency))
            / entry["samples"],
            2,
        )

    table = prices if prices is not None else _price_table()
    priced_models = 0
    unpriced_models = 0
    cost_total = 0.0
    for key, entry in stats.items():
        entry["success_rate"] = round(
            entry["successes"] / entry["samples"] if entry["samples"] else 0.0, 6
        )
        samples = latencies.get(key, [])
        entry["p50_latency_ms"] = _percentile(samples, 0.50)
        entry["p95_latency_ms"] = _percentile(samples, 0.95)
        entry.setdefault("prompt_tokens", 0)
        entry.setdefault("completion_tokens", 0)
        recorded = entry.pop("recorded_cost_usd", None)
        tokens = entry["prompt_tokens"] + entry["completion_tokens"]
        if recorded is not None and tokens == 0:
            # The live schema stores cost per call. With no token counts to
            # price, use the recorded spend instead of calling the model free.
            entry["cost_usd"] = round(recorded, 6)
            entry["priced"] = True
            entry["free"] = recorded == 0
            entry["cost_source"] = "recorded"
        elif table is not None:
            cost = table.estimate(
                entry["prompt_tokens"], entry["completion_tokens"], _key(entry["provider"], entry["model"])
            )
            entry["cost_usd"] = cost.usd
            entry["priced"] = cost.priced
            entry["free"] = cost.free
            entry["cost_source"] = "table"
        else:
            entry["cost_usd"] = None
            entry["priced"] = False
            entry["free"] = False
            entry["cost_source"] = "none"
        if entry["priced"]:
            priced_models += 1
            cost_total += entry["cost_usd"] or 0.0
        else:
            unpriced_models += 1
        # Blended unit price, not total spend: total spend would penalise a
        # model for being popular rather than for being expensive.
        if entry["priced"] and not entry["free"] and tokens > 0:
            entry["usd_per_mtok"] = round(entry["cost_usd"] * 1_000_000 / tokens, 6)
        else:
            entry["usd_per_mtok"] = None
        entry["score"] = _composite(
            entry["success_rate"], entry["avg_latency_ms"], entry["usd_per_mtok"]
        )

    fallback_requests = sum(1 for count in attempts.values() if count > 1)
    scorecard = {
        "generated_at": _now_iso(),
        "evaluator_version": evaluator_version(),
        "lookback_hours": LOOKBACK_HOURS,
        "min_samples": MIN_SAMPLES,
        "source": source,
        "total_samples": sum(entry["samples"] for entry in stats.values()),
        "requests": len(attempts) or None,
        "fallback_requests": fallback_requests if attempts else None,
        "fallback_rate": (
            round(fallback_requests / len(attempts), 6) if attempts else None
        ),
        "cost_usd_total": round(cost_total, 6),
        "priced_models": priced_models,
        "unpriced_models": unpriced_models,
        "unpriced_rate": (
            round(unpriced_models / len(stats), 6) if stats else 0.0
        ),
        "models": dict(sorted(stats.items())),
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as handle:
            json.dump(scorecard, handle, indent=2, sort_keys=True)
            handle.write("\n")

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_scorecard_markdown(scorecard))

    return scorecard


def render_scorecard_markdown(scorecard: Dict[str, Any]) -> str:
    lines = [
        "# Meta-loop scorecard",
        "",
        f"- generated_at: {scorecard.get('generated_at')}",
        f"- evaluator_version: {scorecard.get('evaluator_version')}",
        f"- source: {scorecard.get('source')}",
        f"- total_samples: {scorecard.get('total_samples')}",
        f"- min_samples: {scorecard.get('min_samples')}",
        f"- cost_usd_total: {scorecard.get('cost_usd_total')}",
        f"- unpriced_rate: {scorecard.get('unpriced_rate')} "
        f"({scorecard.get('unpriced_models')} of {len(scorecard.get('models') or {})} models unpriced)",
        f"- fallback_rate: {scorecard.get('fallback_rate')} "
        f"({scorecard.get('fallback_requests')} of {scorecard.get('requests')} requests)",
        "",
        "| provider/model | samples | success_rate | avg_latency_ms | p50_latency_ms | p95_latency_ms | score | cost_usd | usd_per_mtok | priced |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, entry in scorecard.get("models", {}).items():
        cost = entry.get("cost_usd")
        unit = entry.get("usd_per_mtok")
        priced = "free" if entry.get("free") else ("yes" if entry.get("priced") else "unpriced")
        p50 = entry.get("p50_latency_ms")
        p95 = entry.get("p95_latency_ms")
        lines.append(
            f"| {key} | {entry['samples']} | {entry['success_rate']} | "
            f"{entry['avg_latency_ms']} | "
            f"{'null' if p50 is None else p50} | {'null' if p95 is None else p95} | "
            f"{entry['score']} | "
            f"{'null' if cost is None else cost} | "
            f"{'null' if unit is None else unit} | {priced} |"
        )
    if not scorecard.get("models"):
        lines.append("| _no telemetry_ | 0 | - | - | - | - | - | - | - | - |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# propose
# ---------------------------------------------------------------------------


def _parse_entry_blocks(lines: List[str]) -> List[Dict[str, Any]]:
    """Split the file into chain entry blocks (provider/model/priority)."""
    blocks: List[Dict[str, Any]] = []
    index = 0
    while index < len(lines):
        match = ENTRY_RE.match(lines[index])
        if not match:
            index += 1
            continue
        block: Dict[str, Any] = {
            "start": index,
            "indent": match.group("indent"),
            "provider": match.group("provider"),
            "model": None,
            "priority": None,
            "model_prefix": None,
            "priority_prefix": None,
        }
        cursor = index + 1
        while cursor < len(lines):
            model_match = MODEL_RE.match(lines[cursor])
            if model_match:
                block["model"] = model_match.group("model")
                block["model_prefix"] = model_match.group("indent")
                cursor += 1
                continue
            priority_match = PRIORITY_RE.match(lines[cursor])
            if priority_match:
                block["priority"] = int(priority_match.group("priority"))
                block["priority_prefix"] = priority_match.group("indent")
                cursor += 1
                continue
            break
        if block["model"] is None or block["priority"] is None:
            index += 1
            continue
        block["end"] = cursor
        block["entries"] = [block]
        blocks.append(block)
        index = cursor
    return blocks


def _group_blocks(blocks: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Group contiguous entry blocks into chains."""
    chains: List[List[Dict[str, Any]]] = []
    current: List[Dict[str, Any]] = []
    previous_end = None
    for block in blocks:
        if previous_end is not None and block["start"] == previous_end:
            current.append(block)
        else:
            if current:
                chains.append(current)
            current = [block]
        previous_end = block["end"]
    if current:
        chains.append(current)
    return chains


def _chain_name(lines: List[str], start: int) -> str:
    """Best-effort virtual model name for a chain block."""
    for index in range(start - 1, -1, -1):
        line = lines[index]
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = re.match(r"^\s{2}(?P<name>[^\s:#][^:]*):\s*$", line)
        if match:
            return match.group("name").strip()
        if line and not line.startswith(" "):
            break
    return "unknown"


def _render_chain(chain: List[Dict[str, Any]], base_priority: int) -> List[str]:
    rendered: List[str] = []
    for offset, entry in enumerate(chain):
        indent = entry["indent"]
        model_prefix = entry["model_prefix"] or (indent + "  ")
        priority_prefix = entry["priority_prefix"] or (indent + "  ")
        rendered.append(f"{indent}- provider: {entry['provider']}")
        rendered.append(f"{model_prefix}model: {entry['model']}")
        rendered.append(f"{priority_prefix}priority: {base_priority + offset}")
    return rendered


def propose(
    config_path: Path,
    scorecard: Dict[str, Any],
    inject_bad: bool = False,
) -> Dict[str, Any]:
    """Reorder fallback chains using the scorecard. Returns a proposal report."""
    if not config_path.exists():
        raise FileNotFoundError(f"config not found: {config_path}")

    models = scorecard.get("models") or {}
    min_samples = int(scorecard.get("min_samples") or MIN_SAMPLES)
    scored = {
        key: entry
        for key, entry in models.items()
        if int(entry.get("samples") or 0) >= min_samples
    }

    text = config_path.read_text()
    lines = text.splitlines()
    trailing_newline = text.endswith("\n")

    chains = _group_blocks(_parse_entry_blocks(lines))
    chain_bounds = {
        id(chain): (chain[0]["start"], chain[-1]["end"]) for chain in chains
    }
    chain_names = {
        id(chain): _chain_name(lines, chain[0]["start"]) for chain in chains
    }
    chain_base = {id(chain): chain[0]["priority"] for chain in chains}
    reordered_chains: List[str] = []
    reordered_ids: set = set()

    for chain in chains:
        sampled_positions = []
        sampled_entries = []
        for position, entry in enumerate(chain):
            key = _key(entry["provider"], entry["model"])
            stats = scored.get(key)
            if stats is None:
                continue
            sampled_positions.append(position)
            sampled_entries.append((stats, entry))
        if len(sampled_entries) < 2:
            continue
        ordered = sorted(
            sampled_entries,
            key=lambda item: (
                -float(item[0].get("score") or 0.0),
                float(item[0].get("avg_latency_ms") or 0.0),
                item[1]["provider"],
                item[1]["model"],
            ),
        )
        if [entry for _, entry in ordered] == [
            chain[position] for position in sampled_positions
        ]:
            continue
        for position, (_, entry) in zip(sampled_positions, ordered):
            chain[position] = entry
        reordered_ids.add(id(chain))
        reordered_chains.append(chain_names[id(chain)])

    if reordered_ids:
        new_lines: List[str] = []
        cursor = 0
        for chain in chains:
            start, end = chain_bounds[id(chain)]
            new_lines.extend(lines[cursor:start])
            if id(chain) in reordered_ids:
                new_lines.extend(_render_chain(chain, chain_base[id(chain)]))
            else:
                new_lines.extend(lines[start:end])
            cursor = end
        new_lines.extend(lines[cursor:])
        config_path.write_text("\n".join(new_lines) + ("\n" if trailing_newline else ""))

    if inject_bad:
        _inject_bad_proposal(config_path)

    return {
        "generated_at": _now_iso(),
        "config": str(config_path),
        "changed": bool(reordered_ids) or inject_bad,
        "reordered": bool(reordered_ids),
        "reordered_chains": reordered_chains,
        "scored_models": len(scored),
        "inject_bad": inject_bad,
    }


def _inject_bad_proposal(config_path: Path) -> None:
    """Deliberately break the proposal so the verifier rejects it."""
    lines = config_path.read_text().splitlines()
    blocks = _parse_entry_blocks(lines)
    if not blocks:
        return
    first = blocks[0]
    lines[first["start"]] = f"{first['indent']}- provider: ''"
    if len(blocks) > 1 and blocks[1]["priority_prefix"] is not None:
        lines[blocks[1]["start"] + 2] = (
            f"{blocks[1]['priority_prefix']}priority: {first['priority']}"
        )
    config_path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------


def verify(
    config_path: Path,
    router_config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate a proposed config. Returns a report; ``ok`` is False on errors."""
    errors: List[str] = []
    checks: List[Dict[str, Any]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": ok, "detail": detail})
        if not ok:
            errors.append(f"{name}: {detail}")

    if not config_path.exists():
        record("config_exists", False, f"{config_path} does not exist")
        return {"ok": False, "checks": checks, "errors": errors}

    record("config_exists", True, str(config_path))

    try:
        with config_path.open() as handle:
            data = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        record("yaml_parses", False, str(exc))
        return {"ok": False, "checks": checks, "errors": errors}
    record("yaml_parses", True, "parsed")

    if not isinstance(data, dict):
        record("top_level_mapping", False, "top level is not a mapping")
        return {"ok": False, "checks": checks, "errors": errors}
    record("top_level_mapping", True, "mapping")

    virtual_models = data.get("virtual_models")
    if not isinstance(virtual_models, dict) or not virtual_models:
        record("virtual_models_present", False, "virtual_models missing or empty")
        return {"ok": False, "checks": checks, "errors": errors}
    record("virtual_models_present", True, f"{len(virtual_models)} virtual models")

    known_providers = _known_providers(router_config_path)
    if known_providers is None:
        record("providers_known", True, "router config unavailable, check skipped")
    else:
        unknown = sorted(
            {
                entry.get("provider")
                for spec in virtual_models.values()
                if isinstance(spec, dict)
                for entry in (spec.get("fallback_chain") or [])
                if isinstance(entry, dict)
                and entry.get("provider")
                and entry["provider"] not in known_providers
            }
        )
        record(
            "providers_known",
            not unknown,
            "unknown providers: " + ", ".join(unknown) if unknown else "all known",
        )

    for name, spec in virtual_models.items():
        if not isinstance(spec, dict):
            record(f"chain[{name}]", False, "virtual model is not a mapping")
            continue
        chain = spec.get("fallback_chain")
        if not isinstance(chain, list) or not chain:
            record(f"chain[{name}]", False, "fallback_chain missing or empty")
            continue
        problems: List[str] = []
        priorities: List[int] = []
        seen: set = set()
        for entry in chain:
            if not isinstance(entry, dict):
                problems.append("entry is not a mapping")
                continue
            provider = entry.get("provider")
            model = entry.get("model")
            if not isinstance(provider, str) or not provider.strip():
                problems.append("provider must be a non-empty string")
            if not isinstance(model, str) or not model.strip():
                problems.append("model must be a non-empty string")
            priority = entry.get("priority")
            if not isinstance(priority, int) or isinstance(priority, bool):
                problems.append("priority must be an integer")
            else:
                priorities.append(priority)
            pair = (provider, model)
            if pair in seen:
                problems.append(f"duplicate entry {provider}/{model}")
            seen.add(pair)
        if priorities and sorted(priorities) != list(range(1, len(chain) + 1)):
            problems.append("priorities must be unique and cover 1..N")
        record(
            f"chain[{name}]",
            not problems,
            "; ".join(problems) if problems else f"{len(chain)} entries",
        )

    return {
        "generated_at": _now_iso(),
        "config": str(config_path),
        "ok": not errors,
        "checks": checks,
        "errors": errors,
    }


def _known_providers(router_config_path: Optional[Path]) -> Optional[set]:
    if router_config_path is None or not router_config_path.exists():
        return None
    try:
        with router_config_path.open() as handle:
            data = yaml.safe_load(handle) or {}
    except yaml.YAMLError:
        return None
    providers = data.get("providers")
    if isinstance(providers, dict):
        return set(providers)
    if isinstance(providers, list):
        return {str(item) for item in providers}
    return None


# ---------------------------------------------------------------------------
# guard / record
# ---------------------------------------------------------------------------


def guard(allow: Iterable[str], root: Path = REPO_ROOT) -> List[str]:
    """Return the working-tree paths that are outside the allowed prefixes."""
    prefixes = tuple(prefix.strip("/") for prefix in allow if prefix.strip())
    proc = subprocess.run(
        ["git", "status", "--porcelain", "-uall"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git status failed: {proc.stderr.strip()}")
    offenders: List[str] = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        path = line[3:].strip()
        if " -> " in path:
            path = path.split(" -> ", 1)[1].strip()
        path = path.strip('"')
        if prefixes and any(
            path == prefix or path.startswith(prefix + "/") for prefix in prefixes
        ):
            continue
        offenders.append(path)
    return sorted(set(offenders))


def record_state(
    state_path: Path,
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    """Persist run state under config/ so a proposal PR always has content."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    existing: Dict[str, Any] = {}
    if state_path.exists():
        try:
            existing = json.loads(state_path.read_text())
        except json.JSONDecodeError:
            existing = {}
    existing.update(payload)
    existing["updated_at"] = _now_iso()
    with state_path.open("w") as handle:
        json.dump(existing, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return existing


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open() as handle:
        return json.load(handle)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    agg = sub.add_parser("aggregate", help="build a scorecard from telemetry")
    agg.add_argument("--telemetry", type=Path, default=None)
    agg.add_argument("--out", type=Path, default=None)
    agg.add_argument("--report", type=Path, default=None)
    agg.add_argument(
        "--prices",
        type=Path,
        default=None,
        help="price table for cost projection (default: config/model_prices.yaml)",
    )

    prop = sub.add_parser("propose", help="propose a config change from a scorecard")
    prop.add_argument("--scorecard", type=Path, required=True)
    prop.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    prop.add_argument("--out-json", type=Path, default=None)
    prop.add_argument(
        "--inject-bad",
        action="store_true",
        help="deliberately break the proposal (exercises the PR path)",
    )

    ver = sub.add_parser("verify", help="verify a proposed config")
    ver.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ver.add_argument("--router-config", type=Path, default=DEFAULT_ROUTER_CONFIG)
    ver.add_argument("--report", type=Path, default=None)

    cei = sub.add_parser(
        "ceiling", help="reject a candidate whose projected cost exceeds the cap"
    )
    cei.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    cei.add_argument("--scorecard", type=Path, required=True)
    cei.add_argument("--prices", type=Path, default=None)
    cei.add_argument(
        "--ceiling-usd",
        type=float,
        default=None,
        help=(
            "max USD per blended million tokens (default: "
            f"cost_ceiling.max_usd_per_mtok, else {DEFAULT_COST_CEILING_USD})"
        ),
    )
    cei.add_argument(
        "--no-ceiling", action="store_true", help="report the projection only"
    )
    cei.add_argument("--report", type=Path, default=None)

    rec = sub.add_parser("record", help="persist run state under config/")
    rec.add_argument("--path", type=Path, default=STATE_DIR / "run_state.json")
    rec.add_argument("--payload", type=str, default="{}")

    grd = sub.add_parser("guard", help="fail on changes outside the allowed prefixes")
    grd.add_argument("--allow", action="append", default=[])
    grd.add_argument("--root", type=Path, default=REPO_ROOT)

    args = parser.parse_args(argv)

    if args.command == "aggregate":
        table = _load_price_table(args.prices) if args.prices is not None else None
        scorecard = aggregate(args.telemetry, args.out, args.report, prices=table)
        print(
            f"scorecard: {scorecard['total_samples']} samples, "
            f"{len(scorecard['models'])} provider/model pairs"
        )
        return 0

    if args.command == "propose":
        scorecard = _load_json(args.scorecard)
        report = propose(args.config, scorecard, inject_bad=args.inject_bad)
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            with args.out_json.open("w") as handle:
                json.dump(report, handle, indent=2, sort_keys=True)
                handle.write("\n")
        print(json.dumps(report, sort_keys=True))
        return 0

    if args.command == "verify":
        report = verify(args.config, args.router_config)
        if args.report is not None:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("w") as handle:
                json.dump(report, handle, indent=2, sort_keys=True)
                handle.write("\n")
        if report["ok"]:
            print(f"verify: OK ({len(report['checks'])} checks)")
            return 0
        print("verify: FAILED")
        for error in report["errors"]:
            print(f"  - {error}")
        return 1

    if args.command == "ceiling":
        scorecard = _load_json(args.scorecard)
        ceiling = None
        if not args.no_ceiling:
            ceiling = (
                args.ceiling_usd
                if args.ceiling_usd is not None
                else _policy_ceiling()
            )
        report = project_cost(
            args.config,
            scorecard,
            table=_load_price_table(args.prices),
            ceiling_usd=ceiling,
        )
        if args.report is not None:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("w") as handle:
                json.dump(report, handle, indent=2, sort_keys=True)
                handle.write("\n")
        if report["ok"]:
            print(
                f"ceiling: OK (max {report['max_usd_per_mtok']} <= "
                f"{report['ceiling_usd_per_mtok']} USD/Mtok, "
                f"{report['unpriced_targets']} unpriced)"
            )
            return 0
        print("ceiling: REJECTED")
        print(
            f"  projected max {report['max_usd_per_mtok']} USD/Mtok > "
            f"cap {report['ceiling_usd_per_mtok']}"
        )
        for target in report["over_ceiling"]:
            print(f"  - {target}")
        return 3

    if args.command == "record":
        payload = json.loads(args.payload)
        state = record_state(args.path, payload)
        print(json.dumps(state, sort_keys=True))
        return 0

    if args.command == "guard":
        offenders = guard(args.allow, args.root)
        if offenders:
            print("guard: changes outside the allowed prefixes:")
            for path in offenders:
                print(f"  - {path}")
            return 1
        print("guard: OK")
        return 0

    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
