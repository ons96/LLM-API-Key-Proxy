#!/usr/bin/env python3
"""Offline replay + scorecard harness for candidate routing policies (#1418).

Replays a corpus of *recorded* outcomes through a candidate
``routing_policy.yaml`` and writes a scorecard that two policies can be
compared on. There is no inference and no network: every outcome was
recorded earlier, either from a telemetry snapshot export or from the frozen
golden fixture.

Usage:
    python3 scripts/replay_routing.py \
        --policy config/routing_policy.yaml \
        --corpus tests/fixtures/golden_routing.jsonl \
        --out /tmp/scorecard.json

Corpus format (JSONL, one recorded outcome per row). Flat rows are the
telemetry-snapshot shape; rows carrying an ``outcomes`` object are the
hand-written golden shape. Both may be mixed.

    {"case_id": "code-gen-01", "category": "code-gen",
     "expected_target": "groq/llama-3.3-70b",
     "target": "groq/llama-3.3-70b", "quality": 0.93,
     "latency_ms": 1104.0, "prompt_tokens": 820, "completion_tokens": 310}

    {"case_id": "code-gen-01", "category": "code-gen",
     "expected_target": "groq/llama-3.3-70b",
     "outcomes": {"default": {"quality": 0.86, "latency_ms": 1680.0}}}

The special target ``default`` is the shipped default chain: what serves a
request when the policy has no entry for its category, or when every policy
target failed.

Scorecard fields: route accuracy, quality-floor pass rate, projected cost,
p50/p95 latency, fallback rate, unpriced rate.

Exit codes:
    0  quality floor held
    1  quality floor breached (the gate)
    2  bad input: missing/unreadable policy or corpus, malformed JSON/YAML
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from proxy_app.routing.routing_policy import (  # noqa: E402
    KNOWN_CATEGORIES,
    REASON_INVALID,
    REASON_VERSION,
    RoutingPolicy,
    parse_routing_policy,
)

try:
    import yaml
except ImportError:  # pragma: no cover - PyYAML is a hard dependency in CI
    yaml = None  # type: ignore[assignment]


EXIT_OK = 0
EXIT_GATE_FAILED = 1
EXIT_INPUT_ERROR = 2

SCHEMA_VERSION = 1
DEFAULT_TARGET = "default"
DEFAULT_QUALITY_FLOOR = 0.70
DEFAULT_MIN_PASS_RATE = 1.0
DEFAULT_PRICES_PATH = ROOT / "config" / "model_prices.yaml"
MAX_REPORTED_FAILURES = 50

# Metric rounding. Fixed decimals keep two runs on the same inputs
# byte-identical, independent of float formatting drift.
_ROUND = 6


class ReplayError(Exception):
    """Bad input: the harness cannot produce a scorecard."""


@dataclass(frozen=True)
class Outcome:
    """One recorded result of routing one case to one target."""

    target: str
    quality: Optional[float] = None
    latency_ms: Optional[float] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: Optional[float] = None
    success: bool = True


@dataclass
class Case:
    """One replayable request plus every recorded candidate outcome."""

    case_id: str
    category: str = ""
    expected_target: Optional[str] = None
    outcomes: Dict[str, Outcome] = field(default_factory=dict)

    def outcome_for(self, target: str) -> Optional[Outcome]:
        return self.outcomes.get(_norm(target))


@dataclass(frozen=True)
class Route:
    """The route the policy would take for one case."""

    case: Case
    target: Optional[str]
    outcome: Optional[Outcome]
    fallback: bool
    reason: str


def _norm(value: Any) -> str:
    """Normalise a target/category name for comparison."""
    return str(value or "").strip().lower()


def _first(row: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return None


def _as_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _as_int(value: Any) -> int:
    number = _as_float(value)
    if number is None:
        return 0
    return int(number)


def _parse_outcome(target: str, raw: Mapping[str, Any]) -> Outcome:
    """Parse one recorded outcome, tolerating telemetry column aliases."""
    quality = _as_float(_first(raw, "quality", "judge_score", "quality_score"))
    latency = _as_float(_first(raw, "latency_ms", "total_ms", "latency"))
    prompt_tokens = _as_int(_first(raw, "prompt_tokens", "input_tokens"))
    completion_tokens = _as_int(_first(raw, "completion_tokens", "output_tokens"))
    cost = _as_float(_first(raw, "cost_usd", "cost"))
    success = raw.get("success")
    if success is None:
        status = _first(raw, "status")
        success = (
            True
            if status is None
            else str(status).strip().lower() in {"ok", "success", "succeeded"}
        )
    return Outcome(
        target=target,
        quality=quality,
        latency_ms=latency,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_usd=cost,
        success=bool(success),
    )


def _case_from_row(row: Mapping[str, Any], index: int) -> Case:
    """Build a case from one corpus row (flat or nested form)."""
    case_id = str(_first(row, "case_id", "id") or f"row-{index}")
    category = str(_first(row, "category", "prompt_category", "task_class") or "")
    expected = _first(row, "expected_target", "expected")
    expected_target = str(expected) if expected is not None else None
    case = Case(case_id=case_id, category=category, expected_target=expected_target)

    nested = row.get("outcomes")
    if isinstance(nested, Mapping):
        for target, raw in nested.items():
            if not isinstance(raw, Mapping):
                continue
            name = str(target)
            case.outcomes[_norm(name)] = _parse_outcome(name, raw)
        return case

    target = _first(row, "target", "resolved_target", "model", "concrete_model")
    name = str(target) if target is not None else DEFAULT_TARGET
    case.outcomes[_norm(name)] = _parse_outcome(name, row)
    return case


def load_corpus(path: Path) -> List[Case]:
    """Read the recorded corpus. Raises :class:`ReplayError` on bad input."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ReplayError(f"cannot read corpus {path}: {exc}") from exc

    cases: Dict[str, Case] = {}
    order: List[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ReplayError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
        if not isinstance(row, Mapping):
            raise ReplayError(f"{path}:{lineno}: row is not a JSON object")

        parsed = _case_from_row(row, lineno)
        existing = cases.get(parsed.case_id)
        if existing is None:
            cases[parsed.case_id] = parsed
            order.append(parsed.case_id)
            continue
        if not existing.category:
            existing.category = parsed.category
        if existing.expected_target is None:
            existing.expected_target = parsed.expected_target
        existing.outcomes.update(parsed.outcomes)

    if not order:
        raise ReplayError(f"corpus {path} contains no cases")
    return [cases[case_id] for case_id in order]


def load_prices(path: Optional[Path]) -> Dict[str, Tuple[float, float]]:
    """Load the price table: target -> (input, output) USD per 1M tokens.

    A missing table is not fatal: every route is then unpriced and shows up
    in ``unpriced_rate``.
    """
    prices: Dict[str, Tuple[float, float]] = {}
    if path is None or yaml is None or not path.exists():
        return prices
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ReplayError(f"cannot parse price table {path}: {exc}") from exc
    if not isinstance(data, Mapping):
        raise ReplayError(f"price table {path} is not a mapping")
    raw_prices = data.get("prices", data)
    if not isinstance(raw_prices, Mapping):
        raise ReplayError(f"price table {path} has no prices mapping")
    for target, raw in raw_prices.items():
        if not isinstance(raw, Mapping):
            continue
        input_price = _as_float(_first(raw, "input_per_mtok", "input", "prompt"))
        output_price = _as_float(_first(raw, "output_per_mtok", "output", "completion"))
        if input_price is None and output_price is None:
            continue
        prices[_norm(target)] = (input_price or 0.0, output_price or 0.0)
    return prices


def load_policy(path: Path) -> Tuple[RoutingPolicy, List[str], List[str]]:
    """Load a candidate policy file.

    Returns ``(policy, unknown_categories, ignored_categories)``. Unlike the
    gateway loader this never degrades to an empty policy: a malformed file
    is an input error, because a silently empty policy would pass the gate
    without having been evaluated at all.
    """
    if yaml is None:
        raise ReplayError("PyYAML is required to read a routing policy")
    if not path.exists():
        raise ReplayError(f"policy file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ReplayError(f"cannot parse policy {path}: {exc}") from exc

    policy = parse_routing_policy(data, source=str(path))
    if policy.reason in {REASON_INVALID, REASON_VERSION}:
        raise ReplayError(f"policy {path} is not a valid routing policy ({policy.reason})")

    raw_categories = data.get("categories") if isinstance(data, Mapping) else None
    if not isinstance(raw_categories, Mapping):
        raw_categories = {}
    unknown = sorted(
        str(name)
        for name in raw_categories
        if isinstance(name, str)
        and _norm(name) not in KNOWN_CATEGORIES
    )
    ignored = sorted(
        str(name)
        for name in raw_categories
        if isinstance(name, str)
        and _norm(name) in KNOWN_CATEGORIES
        and _norm(name) not in policy.categories
    )
    return policy, unknown, ignored


def select_route(case: Case, policy: RoutingPolicy) -> Route:
    """Pick the route the policy would take for one case.

    Policy targets are tried in order. A target with no recorded outcome is
    treated as unavailable and a recorded failure falls through to the next
    target; when every policy target is exhausted the default chain serves
    the request.
    """
    targets = [item.target for item in policy.targets_for(case.category)]
    if not targets:
        outcome = case.outcome_for(DEFAULT_TARGET)
        if outcome is None:
            return Route(case, None, None, False, "no-policy-no-default")
        return Route(case, DEFAULT_TARGET, outcome, False, "default-chain")

    first = _norm(targets[0])
    for target in targets:
        outcome = case.outcome_for(target)
        if outcome is None or not outcome.success:
            continue
        return Route(
            case,
            target,
            outcome,
            _norm(target) != first,
            "policy" if _norm(target) == first else "policy-fallback",
        )

    outcome = case.outcome_for(DEFAULT_TARGET)
    if outcome is None:
        return Route(case, None, None, True, "policy-exhausted")
    return Route(case, DEFAULT_TARGET, outcome, True, "policy-exhausted-default")


def route_cost(outcome: Optional[Outcome], prices: Mapping[str, Tuple[float, float]]) -> Tuple[float, bool]:
    """Projected cost of one served route.

    Returns ``(cost_usd, unpriced)``. A recorded cost wins; otherwise the
    price table prices the route from its token counts. A route with neither
    is unpriced: no cost is projected and it counts in ``unpriced_rate``.
    """
    if outcome is None:
        return 0.0, False
    if outcome.cost_usd is not None:
        return outcome.cost_usd, False
    price = prices.get(_norm(outcome.target))
    if price is None:
        return 0.0, True
    input_price, output_price = price
    cost = (
        outcome.prompt_tokens * input_price + outcome.completion_tokens * output_price
    ) / 1_000_000.0
    return cost, False


def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile (deterministic, no interpolation)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil((pct / 100.0) * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def _quality_passed(route: Route, floor: float) -> bool:
    outcome = route.outcome
    if outcome is None or not outcome.success or outcome.quality is None:
        return False
    return outcome.quality >= floor


def _accuracy(routes: Sequence[Route]) -> Tuple[float, int, int]:
    scored = [r for r in routes if r.case.expected_target is not None]
    if not scored:
        return 0.0, 0, 0
    correct = sum(
        1
        for r in scored
        if r.target is not None
        and _norm(r.target) == _norm(r.case.expected_target)
    )
    return correct / len(scored), correct, len(scored)


def build_scorecard(
    routes: Sequence[Route],
    prices: Mapping[str, Tuple[float, float]],
    quality_floor: float,
    min_pass_rate: float,
    inputs: Mapping[str, Any],
) -> Dict[str, Any]:
    """Assemble the scorecard for a replay."""
    total = len(routes)
    accuracy, accuracy_correct, accuracy_total = _accuracy(routes)

    passed = [r for r in routes if _quality_passed(r, quality_floor)]
    pass_rate = len(passed) / total if total else 0.0

    cost_total = 0.0
    unpriced = 0
    latencies: List[float] = []
    fallbacks = 0
    failed = 0
    for route in routes:
        if route.fallback:
            fallbacks += 1
        if route.outcome is None:
            failed += 1
            continue
        cost, is_unpriced = route_cost(route.outcome, prices)
        cost_total += cost
        if is_unpriced:
            unpriced += 1
        if route.outcome.latency_ms is not None:
            latencies.append(route.outcome.latency_ms)

    by_category: Dict[str, Dict[str, Any]] = {}
    for route in routes:
        bucket = by_category.setdefault(
            route.case.category or "unclassified",
            {"cases": 0, "route_correct": 0, "quality_passed": 0, "fallbacks": 0},
        )
        bucket["cases"] += 1
        if route.case.expected_target is not None and route.target is not None:
            if _norm(route.target) == _norm(route.case.expected_target):
                bucket["route_correct"] += 1
        if _quality_passed(route, quality_floor):
            bucket["quality_passed"] += 1
        if route.fallback:
            bucket["fallbacks"] += 1
    for bucket in by_category.values():
        cases = bucket["cases"]
        bucket["route_accuracy"] = round(bucket["route_correct"] / cases, _ROUND)
        bucket["quality_floor_pass_rate"] = round(bucket["quality_passed"] / cases, _ROUND)
        bucket["fallback_rate"] = round(bucket["fallbacks"] / cases, _ROUND)

    observed = round(pass_rate, _ROUND)
    required = round(min_pass_rate, _ROUND)
    gate_passed = observed >= required
    failing = [
        route.case.case_id
        for route in routes
        if not _quality_passed(route, quality_floor)
    ]

    return {
        "schema_version": SCHEMA_VERSION,
        "route_accuracy": round(accuracy, _ROUND),
        "quality_floor_pass_rate": observed,
        "projected_cost_usd": round(cost_total, _ROUND),
        "latency_p50_ms": round(percentile(latencies, 50), _ROUND),
        "latency_p95_ms": round(percentile(latencies, 95), _ROUND),
        "fallback_rate": round(fallbacks / total, _ROUND) if total else 0.0,
        "unpriced_rate": round(unpriced / total, _ROUND) if total else 0.0,
        "gate": {
            "passed": gate_passed,
            "quality_floor": round(quality_floor, _ROUND),
            "min_pass_rate": required,
            "observed_pass_rate": observed,
            "failing_cases": failing[:MAX_REPORTED_FAILURES],
            "failing_cases_truncated": len(failing) > MAX_REPORTED_FAILURES,
        },
        "counts": {
            "cases": total,
            "route_accuracy_correct": accuracy_correct,
            "route_accuracy_total": accuracy_total,
            "quality_passed": len(passed),
            "fallbacks": fallbacks,
            "unpriced": unpriced,
            "failed_routes": failed,
            "latency_samples": len(latencies),
        },
        "by_category": by_category,
        "inputs": dict(inputs),
    }


def _digest(path: Optional[Path]) -> Optional[str]:
    if path is None or not path.exists():
        return None
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def render_scorecard(scorecard: Mapping[str, Any]) -> str:
    """Human-readable summary of a scorecard."""
    counts = scorecard["counts"]
    gate = scorecard["gate"]
    lines = [
        f"cases: {counts['cases']}  scored: {counts['route_accuracy_total']}",
        f"route accuracy:          {scorecard['route_accuracy']:.4f}",
        f"quality-floor pass rate: {scorecard['quality_floor_pass_rate']:.4f} "
        f"(floor {gate['quality_floor']}, required {gate['min_pass_rate']})",
        f"projected cost (usd):    {scorecard['projected_cost_usd']:.6f}",
        f"latency p50/p95 (ms):    {scorecard['latency_p50_ms']:.1f} / "
        f"{scorecard['latency_p95_ms']:.1f}",
        f"fallback rate:           {scorecard['fallback_rate']:.4f} "
        f"({counts['fallbacks']}/{counts['cases']})",
        f"unpriced rate:           {scorecard['unpriced_rate']:.4f} "
        f"({counts['unpriced']}/{counts['cases']})",
        f"gate: {'PASS' if gate['passed'] else 'FAIL'}",
    ]
    if gate["failing_cases"]:
        lines.append(f"failing cases: {', '.join(gate['failing_cases'])}")
    return "\n".join(lines)


def write_scorecard(path: Path, scorecard: Mapping[str, Any]) -> None:
    """Write the scorecard as deterministic JSON (sorted keys, fixed floats)."""
    text = json.dumps(scorecard, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replay a routing policy over recorded outcomes and score it."
    )
    parser.add_argument("--policy", required=True, help="candidate routing_policy.yaml")
    parser.add_argument("--corpus", required=True, help="recorded corpus (JSONL)")
    parser.add_argument("--out", required=True, help="scorecard output path (JSON)")
    parser.add_argument(
        "--prices",
        default=str(DEFAULT_PRICES_PATH),
        help="price table used to project cost (default: config/model_prices.yaml)",
    )
    parser.add_argument(
        "--quality-floor",
        type=float,
        default=DEFAULT_QUALITY_FLOOR,
        help=f"per-route quality floor (default: {DEFAULT_QUALITY_FLOOR})",
    )
    parser.add_argument(
        "--min-pass-rate",
        type=float,
        default=DEFAULT_MIN_PASS_RATE,
        help=f"required share of routes meeting the floor (default: {DEFAULT_MIN_PASS_RATE})",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    policy_path = Path(args.policy)
    corpus_path = Path(args.corpus)
    out_path = Path(args.out)
    prices_path = Path(args.prices) if args.prices else None

    try:
        policy, unknown, ignored = load_policy(policy_path)
        cases = load_corpus(corpus_path)
        prices = load_prices(prices_path)
        routes = [select_route(case, policy) for case in cases]
        scorecard = build_scorecard(
            routes,
            prices,
            args.quality_floor,
            args.min_pass_rate,
            {
                "policy": {
                    "path": str(policy_path),
                    "sha256": _digest(policy_path),
                    "categories": sorted(policy.categories),
                    "unknown_categories": unknown,
                    "ignored_categories": ignored,
                },
                "corpus": {
                    "path": str(corpus_path),
                    "sha256": _digest(corpus_path),
                    "cases": len(cases),
                },
                "prices": {
                    "path": str(prices_path) if prices_path else "",
                    "sha256": _digest(prices_path),
                    "entries": len(prices),
                },
            },
        )
    except ReplayError as exc:
        print(f"replay_routing: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR

    write_scorecard(out_path, scorecard)
    print(render_scorecard(scorecard))
    print(f"scorecard: {out_path}")
    if unknown:
        print(f"warning: policy names unknown categories: {', '.join(unknown)}")
    if ignored:
        print(f"warning: policy entries ignored (no usable targets): {', '.join(ignored)}")
    return EXIT_OK if scorecard["gate"]["passed"] else EXIT_GATE_FAILED


if __name__ == "__main__":
    sys.exit(main())
