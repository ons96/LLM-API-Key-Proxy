#!/usr/bin/env python3
"""Quality-floor check (#1422).

Verifies that the quality floor configuration stays enforceable:

* every virtual model has a valid intelligence floor (``I_floor`` in ``[0, 1]``)
  either explicitly or through the tier-config default;
* every virtual model chain keeps at least one candidate that meets its floor
  whenever benchmark data exists for that chain;
* enough of the configured chain entries are actually grounded in benchmark
  data, and enough chains are verifiable at all (#1440).

A chain without any benchmark row is reported as unverified, not failed: unknown
quality is not the same as low quality. Wholesale unknown is a different thing:
a config where most chains lost their benchmark rows cannot be evaluated, and a
self-optimizing loop could hide a quality regression behind it, so the declared
minimums below turn that into a failure.

Exit code 0 means the floors hold, 1 means at least one floor is broken.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
TIER_CONFIG_PATH = REPO_ROOT / "config" / "tier_config.yaml"
VIRTUAL_MODELS_PATH = REPO_ROOT / "config" / "virtual_models.yaml"
RANKINGS_PATH = REPO_ROOT / "config" / "model_rankings.yaml"
CONFIG_ENV_VAR = "VERIFIER_VIRTUAL_MODELS"
SCORE_METRIC = "composite_score"
SCORE_SCALE = 100.0

# Declared minimums (#1440). Both are calibrated against the committed config
# (27 of 343 chain entries benchmarked = 7.9%; 4 of 18 chains unverified = 22%)
# and against the gutted-config fixture (every chain cut to one entry: 2 of 18
# entries benchmarked = 11%, 16 of 18 chains unverified = 89%). The unverified
# share is what catches a gutted config; the entry coverage catches rankings
# data that no longer grounds the chains at all.
MIN_BENCHMARK_COVERAGE = 0.05
MAX_UNVERIFIED_CHAIN_SHARE = 0.5


def load_yaml(path: Path) -> Dict:
    """Load a YAML mapping from disk."""
    if not path.exists():
        raise FileNotFoundError(str(path))
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def known_scores(rankings: Dict) -> Dict[str, float]:
    """Index benchmark scores by model id and by bare model name."""
    scores: Dict[str, float] = {}
    rows = rankings.get("models", []) if isinstance(rankings, dict) else rankings
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        model_id = str(row.get("id", ""))
        score = (row.get("scores") or {}).get(SCORE_METRIC)
        if not model_id or not isinstance(score, (int, float)) or score < 0:
            continue
        scores[model_id.lower()] = float(score)
        scores[model_id.lower().split("/")[-1]] = float(score)
    return scores


def lookup_score(model: str, scores: Dict[str, float]) -> float | None:
    """Return the benchmark score for a model, if it is known."""
    key = model.strip().lower()
    if key in scores:
        return scores[key]
    bare = key.split("/")[-1]
    return scores.get(bare)


def chain_models(chain: object) -> List[str]:
    """Extract model names from a fallback chain definition."""
    models = []
    if not isinstance(chain, list):
        return models
    for entry in chain:
        if isinstance(entry, dict):
            model = entry.get("model")
            if isinstance(model, str):
                models.append(model)
        elif isinstance(entry, str):
            models.append(entry)
    return models


def floor_for(tier_config: Dict, virtual_model: str) -> float | None:
    """Resolve the intelligence floor for a virtual model."""
    default = tier_config.get("default") or {}
    floors = tier_config.get("virtual_models") or {}
    entry = floors.get(virtual_model)
    source = entry if isinstance(entry, dict) else default
    if not isinstance(source, dict):
        return None
    floor = source.get("I_floor")
    if not isinstance(floor, (int, float)):
        return None
    return float(floor)


def config_path() -> Path:
    """Resolve the virtual-model config to check."""
    override = os.environ.get(CONFIG_ENV_VAR, "").strip()
    return Path(override) if override else VIRTUAL_MODELS_PATH


def run() -> int:
    """Run the quality-floor check."""
    try:
        tier_config = load_yaml(TIER_CONFIG_PATH)
        virtual_models = load_yaml(config_path())
        rankings = load_yaml(RANKINGS_PATH)
    except FileNotFoundError as exc:
        print(f"quality floor: missing configuration {exc}", file=sys.stderr)
        return 1

    scores = known_scores(rankings)
    chains = virtual_models.get("virtual_models") or {}
    if not isinstance(chains, dict) or not chains:
        print("quality floor: no virtual models configured", file=sys.stderr)
        return 1

    violations: List[str] = []
    unverified: List[str] = []
    total_entries = 0
    benchmarked_entries = 0

    for virtual_model, config in sorted(chains.items()):
        floor = floor_for(tier_config, virtual_model)
        if floor is None:
            violations.append(f"{virtual_model}: no valid I_floor in tier_config.yaml")
            continue
        if not 0.0 <= floor <= 1.0:
            violations.append(f"{virtual_model}: I_floor {floor} outside [0, 1]")
            continue
        models = chain_models((config or {}).get("fallback_chain"))
        total_entries += len(models)
        if not models:
            violations.append(f"{virtual_model}: empty fallback chain")
            continue
        known = [
            score
            for score in (lookup_score(model, scores) for model in models)
            if score is not None
        ]
        benchmarked_entries += len(known)
        if not known:
            unverified.append(virtual_model)
            continue
        threshold = floor * SCORE_SCALE
        if max(known) < threshold:
            violations.append(
                f"{virtual_model}: best known score {max(known):.2f} below floor "
                f"{threshold:.2f}"
            )

    for name in unverified:
        print(f"quality floor: {name}: no benchmark row, floor unverified")

    coverage = benchmarked_entries / total_entries if total_entries else 0.0
    if coverage < MIN_BENCHMARK_COVERAGE:
        violations.append(
            f"benchmark coverage {coverage:.1%} "
            f"({benchmarked_entries}/{total_entries} chain entries) is below the "
            f"declared minimum {MIN_BENCHMARK_COVERAGE:.0%}; the chains are no "
            "longer grounded in benchmark data"
        )

    unverified_share = len(unverified) / len(chains)
    if unverified_share > MAX_UNVERIFIED_CHAIN_SHARE:
        violations.append(
            f"{len(unverified)}/{len(chains)} chains ({unverified_share:.0%}) have "
            f"no benchmark data, above the declared maximum "
            f"{MAX_UNVERIFIED_CHAIN_SHARE:.0%}; unknown quality at this scale is a "
            "failure, not a warning"
        )

    if violations:
        print("quality floor: FAILED", file=sys.stderr)
        for line in violations:
            print(f"  - {line}", file=sys.stderr)
        return 1

    print(
        f"quality floor: OK ({len(chains)} virtual models checked, "
        f"{benchmarked_entries}/{total_entries} chain entries benchmarked = "
        f"{coverage:.1%}, {len(unverified)} chains unverified)"
    )
    return 0


def main(argv: List[str]) -> int:
    """CLI entry point."""
    return run()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
