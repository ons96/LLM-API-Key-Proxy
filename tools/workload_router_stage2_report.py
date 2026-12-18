#!/usr/bin/env python3
"""Stage 2 decision-comparison report (task-board #1090).

Aggregates the workload-router dry-run JSONL against the live chains in
config/virtual_models.yaml into a prompt-free report: agreement rate,
disagreement buckets by phase, and no_eligible_deployment share.

The dry-run log stores the model the client asked for. That is often a direct
provider/model name (for example coarena/gpt-6-luna), which has no alias
intent. Those calls are counted separately and stay out of the agreement
ratio, so the gate number only covers calls to aliases with a declared intent.

Read-only: touches nothing but the JSONL and the chain config.

Usage: python3 tools/workload_router_stage2_report.py [jsonl_path] [--chains PATH]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_LOG = REPO / "logs" / "workload-router-dry-run.jsonl"
CHAINS = REPO / "config" / "virtual_models.yaml"

# Alias -> tier the live chain is designed to serve. Agreement = shadow tier
# matches the live alias's intent.
ALIAS_TIER = {
    "coding-fast": "fast_general",
    "coding-elite": "code_implement",
    "chat-elite": "deep_reasoning",
    "chat-smart": "deep_reasoning",
    "chat-fast": "fast_general",
    "auto": None,  # delegated to classifier; always "agree" if tier is valid
}


def live_tier_for(alias: str) -> str | None:
    return ALIAS_TIER.get(alias)


def load_known_aliases(path: Path) -> set[str]:
    """Return the virtual model aliases defined in the chain config."""
    try:
        import yaml
    except ImportError:
        return set()
    try:
        data = yaml.safe_load(path.read_text())
    except Exception:
        return set()
    if not isinstance(data, dict):
        return set()
    models = data.get("virtual_models")
    if isinstance(models, dict):
        return set(models)
    return set()


def classify_live_model(model: str, known_aliases: set[str]) -> str:
    if model in ALIAS_TIER:
        return "declared_alias"
    if model in known_aliases:
        return "other_alias"
    if "/" in model:
        return "direct_model"
    return "unknown_name"


def build_report(
    records: list[dict], known_aliases: set[str], log_path: Path
) -> str:
    total = len(records)
    if not total:
        return "shadow log empty -- nothing to report"

    why = Counter(r.get("why", "") for r in records)
    phase = Counter(r.get("phase", "") or "(none)" for r in records)
    tier = Counter(r.get("tier", "") for r in records)
    deployment = Counter(r.get("deployment") or "(none)" for r in records)

    kinds: Counter[str] = Counter()
    other_aliases: Counter[str] = Counter()
    direct_models: Counter[str] = Counter()
    unknown_names: Counter[str] = Counter()
    alias_tiers: dict[str, Counter[str]] = defaultdict(Counter)

    no_elig = why.get("no_eligible_deployment", 0)
    agree = disagree = 0
    disagree_buckets: Counter[str] = Counter()
    for r in records:
        alias = r.get("live_model", "")
        got = r.get("tier", "")
        kind = classify_live_model(alias, known_aliases)
        kinds[kind] += 1
        if kind == "other_alias":
            other_aliases[alias] += 1
            continue
        if kind == "direct_model":
            direct_models[alias] += 1
            continue
        if kind == "unknown_name":
            unknown_names[alias] += 1
            continue
        alias_tiers[alias][got] += 1
        want = live_tier_for(alias)
        if want is None and alias == "auto":
            agree += 1  # classifier-delegated: any valid tier counts
        elif want == got:
            agree += 1
        else:
            disagree += 1
            disagree_buckets[f"{r.get('phase') or '(none)'}: want {want} got {got}"] += 1

    comparable = agree + disagree
    agreement_rate = (agree / comparable * 100) if comparable else 0.0

    lines: list[str] = []
    lines.append("# Stage 2 shadow report -- workload-router vs live chain")
    lines.append(f"records: {total}  (log: {log_path})")
    lines.append("")
    lines.append("## why distribution (Stage 1 expected set gate)")
    for k, v in why.most_common():
        lines.append(f"  {k or '(empty)'}: {v}")
    lines.append("")
    lines.append("## tier / deployment / phase")
    lines.append(f"  tiers: {dict(tier.most_common())}")
    lines.append(f"  deployments: {dict(deployment.most_common())}")
    lines.append(f"  phases: {dict(phase.most_common())}")
    lines.append("")
    lines.append("## call mix")
    lines.append(f"  aliases with declared intent: {kinds['declared_alias']}")
    lines.append(f"  other virtual-model aliases (no declared intent): {kinds['other_alias']}")
    lines.append(
        f"  direct provider/model requests (no alias intent): {kinds['direct_model']}"
    )
    lines.append(f"  unknown model names: {kinds['unknown_name']}")
    if other_aliases:
        top = ", ".join(f"{k} {v}" for k, v in other_aliases.most_common(10))
        lines.append(f"  other aliases seen: {top}")
    if direct_models:
        top = ", ".join(
            f"{k} {v}" for k, v in direct_models.most_common(10)
        )
        lines.append(f"  top direct models: {top}")
    if unknown_names:
        top = ", ".join(f"{k} {v}" for k, v in unknown_names.most_common(10))
        lines.append(f"  unknown names seen: {top}")
    lines.append("")
    lines.append("## agreement vs live alias intent")
    lines.append(f"  agreement: {agree}/{comparable} ({agreement_rate:.1f}%)")
    lines.append(
        f"  excluded from ratio: {total - comparable} calls without a declared alias intent"
    )
    lines.append(
        f"  no_eligible_deployment share: {no_elig}/{total} ({no_elig / total * 100:.1f}%)"
    )
    if alias_tiers:
        lines.append("  router tier mix per declared alias:")
        for alias, tiers in sorted(
            alias_tiers.items(), key=lambda kv: sum(kv[1].values()), reverse=True
        ):
            mix = ", ".join(f"{k} {v}" for k, v in tiers.most_common(4))
            lines.append(f"    {alias} ({sum(tiers.values())}): {mix}")
    if disagree_buckets:
        lines.append("  disagreement buckets:")
        for k, v in disagree_buckets.most_common():
            lines.append(f"    {k}: {v}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("jsonl_path", nargs="?", default=str(DEFAULT_LOG))
    parser.add_argument("--chains", default=str(CHAINS))
    args = parser.parse_args(argv)

    path = Path(args.jsonl_path)
    if not path.exists():
        print(f"no shadow log at {path} -- nothing to report")
        return 1

    records = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    text = build_report(records, load_known_aliases(Path(args.chains)), path)
    print(text)
    return 0 if records else 1


if __name__ == "__main__":
    raise SystemExit(main())
