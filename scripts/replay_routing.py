#!/usr/bin/env python3
"""Golden routing replay (#1422, #1440).

Replays the pinned traces in ``scripts/golden/routing_replay.json`` through the
workload-router routing core and diffs the outcome against the pinned golden
expectations. This script never rewrites the golden file: regenerating
expectations is a human-reviewed change because the golden file is protected by
``.github/CODEOWNERS``.

Two replays run, and both must pass:

* ``deployments``: synthetic deployments pinned in the golden file, replayed
  through ``router_core.select``. This pins the routing algorithm itself.
* ``chain_replay``: the same request traces replayed against the *configured*
  fallback chains in ``config/virtual_models.yaml`` (the one file the
  meta-loop may rewrite). Each trace asserts that the virtual model still has
  its pinned minimum number of distinct candidates and that the router selects
  a model that is actually present in the configured chain. Without this
  stage a config edit could empty or gut a chain and the replay would not
  notice, because the synthetic deployments never read the config.

The config path may be overridden with ``VERIFIER_VIRTUAL_MODELS`` (used by
``scripts/verify.py --config`` and by the gutted-config regression test).

Exit code 0 means every trace replayed to its golden decision, 1 means at least
one trace drifted, failed to route, or lost its configured fallback.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "workload-router"))

from router_core import Capability, Deployment, RequestFeatures, select  # noqa: E402

GOLDEN_PATH = REPO_ROOT / "scripts" / "golden" / "routing_replay.json"
VIRTUAL_MODELS_PATH = REPO_ROOT / "config" / "virtual_models.yaml"
CONFIG_ENV_VAR = "VERIFIER_VIRTUAL_MODELS"
# Synthetic capability for configured-chain traces: every chain deployment
# advertises tools and structured output so hard-requirement filters never
# remove candidates, and latency grows with chain priority so the first
# configured candidate wins deterministically.
CHAIN_BASE_LATENCY_MS = 500.0
CHAIN_LATENCY_STEP_MS = 50.0
CHAIN_SUCCESS_RATE = 0.99
CHAIN_CONTEXT_FLOOR = 128_000


def load_golden(path: Path) -> Dict[str, Any]:
    """Load the pinned golden fixture."""
    return json.loads(path.read_text(encoding="utf-8"))


def config_path() -> Path:
    """Resolve the virtual-model config to replay against."""
    override = os.environ.get(CONFIG_ENV_VAR, "").strip()
    return Path(override) if override else VIRTUAL_MODELS_PATH


def build_deployments(entries: List[Dict[str, Any]]) -> List[Deployment]:
    """Materialize golden deployment records."""
    deployments = []
    for entry in entries:
        capability = Capability(entry["capability"])
        deployments.append(
            Deployment(
                deployment_id=entry["deployment_id"],
                capability=capability,
                context_limit=int(entry.get("context_limit", 0)),
                tools=bool(entry.get("tools", False)),
                structured_output=bool(entry.get("structured_output", False)),
                healthy=bool(entry.get("healthy", True)),
                latency_ms=float(entry.get("latency_ms", 1000.0)),
                success_rate=float(entry.get("success_rate", 0.5)),
                provider=entry.get("provider", "unconfigured"),
                model=entry.get("model", ""),
                quota_remaining=entry.get("quota_remaining"),
            )
        )
    return deployments


def features_for(trace: Dict[str, Any], group: str = "") -> RequestFeatures:
    """Build request features from a golden trace."""
    return RequestFeatures(
        prompt=trace.get("prompt", ""),
        context_tokens=int(trace.get("context_tokens", 0)),
        tools=bool(trace.get("tools", False)),
        structured_output=bool(trace.get("structured_output", False)),
        phase=trace.get("phase", ""),
        model_group=group,
    )


def replay_trace(trace: Dict[str, Any], deployments: List[Deployment]) -> str:
    """Replay one trace and return the selected deployment id."""
    return select(features_for(trace), deployments).deployment_id


def configured_chains(path: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Load the configured fallback chains, keyed by virtual model."""
    if not path.exists():
        raise FileNotFoundError(str(path))
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    models = data.get("virtual_models") or {}
    chains: Dict[str, List[Dict[str, Any]]] = {}
    for name, entry in models.items():
        raw = (entry or {}).get("fallback_chain") or []
        chains[str(name)] = [item for item in raw if isinstance(item, dict)]
    return chains


def chain_deployments(
    chain: List[Dict[str, Any]],
    virtual_model: str,
    capability: Capability,
    context_limit: int,
) -> List[Deployment]:
    """Materialize one configured chain as router deployments."""
    deployments = []
    for position, entry in enumerate(chain):
        priority = entry.get("priority")
        rank = priority if isinstance(priority, int) else position + 1
        model = str(entry.get("model", ""))
        provider = str(entry.get("provider", ""))
        deployments.append(
            Deployment(
                deployment_id=f"{virtual_model}:{rank}:{provider}/{model}",
                capability=capability,
                context_limit=context_limit,
                tools=True,
                structured_output=True,
                healthy=True,
                latency_ms=CHAIN_BASE_LATENCY_MS + CHAIN_LATENCY_STEP_MS * rank,
                success_rate=CHAIN_SUCCESS_RATE,
                provider=provider,
                model=model,
                group=virtual_model,
                chain_priority=rank,
            )
        )
    return deployments


def replay_configured_chains(
    golden: Dict[str, Any],
    chains: Dict[str, List[Dict[str, Any]]],
) -> List[str]:
    """Replay every pinned chain trace against the live config."""
    policy = golden.get("chain_replay") or {}
    traces = policy.get("traces") or []
    min_entries = int(policy.get("min_chain_entries", 2))
    if not traces:
        return ["no chain_replay traces are pinned; the config replay is disabled"]

    mismatches: List[str] = []
    for trace in traces:
        name = trace.get("name", "<unnamed>")
        virtual_model = str(trace.get("virtual_model", ""))
        chain = chains.get(virtual_model)
        if chain is None:
            mismatches.append(f"{name}: virtual model {virtual_model!r} is not configured")
            continue

        distinct = {(entry.get("provider"), entry.get("model")) for entry in chain}
        if len(chain) < min_entries or len(distinct) < min_entries:
            mismatches.append(
                f"{name}: chain {virtual_model!r} has {len(chain)} entries "
                f"({len(distinct)} distinct), below the pinned minimum of {min_entries}; "
                "its fallback candidates were removed"
            )
            continue

        try:
            capability = Capability(trace.get("capability", Capability.FAST_GENERAL.value))
        except ValueError:
            mismatches.append(f"{name}: unknown capability {trace.get('capability')!r}")
            continue

        context_limit = max(
            CHAIN_CONTEXT_FLOOR, int(trace.get("context_tokens", 0))
        )
        deployments = chain_deployments(chain, virtual_model, capability, context_limit)
        features = features_for(trace, group=virtual_model)
        try:
            selected = select(features, deployments)
        except LookupError as exc:
            mismatches.append(f"{name}: no eligible candidate in {virtual_model!r} ({exc})")
            continue

        configured_models = {str(entry.get("model", "")) for entry in chain}
        if selected.model not in configured_models:
            mismatches.append(
                f"{name}: selected model {selected.model!r}, which is not in the "
                f"configured chain {virtual_model!r}"
            )

    return mismatches


def run(path: Path, models_path: Path) -> int:
    """Replay every golden trace and report drift."""
    golden = load_golden(path)
    deployments = build_deployments(golden.get("deployments", []))
    traces = golden.get("traces", [])
    if not deployments or not traces:
        print(f"golden replay: malformed golden fixture at {path}", file=sys.stderr)
        return 1

    try:
        chains = configured_chains(models_path)
    except FileNotFoundError:
        print(f"golden replay: missing config {models_path}", file=sys.stderr)
        return 1

    mismatches = []
    for trace in traces:
        name = trace.get("name", "<unnamed>")
        expected = trace.get("expected")
        try:
            actual = replay_trace(trace, deployments)
        except LookupError as exc:
            mismatches.append(f"{name}: no eligible deployment ({exc})")
            continue
        if actual != expected:
            mismatches.append(f"{name}: expected {expected}, got {actual}")

    chain_mismatches = replay_configured_chains(golden, chains)
    mismatches.extend(chain_mismatches)

    if mismatches:
        print("golden replay: FAILED", file=sys.stderr)
        for line in mismatches:
            print(f"  - {line}", file=sys.stderr)
        return 1

    chain_traces = len((golden.get("chain_replay") or {}).get("traces") or [])
    print(
        f"golden replay: OK ({len(traces)} traces matched the golden file, "
        f"{chain_traces} chain traces matched {models_path.name})"
    )
    return 0


def main(argv: List[str]) -> int:
    """CLI entry point."""
    path = Path(argv[1]) if len(argv) > 1 else GOLDEN_PATH
    if not path.exists():
        print(f"golden replay: missing golden file {path}", file=sys.stderr)
        return 1
    return run(path, config_path())


if __name__ == "__main__":
    sys.exit(main(sys.argv))
