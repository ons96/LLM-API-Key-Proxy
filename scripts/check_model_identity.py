#!/usr/bin/env python3
"""
Check Model Identity Resolution (#1443).

Reports unresolved (provider, model) IDs for virtual models that actually
served requests in the last 24 hours. Exits 0 if all resolved, 1 otherwise.

Usage:
    python3 scripts/check_model_identity.py [--db <telemetry_db>] [--config <config_dir>] [--window-h <hours>] [--min-confidence <float>]
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from proxy_app.routing.model_identity import ModelIdentityResolver, get_resolver
from proxy_app.routing.yaml_cache import load_yaml_cached


def load_served_models(
    telemetry_db: str, window_h: int = 24, min_completion_tokens: int = 0
) -> Dict[Tuple[str, str], int]:
    """Load (provider, model) pairs that served requests in the window.

    Returns dict of (provider, model) -> request_count for successful requests.

    The live writer stores success as ``status = 'ok'``; ``'success'`` is
    accepted too because older rows and the tests use it. The filter used to
    read ``status = 'success'`` and require ``completion_tokens > 50``, which
    matched nothing on the real gateway database (every row was 'ok', and all
    but 5 successful rows in a week had a shorter completion), so the served
    count was always zero and the check only ever compared config against
    itself without saying so.
    """
    if not os.path.exists(telemetry_db):
        print(f"Telemetry DB not found: {telemetry_db}", file=sys.stderr)
        return {}

    conn = sqlite3.connect(f"file:{telemetry_db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(llm_events)").fetchall()}
        required = {"provider", "model", "status", "completion_tokens", "ts_start"}
        if not required.issubset(cols):
            print(f"llm_events schema missing required columns: {required - cols}", file=sys.stderr)
            return {}

        has_concrete = {"concrete_provider", "concrete_model"}.issubset(cols)
        cutoff = time.time() - (window_h * 3600)

        token_filter = (
            "AND COALESCE(completion_tokens, 0) >= ?"
            if min_completion_tokens > 0
            else ""
        )
        if has_concrete:
            query = f"""
            SELECT
                COALESCE(NULLIF(concrete_provider, ''), provider) AS provider,
                COALESCE(NULLIF(concrete_model, ''), model) AS model,
                COUNT(*) as cnt
            FROM llm_events
            WHERE ts_start >= ?
              AND status IN ('ok', 'success')
              {token_filter}
              AND provider IS NOT NULL
              AND model IS NOT NULL
            GROUP BY provider, model
            """
        else:
            query = f"""
            SELECT provider, model, COUNT(*) as cnt
            FROM llm_events
            WHERE ts_start >= ?
              AND status IN ('ok', 'success')
              {token_filter}
              AND provider IS NOT NULL
              AND model IS NOT NULL
            GROUP BY provider, model
            """

        params: Tuple = (cutoff,)
        if min_completion_tokens > 0:
            params = (cutoff, min_completion_tokens)
        rows = conn.execute(query, params).fetchall()
        return {(row["provider"], row["model"]): row["cnt"] for row in rows}
    finally:
        conn.close()


def load_virtual_model_chains(config_dir: str) -> Dict[str, List[Tuple[str, str]]]:
    """Load all (provider, model) pairs from virtual_models.yaml fallback chains."""
    vm_path = Path(config_dir) / "virtual_models.yaml"
    if not vm_path.exists():
        print(f"virtual_models.yaml not found: {vm_path}", file=sys.stderr)
        return {}

    try:
        data = load_yaml_cached(str(vm_path), {}) or {}
        virtual_models = data.get("virtual_models", {})
        result: Dict[str, List[Tuple[str, str]]] = {}
        for vm_id, vm_cfg in virtual_models.items():
            chain = vm_cfg.get("fallback_chain", [])
            pairs = []
            for entry in chain:
                if isinstance(entry, dict) and entry.get("provider") and entry.get("model"):
                    pairs.append((entry["provider"], entry["model"]))
            if pairs:
                result[vm_id] = pairs
        return result
    except Exception as exc:
        print(f"Failed to load virtual_models.yaml: {exc}", file=sys.stderr)
        return {}


def main() -> int:
    parser = argparse.ArgumentParser(description="Check model identity resolution coverage")
    parser.add_argument(
        "--db",
        default=os.environ.get("TELEMETRY_DB_PATH", "/dev/shm/telemetry.db"),
        help="Path to telemetry SQLite database",
    )
    parser.add_argument(
        "--config",
        default=str(_REPO_ROOT / "config"),
        help="Config directory path",
    )
    parser.add_argument(
        "--window-h",
        type=int,
        default=24,
        help="Telemetry window in hours (default: 24)",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.5,
        help="Minimum confidence threshold (default: 0.5)",
    )
    parser.add_argument(
        "--min-completion-tokens",
        type=int,
        default=0,
        help=(
            "Ignore rows whose completion is shorter than this (default: 0). "
            "Raise it to skip probe traffic."
        ),
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Verbose output"
    )
    args = parser.parse_args()

    config_dir = args.config

    # Load resolver
    resolver = ModelIdentityResolver.from_config(config_dir)

    # Load virtual model chains (all configured candidates)
    vm_chains = load_virtual_model_chains(config_dir)
    all_chain_pairs: Set[Tuple[str, str]] = set()
    for vm_id, pairs in vm_chains.items():
        all_chain_pairs.update(pairs)

    # Load served models from telemetry
    served = load_served_models(args.db, args.window_h, args.min_completion_tokens)

    # Combine: we care about models that are either in chains OR served traffic
    all_pairs = all_chain_pairs | set(served.keys())

    # Check resolution
    unresolved = resolver.get_unresolved(list(all_pairs), min_confidence=args.min_confidence)

    # Report
    print(f"Model Identity Resolution Check")
    print(f"  Config dir: {config_dir}")
    print(f"  Telemetry DB: {args.db}")
    print(f"  Window: {args.window_h}h")
    print(f"  Min confidence: {args.min_confidence}")
    print(f"  Virtual models: {len(vm_chains)}")
    print(f"  Chain pairs: {len(all_chain_pairs)}")
    token_note = (
        f", >= {args.min_completion_tokens} tok"
        if args.min_completion_tokens
        else ""
    )
    print(f"  Served pairs (ok{token_note}): {len(served)}")
    print(f"  Total unique pairs: {len(all_pairs)}")
    print(f"  Unresolved (conf < {args.min_confidence}): {len(unresolved)}")

    if not served:
        print(
            "  NOTE: no telemetry rows in the window, so this run compared the "
            "configured chains only and says nothing about live traffic"
        )

    if args.verbose or unresolved:
        print()
        print("Resolution details:")
        for provider, model in sorted(all_pairs):
            identity = resolver.resolve(provider, model)
            status = "OK" if identity.confidence >= args.min_confidence else "UNRESOLVED"
            served_cnt = served.get((provider, model), 0)
            print(f"  [{status}] {provider}/{model} -> {identity.provider}/{identity.model} (conf={identity.confidence:.2f})"
                  + (f" served={served_cnt}" if served_cnt else ""))

    if unresolved:
        print(f"\nFAIL: {len(unresolved)} unresolved pairs below confidence {args.min_confidence}")
        for provider, model in sorted(unresolved):
            identity = resolver.resolve(provider, model)
            print(f"  {provider}/{model} -> {identity.provider}/{identity.model} (conf={identity.confidence:.2f})")
        return 1

    print("\nPASS: All pairs resolved with sufficient confidence")
    return 0


if __name__ == "__main__":
    sys.exit(main())
