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

MIN_SAMPLES = int(os.getenv("META_LOOP_MIN_SAMPLES", "5"))
LOOKBACK_HOURS = int(os.getenv("META_LOOP_LOOKBACK_HOURS", "24"))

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


def _composite(success_rate: float, avg_latency_ms: float) -> float:
    return round(0.8 * success_rate + 0.2 * _latency_score(avg_latency_ms), 6)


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
        table = None
        for candidate in ("api_calls", "llm_events"):
            if candidate in tables:
                table = candidate
                break
        if table is None:
            return []
        columns = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        provider_col = "provider" if "provider" in columns else None
        model_col = "model" if "model" in columns else None
        if not provider_col or not model_col:
            return []
        success_col = "success" if "success" in columns else None
        latency_col = "response_time_ms" if "response_time_ms" in columns else None
        select = [provider_col, model_col]
        select.append(success_col if success_col else "1")
        select.append(latency_col if latency_col else "0")
        rows = []
        for row in conn.execute(f"SELECT {', '.join(select)} FROM {table}"):
            rows.append(
                {
                    "provider": row[0],
                    "model": row[1],
                    "success": bool(row[2]),
                    "response_time_ms": row[3] or 0,
                }
            )
        return rows
    finally:
        conn.close()


def aggregate(
    telemetry: Optional[Path],
    out_path: Optional[Path] = None,
    report_path: Optional[Path] = None,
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
        latency = row.get("response_time_ms") or 0
        entry["avg_latency_ms"] = round(
            (entry["avg_latency_ms"] * (entry["samples"] - 1) + float(latency))
            / entry["samples"],
            2,
        )

    for entry in stats.values():
        entry["success_rate"] = round(
            entry["successes"] / entry["samples"] if entry["samples"] else 0.0, 6
        )
        entry["score"] = _composite(entry["success_rate"], entry["avg_latency_ms"])

    scorecard = {
        "generated_at": _now_iso(),
        "lookback_hours": LOOKBACK_HOURS,
        "min_samples": MIN_SAMPLES,
        "source": source,
        "total_samples": sum(entry["samples"] for entry in stats.values()),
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
        f"- source: {scorecard.get('source')}",
        f"- total_samples: {scorecard.get('total_samples')}",
        f"- min_samples: {scorecard.get('min_samples')}",
        "",
        "| provider/model | samples | success_rate | avg_latency_ms | score |",
        "| --- | --- | --- | --- | --- |",
    ]
    for key, entry in scorecard.get("models", {}).items():
        lines.append(
            f"| {key} | {entry['samples']} | {entry['success_rate']} | "
            f"{entry['avg_latency_ms']} | {entry['score']} |"
        )
    if not scorecard.get("models"):
        lines.append("| _no telemetry_ | 0 | - | - | - |")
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
    baseline_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate a proposed config. Returns a report; ``ok`` is False on errors.

    ``baseline_path`` is the pre-proposal config. When given, no chain may lose
    entries and no virtual model may disappear: a proposal reorders chains, it
    never trims them. Without that check a proposal that empties every chain
    still passes, because each remaining entry is individually well formed.
    """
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

    if baseline_path is not None:
        baseline_vm: Dict[str, Any] = {}
        try:
            with baseline_path.open() as handle:
                baseline_data = yaml.safe_load(handle) or {}
        except (OSError, yaml.YAMLError) as exc:
            record("baseline_loaded", False, str(exc))
        else:
            record("baseline_loaded", True, str(baseline_path))
            if isinstance(baseline_data, dict):
                loaded = baseline_data.get("virtual_models")
                if isinstance(loaded, dict):
                    baseline_vm = loaded

        if baseline_vm:
            missing = sorted(set(baseline_vm) - set(virtual_models))
            record(
                "baseline_models_kept",
                not missing,
                "dropped: " + ", ".join(missing) if missing else "none dropped",
            )
            shrunk: List[str] = []
            for name, spec in baseline_vm.items():
                if name not in virtual_models:
                    continue
                before = spec.get("fallback_chain") if isinstance(spec, dict) else None
                after_spec = virtual_models[name]
                after = (
                    after_spec.get("fallback_chain")
                    if isinstance(after_spec, dict)
                    else None
                )
                before_n = len(before) if isinstance(before, list) else 0
                after_n = len(after) if isinstance(after, list) else 0
                if after_n < before_n:
                    shrunk.append(f"{name}: {before_n} -> {after_n}")
            record(
                "chains_not_shrunk",
                not shrunk,
                "; ".join(shrunk) if shrunk else "no chain lost entries",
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
        "--fail-on-empty",
        action="store_true",
        help="exit non-zero when the scorecard has no samples (dead telemetry)",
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
    ver.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="pre-proposal config; no chain may lose entries against it",
    )

    rec = sub.add_parser("record", help="persist run state under config/")
    rec.add_argument("--path", type=Path, default=STATE_DIR / "run_state.json")
    rec.add_argument("--payload", type=str, default="{}")

    grd = sub.add_parser("guard", help="fail on changes outside the allowed prefixes")
    grd.add_argument("--allow", action="append", default=[])
    grd.add_argument("--root", type=Path, default=REPO_ROOT)

    args = parser.parse_args(argv)

    if args.command == "aggregate":
        scorecard = aggregate(args.telemetry, args.out, args.report)
        print(
            f"scorecard: {scorecard['total_samples']} samples, "
            f"{len(scorecard['models'])} provider/model pairs"
        )
        if args.fail_on_empty and scorecard["total_samples"] == 0:
            print(
                "aggregate: FAILED - no telemetry samples. The meta-loop is blind "
                "without telemetry, so a green run here would be misleading.",
                file=sys.stderr,
            )
            return 1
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
        report = verify(args.config, args.router_config, args.baseline)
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
