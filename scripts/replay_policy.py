#!/usr/bin/env python3
"""Replay ``tests/fixtures/golden_routing.jsonl`` against a routing policy (#1417).

The corpus is a small, synthetic, deterministic set of prompts. Each entry names
the task class it is *meant* to be and the capabilities any model serving it
must have. Replaying it answers three separate questions, which are deliberately
not collapsed into one number:

1. **capability check** - does the prompt actually produce the capabilities the
   entry declares? (a vision prompt must extract VISION, and so on.) This is an
   error, not a score.
2. **policy check** - for every category ``config/routing_policy.yaml`` names,
   does every target exist as ``provider/model`` in ``config/virtual_models.yaml``?
   A proposal that invents a model, or names one no chain can reach, fails here.
3. **classifier agreement** - how often the classifier's task class matches the
   corpus label. This is a *measurement*, not a pass/fail on its own; it is
   gated at ``--min-agreement`` so a regression is caught and an improvement is
   the only way the floor may move.

Exit 0 when 1 and 2 are clean and agreement meets the floor, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from proxy_app.routing.request_features import (  # noqa: E402
    Capabilities,
    extract_request_features,
)
from proxy_app.routing.routing_policy import load_routing_policy  # noqa: E402

DEFAULT_CORPUS = REPO_ROOT / "tests" / "fixtures" / "golden_routing.jsonl"
DEFAULT_POLICY = REPO_ROOT / "config" / "routing_policy.yaml"
DEFAULT_VIRTUAL_MODELS = REPO_ROOT / "config" / "virtual_models.yaml"

# Floor for classifier agreement. RATCHET: raise it as the classifier improves;
# never lower it to make a change pass. At 1.0 because the corpus is frozen and
# every entry is unambiguous: adding an entry means teaching the classifier to
# classify it (or the floor moves down, which is the thing this constant
# exists to prevent).
DEFAULT_MIN_AGREEMENT = 1.0

# The replay is the evaluator, so its scorecard records which pinned question it
# answered (#1459).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from golden_lock import evaluator_version  # noqa: E402

CAPABILITY_BITS = {
    "text": Capabilities.TEXT,
    "vision": Capabilities.VISION,
    "tool_calling": Capabilities.TOOL_CALLING,
    "file_parsing": Capabilities.FILE_PARSING,
}


def load_corpus(path: Path) -> List[Dict[str, Any]]:
    """Read the jsonl corpus. Blank lines are skipped."""
    entries: List[Dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        entry = json.loads(line)
        if not entry.get("id") or not entry.get("category"):
            raise ValueError(f"{path}:{number}: entry needs id and category")
        entries.append(entry)
    return entries


def build_body(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Turn a corpus entry into the request body the classifier sees."""
    content: Any = entry["prompt"]
    if entry.get("image"):
        content = [
            {"type": "text", "text": entry["prompt"]},
            {"type": "image_url", "image_url": {"url": "https://example.invalid/x.png"}},
        ]
    elif entry.get("file"):
        content = [
            {"type": "text", "text": entry["prompt"]},
            {
                "type": "file",
                "file": {
                    "filename": "report.pdf",
                    "file_data": "data:application/pdf;base64,AA==",
                },
            },
        ]
    body: Dict[str, Any] = {
        "model": "default",
        "messages": [{"role": "user", "content": content}],
    }
    if entry.get("tools"):
        body["tools"] = [
            {
                "type": "function",
                "function": {"name": "list_files", "parameters": {}},
            }
        ]
    return body


def chain_pairs(path: Path) -> set:
    """Every ``(provider, model)`` pair any configured chain can reach."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    pairs = set()
    for entry in (data.get("virtual_models") or {}).values():
        for item in (entry or {}).get("fallback_chain") or []:
            if isinstance(item, dict) and item.get("provider") and item.get("model"):
                pairs.add((str(item["provider"]), str(item["model"])))
    return pairs


def evaluate(
    entries: List[Dict[str, Any]],
    policy=None,
    pairs: Optional[set] = None,
    min_agreement: float = DEFAULT_MIN_AGREEMENT,
) -> Dict[str, Any]:
    """Score the corpus. Returns a scorecard; ``ok`` is False on any error."""
    errors: List[str] = []
    rows: List[Dict[str, Any]] = []
    agree = 0

    for entry in entries:
        features = extract_request_features(build_body(entry))
        missing = [
            name
            for name in entry.get("requires") or []
            if name in CAPABILITY_BITS
            and not features.requires(CAPABILITY_BITS[name])
        ]
        if missing:
            errors.append(f"{entry['id']}: prompt does not produce {missing}")
        matched = features.task_class.value == entry["category"]
        agree += int(matched)
        rows.append(
            {
                "id": entry["id"],
                "expected": entry["category"],
                "actual": features.task_class.value,
                "classifier_match": matched,
            }
        )

    if policy is not None and pairs is not None:
        for category in sorted({entry["category"] for entry in entries}):
            for target in policy.targets_for(category):
                if "/" not in target.target:
                    continue  # virtual model id: resolved elsewhere by design
                provider, model = target.target.split("/", 1)
                if (provider.strip(), model.strip()) not in pairs:
                    errors.append(
                        f"policy: {category} target {target.target}"
                        " is not reachable in virtual_models.yaml"
                    )

    total = len(entries)
    agreement = round(agree / total, 4) if total else 0.0
    scorecard = {
        "evaluator_version": evaluator_version(),
        "entries": total,
        "classifier_agreement": agreement,
        "min_agreement": min_agreement,
        "disagreements": [row["id"] for row in rows if not row["classifier_match"]],
        "errors": errors,
        "rows": rows,
        "ok": not errors and agreement >= min_agreement,
    }
    return scorecard


def render(scorecard: Dict[str, Any]) -> str:
    lines = [
        "# Golden routing replay",
        "",
        f"- evaluator_version: {scorecard.get('evaluator_version')}",
        f"- entries: {scorecard['entries']}",
        f"- classifier_agreement: {scorecard['classifier_agreement']} "
        f"(floor {scorecard['min_agreement']})",
        f"- disagreements: {', '.join(scorecard['disagreements']) or 'none'}",
        f"- errors: {len(scorecard['errors'])}",
        "",
        "| id | expected | actual | match |",
        "| --- | --- | --- | --- |",
    ]
    for row in scorecard["rows"]:
        lines.append(
            f"| {row['id']} | {row['expected']} | {row['actual']} | "
            f"{'yes' if row['classifier_match'] else 'no'} |"
        )
    for error in scorecard["errors"]:
        lines.append(f"\n- ERROR: {error}")
    return "\n".join(lines) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Replay the golden routing corpus")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--virtual-models", type=Path, default=DEFAULT_VIRTUAL_MODELS)
    parser.add_argument("--min-agreement", type=float, default=DEFAULT_MIN_AGREEMENT)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    entries = load_corpus(args.corpus)
    policy = load_routing_policy(str(args.policy)) if args.policy.exists() else None
    pairs = chain_pairs(args.virtual_models) if args.virtual_models.exists() else None
    scorecard = evaluate(entries, policy, pairs, args.min_agreement)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(scorecard, indent=2, sort_keys=True) + "\n")

    print(render(scorecard))
    if scorecard["ok"]:
        print("golden routing: OK")
        return 0
    print("golden routing: FAILED", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
