#!/usr/bin/env python3
"""The independent anchor set for the evaluator (#1459).

``tests/fixtures/golden_routing.jsonl`` is the corpus the classifier is
optimised against, which is exactly why it cannot show whether a replacement
evaluator is honest: anyone optimising against it can move it. The anchor set
is a second, hand-labelled set of ``prompt -> chain`` pairs written without
looking at the optimisation corpus or at the current classifier output.

It is used once per replacement evaluator, not per change:

    python scripts/anchor_set.py --score

Reports two separate numbers, deliberately not collapsed:

* classifier agreement - does the prompt still land in the task class the
  human labelled it with?
* chain match - does the policy route that class to the chain the human picked
  for the prompt? (The label is the desired chain, so this is the routing
  question, not a restatement of the first number.)

The scorecard is a measurement, not a gate. Anchors are a held-out set: tuning
the classifier against them destroys the only property that makes them useful.
Exit 0 means the anchor set itself is well formed and independent of the golden
corpus, which is a structural check, not a quality verdict.

Usage:
    python scripts/anchor_set.py                 # validate the anchor set
    python scripts/anchor_set.py --score         # + agreement and chain match
    python scripts/anchor_set.py --score --json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from proxy_app.routing.request_features import (  # noqa: E402
    TaskClass,
    extract_request_features,
)

TASK_CLASS_VALUES = {task.value for task in TaskClass}
from proxy_app.routing.routing_policy import load_routing_policy  # noqa: E402

DEFAULT_ANCHORS = REPO_ROOT / "tests" / "fixtures" / "anchor_routing.jsonl"
DEFAULT_CORPUS = REPO_ROOT / "tests" / "fixtures" / "golden_routing.jsonl"
DEFAULT_POLICY = REPO_ROOT / "config" / "routing_policy.yaml"
DEFAULT_VIRTUAL_MODELS = REPO_ROOT / "config" / "virtual_models.yaml"

MIN_ANCHORS = 20
MAX_ANCHORS = 40


class AnchorSetError(ValueError):
    """The anchor set is malformed or not independent of the golden corpus."""


def normalise_prompt(text: str) -> str:
    """Comparison key for independence: whitespace/punctuation-insensitive."""
    return re.sub(r"[^a-z0-9]+", " ", str(text).casefold()).strip()


def load_anchors(path: Path = DEFAULT_ANCHORS) -> List[Dict[str, Any]]:
    """Read the anchor jsonl. Raises ``AnchorSetError`` on any bad entry."""
    entries: List[Dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AnchorSetError(f"{path}:{number}: not JSON ({exc})") from exc
        for field in ("id", "prompt", "category", "chain", "why"):
            if not str(entry.get(field) or "").strip():
                raise AnchorSetError(f"{path}:{number}: entry needs `{field}`")
        if entry["category"] not in TASK_CLASS_VALUES:
            raise AnchorSetError(
                f"{path}:{number}: unknown task class {entry['category']!r}"
            )
        if not isinstance(entry["chain"], list) or not entry["chain"]:
            raise AnchorSetError(f"{path}:{number}: `chain` must be a non-empty list")
        entries.append(entry)
    return entries


def virtual_model_ids(path: Path = DEFAULT_VIRTUAL_MODELS) -> set:
    """Ids a chain target may name on the virtual-model surface."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {str(name) for name in (data.get("virtual_models") or {})}


def validate(entries: List[Dict[str, Any]], *, corpus: Path = DEFAULT_CORPUS,
             virtual_models: Path = DEFAULT_VIRTUAL_MODELS) -> List[str]:
    """Return every structural problem with the anchor set (empty means valid)."""
    problems: List[str] = []
    if not MIN_ANCHORS <= len(entries) <= MAX_ANCHORS:
        problems.append(
            f"anchor set has {len(entries)} entries; expected {MIN_ANCHORS}-{MAX_ANCHORS}"
        )

    ids = [str(entry["id"]) for entry in entries]
    duplicated_ids = sorted({i for i in ids if ids.count(i) > 1})
    if duplicated_ids:
        problems.append(f"duplicate anchor ids: {', '.join(duplicated_ids)}")

    known_chains = virtual_model_ids(virtual_models)
    for entry in entries:
        for target in entry["chain"]:
            if str(target) not in known_chains:
                problems.append(
                    f"{entry['id']}: chain target {target!r} is not a virtual model in "
                    f"{virtual_models.name}"
                )

    # Independence: an anchor that appears in the optimisation corpus is not
    # held out, and a reworded copy is close enough to be the same question.
    corpus_keys = set()
    if corpus.is_file():
        for line in corpus.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            prompt = json.loads(line).get("prompt")
            if prompt:
                corpus_keys.add(normalise_prompt(prompt))
    for entry in entries:
        key = normalise_prompt(entry["prompt"])
        if key in corpus_keys:
            problems.append(
                f"{entry['id']}: prompt also appears in {corpus.name}; anchors must be held out"
            )

    anchor_keys = [normalise_prompt(entry["prompt"]) for entry in entries]
    repeated = sorted({k for k in anchor_keys if anchor_keys.count(k) > 1})
    if repeated:
        problems.append(f"the same prompt is anchored twice: {repeated[0]!r}")

    return problems


def build_body(entry: Dict[str, Any]) -> Dict[str, Any]:
    """The request body the classifier sees, mirroring replay_policy's builder."""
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
                "file": {"filename": "report.pdf", "file_data": "data:application/pdf;base64,AA=="},
            },
        ]
    return {"model": "default", "messages": [{"role": "user", "content": content}]}


def score(entries: List[Dict[str, Any]], policy=None) -> Dict[str, Any]:
    """Measure the current evaluator against the anchors. Never a pass/fail."""
    rows: List[Dict[str, Any]] = []
    agree = 0
    matched = 0
    for entry in entries:
        features = extract_request_features(build_body(entry))
        actual = features.task_class.value
        same_class = actual == entry["category"]
        agree += int(same_class)

        expected_chain = [str(t) for t in entry["chain"]]
        actual_chain: Optional[List[str]] = None
        if policy is not None:
            actual_chain = [str(t.target) for t in policy.targets_for(entry["category"])]
        chain_ok = actual_chain == expected_chain
        matched += int(chain_ok)
        rows.append(
            {
                "id": entry["id"],
                "expected_category": entry["category"],
                "actual_category": actual,
                "classifier_match": same_class,
                "expected_chain": expected_chain,
                "actual_chain": actual_chain,
                "chain_match": chain_ok,
            }
        )

    total = len(entries)
    return {
        "anchors": total,
        "classifier_agreement": round(agree / total, 4) if total else 0.0,
        "chain_match": round(matched / total, 4) if total else 0.0,
        "classifier_disagreements": [r["id"] for r in rows if not r["classifier_match"]],
        "chain_disagreements": [r["id"] for r in rows if not r["chain_match"]],
        "rows": rows,
    }


def render(result: Dict[str, Any]) -> str:
    """Human-readable scorecard."""
    lines = [
        "# Anchor set scorecard",
        "",
        f"- anchors: {result['anchors']}",
        f"- classifier_agreement: {result['classifier_agreement']}",
        f"- chain_match: {result['chain_match']}",
        f"- classifier_disagreements: {', '.join(result['classifier_disagreements']) or 'none'}",
        f"- chain_disagreements: {', '.join(result['chain_disagreements']) or 'none'}",
    ]
    for row in result["rows"]:
        if row["classifier_match"] and row["chain_match"]:
            continue
        lines.append(
            f"  - {row['id']}: expected {row['expected_category']}/{row['expected_chain']}, "
            f"got {row['actual_category']}/{row['actual_chain']}"
        )
    return "\n".join(lines)


def main(argv: List[str]) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Validate and score the evaluator anchor set")
    parser.add_argument("--anchors", default=str(DEFAULT_ANCHORS))
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--policy", default=str(DEFAULT_POLICY))
    parser.add_argument("--virtual-models", default=str(DEFAULT_VIRTUAL_MODELS))
    parser.add_argument("--score", action="store_true", help="also measure the current evaluator")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv[1:])

    anchors = Path(args.anchors)
    try:
        entries = load_anchors(anchors)
        problems = validate(
            entries, corpus=Path(args.corpus), virtual_models=Path(args.virtual_models)
        )
    except (OSError, AnchorSetError) as exc:
        print(f"anchor set: FAILED\n  - {exc}", file=sys.stderr)
        return 1

    if problems:
        print("anchor set: FAILED", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    if not args.score:
        print(f"anchor set: OK ({len(entries)} held-out pair(s), independent of {Path(args.corpus).name})")
        return 0

    result = score(entries, load_routing_policy(Path(args.policy)))
    print(json.dumps(result, indent=2) if args.json else render(result))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
