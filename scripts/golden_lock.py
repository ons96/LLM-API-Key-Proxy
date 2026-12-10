#!/usr/bin/env python3
"""Golden input pin (#1459).

The verifier answers "did the system improve?" by replaying pinned inputs.
Nothing pinned those inputs until now, so the meta-loop could edit a golden
expectation and score higher without improving anything. This script pins the
bytes of every evaluator input under SHA-256:

* every file under ``scripts/golden/`` (except the lock itself),
* the golden corpora listed in ``EXTRA_INPUTS``.

``scripts/verify.py`` runs the check first, so a golden input that changed
without its pin changing in the same commit fails CI. The lock lives under
``scripts/golden/`` and this script is listed in ``.github/CODEOWNERS``, so
re-pinning needs a human approving review: the loop may propose a new pin, it
may never merge one.

Usage:
    python scripts/golden_lock.py             # verify the pins (CI default)
    python scripts/golden_lock.py --write     # re-pin after a reviewed change
    python scripts/golden_lock.py --version   # print evaluator_version
    python scripts/golden_lock.py --list      # print the pinned inputs

Exit code 0 means every golden input matches its pin and every present input is
pinned; 1 means at least one input is unpinned, unpinnable, or changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_DIR = Path("scripts") / "golden"
LOCK_PATH = GOLDEN_DIR / "golden.lock.json"
FORMAT_VERSION = 1
VERSION_PREFIX = "ev1"
# Golden inputs outside scripts/golden/. Anything the evaluator reads as ground
# truth belongs here: changing it changes the question, not the answer.
EXTRA_INPUTS = (
    Path("tests") / "fixtures" / "golden_routing.jsonl",
    # Held out from the optimisation corpus on purpose. Pinned like any other
    # golden input so it cannot be edited to agree with a new evaluator; a
    # re-pin is a reviewed `eval-change`, not a quiet fix.
    Path("tests") / "fixtures" / "anchor_routing.jsonl",
)
REPIN_HINT = (
    "a golden input changed without a reviewed pin; re-pin it in a PR labelled "
    "`eval-change` with `python scripts/golden_lock.py --write`"
)


class GoldenLockError(RuntimeError):
    """The lock file is missing or unreadable."""


def sha256_of(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def golden_inputs(root: Optional[Path] = None) -> List[str]:
    """List the golden input paths (repository-relative) that exist on disk."""
    root = root or REPO_ROOT
    directory = root / GOLDEN_DIR
    found: List[str] = []
    if directory.is_dir():
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.name == LOCK_PATH.name:
                continue
            found.append(path.relative_to(root).as_posix())
    for extra in EXTRA_INPUTS:
        if (root / extra).is_file():
            found.append(extra.as_posix())
    return sorted(dict.fromkeys(found))


def current_pins(root: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """Build the pin map for every golden input present on disk."""
    root = root or REPO_ROOT
    pins: Dict[str, Dict[str, Any]] = {}
    for relative in golden_inputs(root):
        path = root / relative
        pins[relative] = {
            "sha256": sha256_of(path),
            "bytes": path.stat().st_size,
        }
    return pins


def read_lock(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load the lock file, or raise ``GoldenLockError`` when it is unusable."""
    path = path or (REPO_ROOT / LOCK_PATH)
    if not path.is_file():
        raise GoldenLockError(f"missing lock file {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GoldenLockError(f"unreadable lock file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise GoldenLockError(f"malformed lock file {path}")
    return data


def evaluator_version(root: Optional[Path] = None) -> Optional[str]:
    """Return the evaluator version derived from the pins, or None.

    The version is a digest over the pin set, so it changes exactly when a
    golden input is re-pinned, and two scorecards can be compared only when
    they carry the same version.
    """
    root = root or REPO_ROOT
    try:
        lock = read_lock(root / LOCK_PATH)
    except GoldenLockError:
        return None
    pins = lock.get("pins")
    if not isinstance(pins, dict) or not pins:
        return None
    canonical = json.dumps(
        {name: (pins[name] or {}).get("sha256") for name in sorted(pins)},
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    return f"{VERSION_PREFIX}-{digest}"


def verify(root: Optional[Path] = None, lock_path: Optional[Path] = None) -> List[str]:
    """Return every pin violation; an empty list means the pins hold."""
    root = root or REPO_ROOT
    lock = read_lock(lock_path or (root / LOCK_PATH))
    pins = lock.get("pins")
    if not isinstance(pins, dict) or not pins:
        return ["the lock file pins no golden input"]

    present = current_pins(root)
    mismatches: List[str] = []
    for relative, pin in sorted(pins.items()):
        actual = present.get(relative)
        if actual is None:
            mismatches.append(f"{relative}: pinned golden input is missing")
            continue
        expected = str((pin or {}).get("sha256", ""))
        if actual["sha256"] != expected:
            mismatches.append(
                f"{relative}: pinned {expected[:12] or '<none>'}, found "
                f"{actual['sha256'][:12]}; {REPIN_HINT}"
            )
    for relative in sorted(set(present) - set(pins)):
        mismatches.append(
            f"{relative}: unpinned golden input; {REPIN_HINT}"
        )
    return mismatches


def write_lock(
    root: Optional[Path] = None, lock_path: Optional[Path] = None
) -> Dict[str, Any]:
    """Re-pin every golden input present on disk and persist the lock."""
    root = root or REPO_ROOT
    path = lock_path or (root / LOCK_PATH)
    lock = {
        "description": (
            "SHA-256 pins for every evaluator golden input (#1459). Changing a "
            "pin is a human-reviewed change labelled `eval-change`."
        ),
        "format_version": FORMAT_VERSION,
        "pins": current_pins(root),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return lock


def main(argv: List[str]) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Pin the evaluator golden inputs")
    parser.add_argument(
        "--write",
        action="store_true",
        help="re-pin every golden input (requires a reviewed eval-change PR)",
    )
    parser.add_argument(
        "--version", action="store_true", help="print the evaluator version"
    )
    parser.add_argument(
        "--list", action="store_true", help="print the pinned golden inputs"
    )
    args = parser.parse_args(argv[1:])

    if args.write:
        lock = write_lock()
        pins = lock["pins"]
        print(f"golden pin: wrote {len(pins)} pin(s) to {LOCK_PATH.as_posix()}")
        for relative in sorted(pins):
            print(f"  - {relative} {pins[relative]['sha256']}")
        return 0

    if args.version:
        version = evaluator_version()
        if version is None:
            print("golden pin: FAILED", file=sys.stderr)
            print(f"  - {LOCK_PATH.as_posix()} pins no golden input", file=sys.stderr)
            return 1
        print(version)
        return 0

    if args.list:
        for relative in sorted(current_pins()):
            print(relative)
        return 0

    try:
        mismatches = verify()
    except GoldenLockError as exc:
        print("golden pin: FAILED", file=sys.stderr)
        print(f"  - {exc}", file=sys.stderr)
        return 1

    if mismatches:
        print("golden pin: FAILED", file=sys.stderr)
        for line in mismatches:
            print(f"  - {line}", file=sys.stderr)
        return 1

    pins = current_pins()
    print(
        f"golden pin: OK ({len(pins)} input(s) pinned, "
        f"evaluator_version {evaluator_version()})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
