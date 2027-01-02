#!/usr/bin/env python3
"""Grade the newest pending client-feedback attempt for one repository.

Used by the opt-in OpenCode grading plugin
(``integrations/opencode_grading_plugin.ts``). The tee shim
(``integrations/opencode_router_tee.py``) captures a pending receipt from the
real ``X-Router-Attempt-Id`` response header. This helper selects the newest
pending receipt for the repository, checks that the worktree still matches the
captured base, and calls ``client_feedback.finish`` once for that attempt.

It never reads prompts or headers, never changes routing policy, and refuses
to execute unless ``--trusted-repo`` is given.
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.client_feedback import (  # noqa: E402
    ATTEMPT,
    _receipt,
    _save,
    finish,
)
from tools.verify_pristine import EXIT_CODES, _collect_diff, _git  # noqa: E402

OBSERVATIONS = "observations.jsonl"


def _owner_only_dir(state_dir: Path) -> bool:
    if state_dir.is_symlink():
        raise ValueError("state directory must not be a symlink")
    if not state_dir.exists():
        return False
    info = state_dir.stat()
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError("state path is not a directory")
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("state directory must be owner-only")
    return True


def _read_receipt(path: Path) -> dict[str, Any] | None:
    if path.is_symlink() or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def pending_receipts(
    state_dir: Path, repo: Path, *, since: float | None = None
) -> list[tuple[str, Path, dict[str, Any]]]:
    """Return pending receipts for repo, newest first.

    Each entry is ``(attempt_id, receipt_path, receipt_data)``. Invalid files,
    other repositories and receipts older than ``since`` (epoch seconds) are
    ignored. Receipt files are never opened through a symlink.
    """
    if not _owner_only_dir(state_dir):
        return []
    expected_repo = str(repo.resolve())
    found: list[tuple[float, str, Path, dict[str, Any]]] = []
    for path in state_dir.iterdir():
        identity = path.name[: -len(".json")] if path.name.endswith(".json") else ""
        if not ATTEMPT.fullmatch(identity):
            continue
        data = _read_receipt(path)
        if data is None:
            continue
        if data.get("repo") != expected_repo or data.get("delivery") != "pending":
            continue
        if not isinstance(data.get("base"), str) or not data["base"]:
            continue
        try:
            mtime = path.stat().st_mtime
        except OSError:
            continue
        if since is not None and mtime < since:
            continue
        found.append((mtime, identity, path, data))
    found.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [(identity, path, data) for _, identity, path, data in found]


def _supersede(state_dir: Path, identity: str) -> None:
    with _receipt(state_dir, identity) as path:
        if not path.exists():
            return
        data = _read_receipt(path)
        if data is None or data.get("delivery") != "pending":
            return
        data["delivery"] = "superseded"
        _save(path, data)


def _log(state_dir: Path, event: str, **fields: Any) -> None:
    """Append one bounded metadata line; never raise into grading."""
    try:
        if not _owner_only_dir(state_dir):
            return
        row = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "event": event,
            **fields,
        }
        fd = os.open(
            state_dir / OBSERVATIONS,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW,
            0o600,
        )
        try:
            os.write(fd, (json.dumps(row, sort_keys=True) + "\n").encode())
        finally:
            os.close(fd)
    except (OSError, ValueError, TypeError):
        return


def grade_pending(
    repo: Path,
    state_dir: Path,
    *,
    trusted_repo: bool = False,
    timeout: int = 180,
    url: str | None = None,
    token: str | None = None,
    since: float | None = None,
) -> dict[str, Any]:
    """Grade the newest pending attempt for ``repo`` once.

    Returns a bounded result dict. ``status`` is ``no_pending``,
    ``no_changes``, ``head_changed`` or ``graded``. Older pending receipts for
    the same repository are marked ``superseded`` only after this attempt has
    no cached-result blockers and is actually graded.
    """
    if not trusted_repo:
        raise ValueError("repository execution needs explicit trust")
    if type(timeout) is not int or not 1 <= timeout <= 180:
        raise ValueError("invalid timeout")
    repo = Path(repo).resolve()
    state_dir = Path(state_dir)
    candidates = pending_receipts(state_dir, repo, since=since)
    if not candidates:
        return {"status": "no_pending", "graded": False}
    identity, _, data = candidates[0]
    base = data["base"]
    try:
        head = _git(repo, "rev-parse", "HEAD").stdout.decode().strip()
    except (subprocess.SubprocessError, OSError):
        return {
            "status": "head_changed",
            "graded": False,
            "attempt_id": identity,
        }
    if head != base:
        _log(state_dir, "grade-skipped", attempt_id=identity, reason="head_changed")
        return {
            "status": "head_changed",
            "graded": False,
            "attempt_id": identity,
        }
    try:
        changed = bool(_collect_diff(repo, base))
    except (subprocess.SubprocessError, OSError):
        return {"status": "no_changes", "graded": False, "attempt_id": identity}
    if not changed:
        _log(state_dir, "grade-skipped", attempt_id=identity, reason="no_changes")
        return {"status": "no_changes", "graded": False, "attempt_id": identity}

    for older_id, _, _ in candidates[1:]:
        _supersede(state_dir, older_id)

    result = finish(
        identity,
        state_dir,
        trusted_repo=True,
        timeout=timeout,
        url=url,
        token=token,
    )
    _log(
        state_dir,
        "grade-ambiguous" if result["delivery"] == "ambiguous" else "graded",
        attempt_id=identity,
        verdict=result["verdict"],
        oracle=result["oracle"],
        delivery=result["delivery"],
        cached=result["cached"],
    )
    return {"status": "graded", "graded": True, **result}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=Path(
            os.environ.get("ROUTER_FEEDBACK_STATE_DIR")
            or Path.home() / ".cache" / "router-feedback"
        ),
    )
    parser.add_argument("--trusted-repo", action="store_true")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--post", action="store_true")
    parser.add_argument(
        "--since",
        type=float,
        default=None,
        help="only consider receipts modified at or after this epoch time",
    )
    args = parser.parse_args(argv)
    try:
        url = os.environ.get("ROUTER_OUTCOME_URL") if args.post else None
        if args.post and not url:
            raise ValueError("missing outcome endpoint")
        result = grade_pending(
            args.repo,
            args.state_dir,
            trusted_repo=args.trusted_repo,
            timeout=args.timeout,
            url=url,
            token=os.environ.get("ROUTER_OUTCOME_API_KEY"),
            since=args.since,
        )
        print(json.dumps(result, sort_keys=True))
        if not result.get("graded"):
            return 0
        if result["delivery"] == "ambiguous":
            return 1
        return EXIT_CODES[result["verdict"]]
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError):
        print(json.dumps({"error": "feedback_refused"}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
