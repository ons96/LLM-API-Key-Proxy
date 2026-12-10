"""Opt-in, harness-neutral attempt correlation and pristine-oracle feedback.

Capture response headers before edits; finish after a trusted work attempt.
No provider calls, automatic tool hooks, daemon, or installed-client changes.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from tools.verify_pristine import (
    EXIT_CODES,
    VERDICTS,
    _collect_diff,
    _git,
    _validate_outcome_url,
    post_verdict,
)

ATTEMPT = re.compile(r"[a-f0-9]{32}")


def _attempt(value: str) -> str:
    if not isinstance(value, str) or not ATTEMPT.fullmatch(value):
        raise ValueError("invalid attempt id")
    return value


@contextmanager
def _receipt(state_dir: Path, identity: str) -> Iterator[Path]:
    """Serialize a private receipt across processes without touching the repo."""
    _attempt(identity)
    if state_dir.is_symlink():
        raise ValueError("state directory must not be a symlink")
    state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    info = state_dir.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("state directory must be owner-only")
    fd = os.open(
        state_dir / f"{identity}.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
    )
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        path = state_dir / f"{identity}.json"
        if path.is_symlink():
            raise ValueError("receipt must not be a symlink")
        yield path
    finally:
        os.close(fd)


def _save(path: Path, data: dict[str, Any]) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        json.dump(data, file, sort_keys=True)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def capture(
    headers: Mapping[str, str], repo: Path, state_dir: Path, base: str = "HEAD"
) -> str:
    """Bind one sidecar response to a clean, pre-edit commit. Store no headers."""
    if not isinstance(headers, Mapping) or any(
        not isinstance(key, str) or not isinstance(value, str)
        for key, value in headers.items()
    ):
        raise ValueError("headers must be a string mapping")
    identities = {
        value for key, value in headers.items() if key.lower() == "x-router-attempt-id"
    }
    if len(identities) != 1:
        raise ValueError("missing or conflicting attempt header")
    identity = _attempt(identities.pop())
    repo = repo.resolve()
    base_sha = (
        _git(repo, "rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}")
        .stdout.decode()
        .strip()
    )
    with _receipt(state_dir, identity) as path:
        if path.exists():
            old = json.loads(path.read_text())
            if old["repo"] != str(repo) or old["base"] != base_sha:
                raise ValueError("attempt already bound to another snapshot")
            return identity
        head = _git(repo, "rev-parse", "HEAD").stdout.decode().strip()
        if head != base_sha or _git(repo, "status", "--porcelain").stdout:
            raise ValueError("capture requires a clean current base before edits")
        _save(path, {"repo": str(repo), "base": base_sha, "delivery": "pending"})
    return identity


def _offline_oracle(repo: Path, base: str, timeout: int) -> dict[str, Any]:
    """Run the existing oracle without network or inherited credential env vars.

    This is NOT a filesystem sandbox. Only explicitly trusted repositories may
    execute. Namespace startup failure yields unknown, never a fallback run.
    """
    script = Path(__file__).with_name("verify_pristine.py")
    with tempfile.TemporaryDirectory(prefix="feedback-home-") as home:
        env = {
            "PATH": f"{Path(sys.executable).parent}:/usr/local/bin:/usr/bin:/bin",
            "HOME": home,
            "LANG": "C.UTF-8",
            "CI": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        }
        command = [
            "unshare",
            "--user",
            "--map-root-user",
            "--net",
            "--pid",
            "--fork",
            "--kill-child",
            "--",
            sys.executable,
            str(script),
            str(repo),
            "--base",
            base,
            "--flake-runs",
            "3",
            "--timeout",
            str(timeout),
            "--no-cache",
        ]
        # Test output stays local and cannot inflate the parent's memory.
        with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
            try:
                child = subprocess.Popen(
                    command,
                    env=env,
                    stdout=output,
                    stderr=errors,
                    start_new_session=True,
                )
            except OSError:
                return {"verdict": "unknown", "oracle": "none", "duration_ms": 0}
            try:
                child.wait(timeout=3 * timeout + 45)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                return {
                    "verdict": "timeout",
                    "oracle": "V2",
                    "duration_ms": (3 * timeout + 45) * 1000,
                }
            output.seek(0)
            try:
                result = json.loads(output.read(65536))
                if (
                    result["verdict"] not in VERDICTS
                    or child.returncode != EXIT_CODES[result["verdict"]]
                ):
                    raise ValueError("invalid oracle result")
                return {
                    key: result[key] for key in ("verdict", "oracle", "duration_ms")
                }
            except (ValueError, KeyError, TypeError):
                return {"verdict": "unknown", "oracle": "none", "duration_ms": 0}


def finish(
    identity: str,
    state_dir: Path,
    *,
    trusted_repo: bool = False,
    timeout: int = 180,
    url: str | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    """Verify once per snapshot; optionally deliver once, never retry ambiguity."""
    if not trusted_repo:
        raise ValueError("repository execution needs explicit trust")
    if type(timeout) is not int or not 1 <= timeout <= 180:
        raise ValueError("invalid timeout")
    if url is not None:
        _validate_outcome_url(url)
    with _receipt(state_dir, identity) as path:
        data = json.loads(path.read_text())
        repo = Path(data["repo"])
        if _git(repo, "rev-parse", "HEAD").stdout.decode().strip() != data["base"]:
            raise ValueError("HEAD changed since attempt capture")
        digest = hashlib.sha256(_collect_diff(repo, data["base"])).hexdigest()
        if "diff" in data and data["diff"] != digest:
            raise ValueError("patch changed after verification")
        cached = "result" in data
        if not cached:
            data["result"] = _offline_oracle(repo, data["base"], timeout)
            if hashlib.sha256(_collect_diff(repo, data["base"])).hexdigest() != digest:
                raise ValueError("patch changed during verification")
            data["diff"] = digest
            _save(path, data)
        if url is not None and data["delivery"] == "pending":
            # Persist BEFORE the POST. A lost acknowledgement cannot trigger a
            # second write on restart; the operator must reconcile ambiguity.
            data["delivery"] = "ambiguous"
            _save(path, data)
            try:
                status = post_verdict(url, identity, **data["result"], token=token)
                if status != 200:
                    raise ValueError("outcome rejected")
            except (OSError, ValueError):
                data["delivery"] = "ambiguous"  # Bounded status; no upstream body.
            else:
                data["delivery"] = "delivered"
                _save(path, data)
        return {
            **data["result"],
            "attempt_id": identity,
            "cached": cached,
            "delivery": data["delivery"],
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--state-dir", type=Path, default=Path.home() / ".cache" / "router-feedback"
    )
    sub = parser.add_subparsers(dest="action", required=True)
    begin = sub.add_parser("capture")
    begin.add_argument("--headers", type=Path, required=True)
    begin.add_argument("--repo", type=Path, required=True)
    begin.add_argument("--base", default="HEAD")
    end = sub.add_parser("finish")
    end.add_argument("--attempt-id", required=True)
    end.add_argument("--trusted-repo", action="store_true")
    end.add_argument("--timeout", type=int, default=180)
    end.add_argument("--post", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.action == "capture":
            identity = capture(
                json.loads(args.headers.read_text()),
                args.repo,
                args.state_dir,
                args.base,
            )
            print(json.dumps({"attempt_id": identity}))
            return 0
        url = os.environ.get("ROUTER_OUTCOME_URL") if args.post else None
        if args.post and not url:
            raise ValueError("missing outcome endpoint")
        result = finish(
            args.attempt_id,
            args.state_dir,
            trusted_repo=args.trusted_repo,
            timeout=args.timeout,
            url=url,
            token=os.environ.get("ROUTER_OUTCOME_API_KEY"),
        )
        print(json.dumps(result, sort_keys=True))
        return 1 if result["delivery"] == "ambiguous" else EXIT_CODES[result["verdict"]]
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError):
        print(json.dumps({"error": "feedback_refused"}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
