"""Scripted-provider, disposable-repo checks for the opt-in feedback bridge."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from test_newapi_server import call
from test_newapi_server import sidecar as scripted_sidecar
from test_verify_pristine import git, make_repo

from tools import client_feedback as feedback
from tools.verify_pristine import _collect_diff, post_verdict, verify

ID = "a" * 32


@pytest.fixture
def sidecar(monkeypatch):
    yield from scripted_sidecar.__wrapped__(monkeypatch)


def begin(tmp_path: Path):
    repo = make_repo(tmp_path)
    state = tmp_path / "receipts"
    identity = feedback.capture({"X-Router-Attempt-Id": ID}, repo, state)
    return repo, state, identity


def test_capture_is_clean_bound_and_idempotent(tmp_path):
    repo, state, identity = begin(tmp_path)
    assert identity == ID
    assert feedback.capture({"x-router-attempt-id": ID}, repo, state) == ID
    (repo / "pkg/mod.py").write_text("changed\n")
    with pytest.raises(ValueError, match="clean"):
        feedback.capture({"X-Router-Attempt-Id": "b" * 32}, repo, state)
    with pytest.raises(ValueError, match="another snapshot"):
        feedback.capture(
            {"X-Router-Attempt-Id": ID}, make_repo(tmp_path / "other"), state
        )


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"X-Router-Attempt-Id": "../escape"},
        {"X-Router-Attempt-Id": ID, "x-router-attempt-id": "b" * 32},
    ],
)
def test_bad_headers_never_create_receipts(tmp_path, headers):
    with pytest.raises(ValueError):
        feedback.capture(headers, tmp_path, tmp_path / "state")
    assert not (tmp_path / "state").exists()


def test_explicit_trust_and_snapshot_required(tmp_path):
    repo, state, identity = begin(tmp_path)
    with pytest.raises(ValueError, match="trust"):
        feedback.finish(identity, state)
    (repo / "pkg/mod.py").write_text("def add(a, b):\n    return 3\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "new head")
    with pytest.raises(ValueError, match="HEAD changed"):
        feedback.finish(identity, state, trusted_repo=True)


def test_correct_patch_reaches_real_scripted_sidecar_once(
    tmp_path, sidecar, monkeypatch
):
    server, runtime, _, _ = sidecar
    status, _, headers = call(server)
    assert status == 200
    repo = make_repo(tmp_path)
    state = tmp_path / "receipts"
    identity = feedback.capture(headers, repo, state)
    route = next(r for r in runtime.ledger.routes() if r.route_id == "local")
    before = runtime.ledger.evidence(route, "chat")[:2]
    (repo / "pkg/mod.py").write_text("def add(a, b):\n    return 3\n")
    sent = []
    original = feedback.post_verdict

    def post(*args, **kwargs):
        sent.append(args[1])
        return original(*args, **kwargs)

    monkeypatch.setattr(feedback, "post_verdict", post)
    url = f"http://127.0.0.1:{server.server_port}/v1/router/outcome"
    first = feedback.finish(
        identity, state, trusted_repo=True, timeout=5, url=url, token="test-client"
    )
    second = feedback.finish(
        identity, state, trusted_repo=True, timeout=5, url=url, token="test-client"
    )
    assert first["verdict"] == "pass" and first["delivery"] == "delivered"
    assert second["cached"] is True and sent == [identity]
    assert runtime.ledger.evidence(route, "chat")[:2] == (before[0] + 1, before[1])
    assert not {"repo", "base", "headers", "stderr", "diff"} & first.keys()
    (repo / "pkg/mod.py").write_text("def add(a, b):\n    return 8\n")
    with pytest.raises(ValueError, match="patch changed"):
        feedback.finish(
            identity, state, trusted_repo=True, url=url, token="test-client"
        )


@pytest.mark.parametrize("tamper,verdict", [(False, "fail_test"), (True, "fail_scope")])
def test_failed_patch_or_test_edit_never_grades_success(
    tmp_path, sidecar, tamper, verdict
):
    server, runtime, _, _ = sidecar
    _, _, headers = call(server)
    repo = make_repo(tmp_path)
    identity = feedback.capture(headers, repo, tmp_path / "receipts")
    if tamper:
        (repo / "tests/test_mod.py").write_text("def test_fake():\n    assert True\n")
    else:
        (repo / "pkg/mod.py").write_text("def add(a, b):\n    return 9\n")
    result = feedback.finish(
        identity,
        tmp_path / "receipts",
        trusted_repo=True,
        timeout=5,
        url=f"http://127.0.0.1:{server.server_port}/v1/router/outcome",
        token="test-client",
    )
    assert result["verdict"] == verdict and result["delivery"] == "delivered"
    route = next(r for r in runtime.ledger.routes() if r.route_id == "local")
    assert runtime.ledger.evidence(route, "chat")[:2] == (2, 3)


def test_unknown_keeps_prior_and_auth_failure_never_retries(tmp_path, sidecar):
    server, runtime, _, _ = sidecar
    _, _, headers = call(server)
    repo = make_repo(tmp_path)
    (repo / "pyproject.toml").unlink()
    git(repo, "add", ".")
    git(repo, "commit", "-m", "no runner")
    state = tmp_path / "receipts"
    identity = feedback.capture(headers, repo, state)
    (repo / "pkg/mod.py").write_text("changed\n")
    url = f"http://127.0.0.1:{server.server_port}/v1/router/outcome"
    result = feedback.finish(
        identity, state, trusted_repo=True, timeout=5, url=url, token="test-client"
    )
    assert result["verdict"] == "unknown" and result["delivery"] == "delivered"
    route = next(r for r in runtime.ledger.routes() if r.route_id == "local")
    assert runtime.ledger.evidence(route, "chat")[:2] == (2, 2)
    _, _, headers = call(server)
    # A clean new base for the next response, unrelated to the first receipt.
    git(repo, "add", ".")
    git(repo, "commit", "-m", "new task")
    identity = feedback.capture(headers, repo, state)
    (repo / "pkg/mod.py").write_text("another change\n")
    failed = feedback.finish(
        identity,
        state,
        trusted_repo=True,
        timeout=5,
        url=url,
        token="wrong-fixture-key",
    )
    assert failed["delivery"] == "ambiguous"
    assert (
        feedback.finish(
            identity, state, trusted_repo=True, url=url, token="test-client"
        )["delivery"]
        == "ambiguous"
    )
    assert runtime.ledger.evidence(route, "chat")[:2] == (2, 2)


def test_namespace_unavailable_never_runs_unsandboxed(tmp_path, monkeypatch):
    def denied(*args, **kwargs):
        raise PermissionError("namespace blocked")

    monkeypatch.setattr(feedback.subprocess, "Popen", denied)
    assert feedback._offline_oracle(tmp_path, "base", 1)["verdict"] == "unknown"


def test_collection_preserves_index_and_detects_untracked_tests(tmp_path):
    repo = make_repo(tmp_path)
    index = (repo / ".git/index").read_bytes()
    (repo / "tests/test_new.py").write_text("def test_new():\n    assert True\n")
    assert b"test_new.py" in _collect_diff(repo)
    assert verify(repo, use_cache=False)["verdict"] == "fail_scope"
    assert (repo / ".git/index").read_bytes() == index
    # Repeated snapshots must not hide same-size edits through cached Git stats.
    assert _collect_diff(repo) == _collect_diff(repo)
    assert "?? tests/test_new.py" in git(repo, "status", "--porcelain").stdout


def test_oracle_uses_captured_base_not_head(tmp_path):
    repo = make_repo(tmp_path)
    base = git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / "pkg/mod.py").write_text("def add(a, b):\n    return 3\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "candidate committed")
    assert verify(repo, base, use_cache=False)["verdict"] == "pass"


def test_oracle_namespace_blocks_host_listener_and_secret_environment(
    tmp_path, sidecar, monkeypatch
):
    server, _, calls, _ = sidecar
    repo = make_repo(tmp_path)
    (repo / "tests/test_mod.py").write_text(
        "import os, socket\n"
        "def test_offline():\n"
        "    assert 'FEEDBACK_PRIVATE_CANARY' not in os.environ\n"
        "    try:\n"
        f"        socket.create_connection(('127.0.0.1', {server.server_port}), .2)\n"
        "    except OSError:\n"
        "        return\n"
        "    raise AssertionError('host network reachable')\n"
    )
    git(repo, "add", ".")
    git(repo, "commit", "-m", "offline fixture")
    (repo / "pkg/mod.py").write_text("def add(a, b):\n    return 3\n")
    monkeypatch.setenv("FEEDBACK_PRIVATE_CANARY", "fixture-value")
    assert feedback._offline_oracle(repo, "HEAD", 5)["verdict"] == "pass"
    assert calls == []


def test_redirect_does_not_forward_authentication():
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(self.path)
            self.send_response(307)
            self.send_header("Location", "/redirect-target")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        from urllib.error import HTTPError

        with pytest.raises(HTTPError):
            post_verdict(
                f"http://127.0.0.1:{server.server_port}/v1/router/outcome",
                ID,
                "pass",
                "V2",
                1,
                token="fixture-client",
            )
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert seen == ["/v1/router/outcome"]


@pytest.mark.parametrize(
    "url",
    [
        "http://example.invalid/v1/router/outcome",
        "https://user:password@example.invalid/v1/router/outcome",
        "https://example.invalid/v1/router/outcome?private=data",
    ],
)
def test_post_rejects_unsafe_urls_without_network(url):
    with pytest.raises(ValueError):
        post_verdict(url, ID, "pass", "V2", 1)


def test_manifest_symlink_cannot_overwrite_outside_worktree(tmp_path):
    repo = make_repo(tmp_path)
    sentinel = tmp_path / "outside.txt"
    sentinel.write_text("preserve\n")
    (repo / "package.json").symlink_to(sentinel)
    assert verify(repo, use_cache=False)["verdict"] == "fail_scope"
    assert sentinel.read_text() == "preserve\n"


def test_untracked_go_test_is_scope_failure(tmp_path):
    repo = make_repo(tmp_path)
    (repo / "mod_test.go").write_text("package fixture\n")
    assert verify(repo, use_cache=False)["verdict"] == "fail_scope"


def test_timeout_does_not_become_unknown(tmp_path):
    repo = make_repo(tmp_path)
    (repo / "pyproject.toml").unlink()
    (repo / "Makefile").write_text(
        "check:\n\tpython3 -c 'import time; time.sleep(10)'\n"
    )
    git(repo, "add", ".")
    git(repo, "commit", "-m", "timeout fixture")
    (repo / "pkg/mod.py").write_text("def add(a, b):\n    return 3\n")
    result = feedback._offline_oracle(repo, "HEAD", 1)
    assert result["verdict"] == "timeout"
    assert result["duration_ms"] >= 1000


def test_cli_capture_then_finish_is_opt_in(tmp_path):
    repo = make_repo(tmp_path)
    headers = tmp_path / "headers.json"
    headers.write_text(json.dumps({"X-Router-Attempt-Id": ID}))
    command = [
        sys.executable,
        "-m",
        "tools.client_feedback",
        "--state-dir",
        str(tmp_path / "receipts"),
    ]
    cwd = Path(feedback.__file__).resolve().parents[1]
    captured = subprocess.run(
        command + ["capture", "--headers", str(headers), "--repo", str(repo)],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(captured.stdout) == {"attempt_id": ID}
    (repo / "pkg/mod.py").write_text("def add(a, b):\n    return 3\n")
    completed = subprocess.run(
        command + ["finish", "--attempt-id", ID, "--trusted-repo", "--timeout", "5"],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(completed.stdout)
    assert result["verdict"] == "pass" and result["delivery"] == "pending"
