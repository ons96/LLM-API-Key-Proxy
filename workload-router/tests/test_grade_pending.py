"""Focused checks for the pending-attempt grading helper."""

import json
import os
import time
from pathlib import Path

import pytest
from test_newapi_server import call
from test_newapi_server import sidecar as scripted_sidecar
from test_verify_pristine import git, make_repo

from tools import client_feedback as feedback
from tools import grade_pending as grading

ID = "a" * 32
ID2 = "b" * 32


@pytest.fixture
def sidecar(monkeypatch):
    yield from scripted_sidecar.__wrapped__(monkeypatch)


def test_requires_explicit_trust_and_empty_state(tmp_path):
    repo = make_repo(tmp_path)
    state = tmp_path / "receipts"
    with pytest.raises(ValueError, match="trust"):
        grading.grade_pending(repo, state)
    result = grading.grade_pending(repo, state, trusted_repo=True)
    assert result == {"status": "no_pending", "graded": False}
    assert not state.exists()


def test_no_changes_and_head_change_leave_receipt_pending(tmp_path):
    repo = make_repo(tmp_path)
    state = tmp_path / "receipts"
    identity = feedback.capture({"X-Router-Attempt-Id": ID}, repo, state)
    result = grading.grade_pending(repo, state, trusted_repo=True)
    assert result == {
        "status": "no_changes",
        "graded": False,
        "attempt_id": identity,
    }
    assert json.loads((state / f"{identity}.json").read_text())["delivery"] == "pending"
    (repo / "pkg/mod.py").write_text("def add(a, b):\n    return 3\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "move head")
    result = grading.grade_pending(repo, state, trusted_repo=True)
    assert result["status"] == "head_changed" and result["graded"] is False
    assert json.loads((state / f"{identity}.json").read_text())["delivery"] == "pending"


def test_since_filters_old_receipts(tmp_path):
    repo = make_repo(tmp_path)
    state = tmp_path / "receipts"
    identity = feedback.capture({"X-Router-Attempt-Id": ID}, repo, state)
    receipt = state / f"{identity}.json"
    old = time.time() - 100
    os.utime(receipt, (old, old))
    assert (
        grading.grade_pending(repo, state, trusted_repo=True, since=old + 10)[
            "status"
        ]
        == "no_pending"
    )
    assert (
        grading.grade_pending(repo, state, trusted_repo=True, since=old - 10)[
            "status"
        ]
        == "no_changes"
    )


def test_newest_pending_graded_and_older_superseded(tmp_path, sidecar):
    server, runtime, _, _ = sidecar
    repo = make_repo(tmp_path)
    state = tmp_path / "receipts"
    _, _, headers1 = call(server)
    first_id = feedback.capture(headers1, repo, state)
    _, _, headers2 = call(server)
    second_id = feedback.capture(headers2, repo, state)
    assert first_id != second_id
    first = state / f"{first_id}.json"
    second = state / f"{second_id}.json"
    os.utime(first, (1000, 1000))
    os.utime(second, (2000, 2000))
    (repo / "pkg/mod.py").write_text("def add(a, b):\n    return 3\n")
    route = next(r for r in runtime.ledger.routes() if r.route_id == "local")
    before = runtime.ledger.evidence(route, "chat")[:2]
    url = f"http://127.0.0.1:{server.server_port}/v1/router/outcome"
    result = grading.grade_pending(
        repo, state, trusted_repo=True, timeout=5, url=url, token="test-client"
    )
    assert result["status"] == "graded" and result["graded"] is True
    assert result["attempt_id"] == second_id
    assert result["verdict"] == "pass" and result["delivery"] == "delivered"
    assert json.loads(second.read_text())["delivery"] == "delivered"
    assert json.loads(first.read_text())["delivery"] == "superseded"
    assert runtime.ledger.evidence(route, "chat")[:2] == (before[0] + 1, before[1])
    rows = (state / "observations.jsonl").read_text().splitlines()
    row = json.loads(rows[-1])
    assert row["event"] == "graded" and row["attempt_id"] == second_id
    assert row["verdict"] == "pass" and row["delivery"] == "delivered"
    assert not {"headers", "diff", "repo", "base", "stderr"} & row.keys()


def test_previous_attempt_stays_when_newest_has_no_changes(tmp_path):
    repo = make_repo(tmp_path)
    state = tmp_path / "receipts"
    feedback.capture({"X-Router-Attempt-Id": ID}, repo, state)
    feedback.capture({"X-Router-Attempt-Id": ID2}, repo, state)
    first = state / f"{ID}.json"
    second = state / f"{ID2}.json"
    os.utime(first, (1000, 1000))
    os.utime(second, (2000, 2000))
    result = grading.grade_pending(repo, state, trusted_repo=True)
    assert result["status"] == "no_changes"
    assert json.loads(first.read_text())["delivery"] == "pending"
    assert json.loads(second.read_text())["delivery"] == "pending"


def test_python_main_requires_trust_and_reports_no_pending(tmp_path, capsys):
    repo = make_repo(tmp_path)
    state = tmp_path / "receipts"
    assert grading.main(["--repo", str(repo), "--state-dir", str(state)]) == 1
    assert json.loads(capsys.readouterr().out) == {"error": "feedback_refused"}
    assert (
        grading.main(
            ["--repo", str(repo), "--state-dir", str(state), "--trusted-repo"]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == {
        "status": "no_pending",
        "graded": False,
    }
