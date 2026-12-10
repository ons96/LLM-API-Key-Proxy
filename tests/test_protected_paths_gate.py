"""Regression tests for the protected-path gate (#1439).

The gate had no tests, and shipped asking gh for ``authorAssociation``, a field
gh rejects. The lookup then failed silently and ``human_approved`` returned
False for every pull request, so a protected-path change could never go green
even with a real human approval.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import check_protected_paths as gate  # noqa: E402


def payload(reviews: list[tuple[str, str]], author: str = "ons96") -> dict:
    """Build the shape ``gh pr view --json reviews,author`` returns."""
    return {
        "author": {"login": author},
        "reviews": [
            {"state": state, "author": {"login": login}} for login, state in reviews
        ],
    }


def test_view_fields_are_only_fields_gh_accepts() -> None:
    """The lookup must not request fields gh rejects."""
    assert gate.GH_VIEW_FIELDS == "reviews,author"
    assert "authorAssociation" not in gate.GH_VIEW_FIELDS


def test_human_approval_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    """An approval from a different, non-bot account unlocks the gate."""
    monkeypatch.setattr(
        gate, "gh_json", lambda args: payload([("extrasunafraid184", "APPROVED")])
    )
    assert gate.human_approved("413") is True


def test_author_self_approval_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pull request author cannot approve their own change."""
    monkeypatch.setattr(gate, "gh_json", lambda args: payload([("ons96", "APPROVED")]))
    assert gate.human_approved("413") is False


def test_bot_approval_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """A GitHub App bot is not a human reviewer."""
    monkeypatch.setattr(
        gate, "gh_json", lambda args: payload([("coderabbitai[bot]", "APPROVED")])
    )
    assert gate.human_approved("413") is False


def test_non_approval_reviews_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    """Comments and change requests do not unlock the gate."""
    monkeypatch.setattr(
        gate,
        "gh_json",
        lambda args: payload([("extrasunafraid184", "COMMENTED"), ("ons96", "APPROVED")]),
    )
    assert gate.human_approved("413") is False


def test_failed_lookup_is_reported(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    """A gh failure must be visible in the CI log, not silently red."""

    class Result:
        returncode = 1
        stdout = ""
        stderr = 'Unknown JSON field: "authorAssociation"'

    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: Result())
    assert gate.gh_json(["pr", "view", "413"]) is None
    err = capsys.readouterr().err
    assert "gh pr view 413 failed" in err
    assert "Unknown JSON field" in err


def test_protected_path_matching() -> None:
    """Directory and file patterns from CODEOWNERS both match."""
    patterns = ["/tests/", "/scripts/verify.py", "/.github/workflows/"]
    assert gate.is_protected("tests/test_x.py", patterns)
    assert gate.is_protected("scripts/verify.py", patterns)
    assert gate.is_protected(".github/workflows/verifier.yml", patterns)
    assert not gate.is_protected("config/virtual_models.yaml", patterns)
    assert not gate.is_protected("docs/VERIFIER-POLICY.md", patterns)


def test_codeowners_protects_only_the_verifier_surface() -> None:
    """Only verifier-executed tests and grader files are protected (#1491).

    Routine tests, fixtures and product code merge on green checks alone:
    a solo maintainer cannot supply the non-author approval, so every
    over-broad pattern is a PR that can never go green.
    """
    patterns = gate.protected_patterns()
    for path in (
        "scripts/verify.py",
        "scripts/quality_floor.py",
        "scripts/check_protected_paths.py",
        "scripts/golden/golden.lock.json",
        "tests/test_fallback_logic.py",
        "tests/test_configuration.py",
        "tests/test_verifier_contract.py",
        "tests/test_protected_paths_gate.py",
        "tests/test_router_core.py",
        "tests/test_telemetry_cost_null.py",
        "tests/conftest.py",
        "tests/requirements-test.txt",
        "pytest.ini",
        ".github/workflows/verifier.yml",
        ".github/CODEOWNERS",
    ):
        assert gate.is_protected(path, patterns), f"expected protected: {path}"
    for path in (
        "tests/test_keys.py",
        "tests/test_chat_completions_serialize.py",
        "tests/fixtures/x.json",
        "src/proxy_app/telemetry/logger.py",
        "src/proxy_app/telemetry/other.py",
        "src/proxy_app/main.py",
    ):
        assert not gate.is_protected(path, patterns), f"expected unprotected: {path}"
