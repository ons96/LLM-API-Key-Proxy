"""Tests for the nightly meta-loop (scripts/meta_loop.py, #1419).

The workflow that runs this lands unattended on a cron, so the properties that
matter are the ones that decide whether it may touch ``config/`` at all:

- a proposal reorders chains by score and nothing else
- a second run on an unchanged scorecard proposes nothing (no churn commits)
- a chain without enough samples is left alone
- ``--inject-bad`` produces a config the verifier rejects, which is what
  exercises the draft-PR path
- ``guard`` reports every working-tree path outside the allowed prefixes
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import meta_loop  # noqa: E402

CONFIG = """\
virtual_models:
  chat-fast:
    fallback_chain:
      - provider: slow
        model: big
        priority: 1
      - provider: fast
        model: small
        priority: 2
  title-fast:
    fallback_chain:
      - provider: only
        model: solo
        priority: 1
"""


def scorecard(scores: dict[str, float], samples: int = 10) -> dict:
    """Build the scorecard shape ``aggregate`` writes."""
    return {
        "min_samples": 5,
        "models": {
            key: {"samples": samples, "score": score, "avg_latency_ms": 100.0}
            for key, score in scores.items()
        },
    }


@pytest.fixture()
def config_file(tmp_path: Path) -> Path:
    path = tmp_path / "virtual_models.yaml"
    path.write_text(CONFIG)
    return path


def order(config_path: Path) -> list[str]:
    """Return ``provider/model`` in file order for the first chain."""
    providers = [
        line.split(":", 1)[1].strip()
        for line in config_path.read_text().splitlines()
        if line.strip().startswith("- provider:")
    ]
    models = [
        line.split(":", 1)[1].strip()
        for line in config_path.read_text().splitlines()
        if line.strip().startswith("model:")
    ]
    return [f"{provider}/{model}" for provider, model in zip(providers, models)]


def test_propose_reorders_chain_by_score(config_file: Path) -> None:
    report = meta_loop.propose(
        config_file,
        scorecard({"slow/big": 0.2, "fast/small": 0.9}),
    )

    assert report["changed"] is True
    assert report["reordered"] is True
    assert report["reordered_chains"] == ["chat-fast"]
    assert order(config_file)[:2] == ["fast/small", "slow/big"]


def test_propose_is_idempotent(config_file: Path) -> None:
    card = scorecard({"slow/big": 0.2, "fast/small": 0.9})

    assert meta_loop.propose(config_file, card)["changed"] is True
    text_after_first = config_file.read_text()

    second = meta_loop.propose(config_file, card)

    assert second["changed"] is False
    assert config_file.read_text() == text_after_first


def test_chain_below_min_samples_is_left_alone(config_file: Path) -> None:
    original = config_file.read_text()

    report = meta_loop.propose(
        config_file,
        scorecard({"slow/big": 0.1, "fast/small": 0.9}, samples=1),
    )

    assert report["changed"] is False
    assert config_file.read_text() == original


def test_proposal_keeps_priorities_contiguous(config_file: Path) -> None:
    meta_loop.propose(config_file, scorecard({"slow/big": 0.2, "fast/small": 0.9}))

    report = meta_loop.verify(config_file)

    assert report["ok"] is True, report["errors"]


def test_inject_bad_produces_a_config_verify_rejects(config_file: Path) -> None:
    meta_loop.propose(
        config_file,
        scorecard({"slow/big": 0.2, "fast/small": 0.9}),
        inject_bad=True,
    )

    report = meta_loop.verify(config_file)

    assert report["ok"] is False
    assert any("provider must be a non-empty string" in error for error in report["errors"])


def test_guard_reports_paths_outside_the_allowlist(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "config").mkdir(parents=True)
    (repo / "scripts").mkdir()
    (repo / "config" / "virtual_models.yaml").write_text(CONFIG)
    (repo / "scripts" / "stowaway.py").write_text("")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)

    assert meta_loop.guard(["config"], root=repo) == ["scripts/stowaway.py"]
