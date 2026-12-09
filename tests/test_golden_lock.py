"""Tests for the golden input pin (#1459).

The pin is the mechanism that stops the meta-loop moving its own goalposts, so
these tests cover both directions: an unchanged input passes, and a changed,
added or removed golden input fails.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import golden_lock  # noqa: E402


def _seed(root: Path, content: str = '{"trace": "golden"}\n') -> Path:
    """Create a minimal repository layout with one golden input and a lock."""
    golden = root / "scripts" / "golden"
    golden.mkdir(parents=True)
    (golden / "routing_replay.json").write_text(content, encoding="utf-8")
    corpus = root / "tests" / "fixtures"
    corpus.mkdir(parents=True)
    (corpus / "golden_routing.jsonl").write_text('{"id": "x"}\n', encoding="utf-8")
    golden_lock.write_lock(root)
    return root / golden_lock.LOCK_PATH


def test_repository_pins_hold():
    assert golden_lock.verify() == []


def test_lock_pins_every_golden_input():
    lock = golden_lock.read_lock()
    assert set(lock["pins"]) == set(golden_lock.golden_inputs())
    assert "scripts/golden/routing_replay.json" in lock["pins"]
    assert "tests/fixtures/golden_routing.jsonl" in lock["pins"]


def test_unchanged_inputs_verify(tmp_path):
    lock_path = _seed(tmp_path)
    assert golden_lock.verify(tmp_path, lock_path) == []


def test_changed_golden_input_fails(tmp_path):
    lock_path = _seed(tmp_path)
    (tmp_path / "scripts" / "golden" / "routing_replay.json").write_text(
        '{"trace": "moved"}\n', encoding="utf-8"
    )
    mismatches = golden_lock.verify(tmp_path, lock_path)
    assert len(mismatches) == 1
    assert "scripts/golden/routing_replay.json" in mismatches[0]
    assert "eval-change" in mismatches[0]


def test_unpinned_golden_input_fails(tmp_path):
    lock_path = _seed(tmp_path)
    (tmp_path / "scripts" / "golden" / "extra_replay.json").write_text(
        "{}\n", encoding="utf-8"
    )
    mismatches = golden_lock.verify(tmp_path, lock_path)
    assert len(mismatches) == 1
    assert "unpinned golden input" in mismatches[0]
    assert "extra_replay.json" in mismatches[0]


def test_missing_pinned_input_fails(tmp_path):
    lock_path = _seed(tmp_path)
    (tmp_path / "tests" / "fixtures" / "golden_routing.jsonl").unlink()
    mismatches = golden_lock.verify(tmp_path, lock_path)
    assert any("pinned golden input is missing" in line for line in mismatches)


def test_write_prunes_stale_pins(tmp_path):
    lock_path = _seed(tmp_path)
    (tmp_path / "scripts" / "golden" / "routing_replay.json").unlink()
    (tmp_path / "scripts" / "golden" / "new_replay.json").write_text(
        "{}\n", encoding="utf-8"
    )
    golden_lock.write_lock(tmp_path)
    pins = golden_lock.read_lock(lock_path)["pins"]
    assert "scripts/golden/routing_replay.json" not in pins
    assert "scripts/golden/new_replay.json" in pins
    assert golden_lock.verify(tmp_path, lock_path) == []


def test_evaluator_version_tracks_the_pin_set(tmp_path):
    _seed(tmp_path)
    old = golden_lock.evaluator_version(tmp_path)
    assert old and old.startswith("ev1-")

    (tmp_path / "scripts" / "golden" / "routing_replay.json").write_text(
        '{"trace": "moved"}\n', encoding="utf-8"
    )
    golden_lock.write_lock(tmp_path)
    new = golden_lock.evaluator_version(tmp_path)
    assert new != old

    # Re-pinning identical bytes reproduces the same version.
    golden_lock.write_lock(tmp_path)
    assert golden_lock.evaluator_version(tmp_path) == new


def test_evaluator_version_is_stable_for_this_repository():
    version = golden_lock.evaluator_version()
    assert version == golden_lock.evaluator_version()
    assert version and version.startswith("ev1-")


def test_version_without_a_lock_is_none(tmp_path):
    assert golden_lock.evaluator_version(tmp_path) is None


def test_cli_reports_failure_on_a_moved_goalpost(tmp_path, capsys, monkeypatch):
    _seed(tmp_path)
    monkeypatch.setattr(golden_lock, "REPO_ROOT", tmp_path)
    (tmp_path / "scripts" / "golden" / "routing_replay.json").write_text(
        '{"trace": "moved"}\n', encoding="utf-8"
    )
    assert golden_lock.main(["golden_lock.py"]) == 1
    assert "golden pin: FAILED" in capsys.readouterr().err


def test_cli_version_prints_the_digest(capsys):
    assert golden_lock.main(["golden_lock.py", "--version"]) == 0
    assert capsys.readouterr().out.strip().startswith("ev1-")


def test_lock_file_is_protected():
    codeowners = (REPO_ROOT / ".github" / "CODEOWNERS").read_text(encoding="utf-8")
    assert "/scripts/golden/" in codeowners
    assert "/scripts/golden_lock.py" in codeowners
