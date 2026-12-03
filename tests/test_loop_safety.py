"""Tests for the loop safety tools carried over from #404 (#1424).

`scripts/canary.py` and `scripts/rollback_config.py` change or restore live
configuration, and #404 shipped them with no tests at all. These pin the
behaviour that makes the canary safe to trust: no revert without a baseline,
no revert on too few samples, revert exactly when a threshold is crossed, and a
rollback that is atomic, refuses a mismatched backup, and does nothing on
``--dry-run``.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import canary  # noqa: E402
import rollback_config as rb  # noqa: E402

EVENTS_SCHEMA = """
CREATE TABLE llm_events (
    provider TEXT,
    model TEXT,
    status TEXT,
    ts_start REAL,
    concrete_provider TEXT,
    concrete_model TEXT
)
"""


def make_db(path: Path, rows: list[tuple[float, str]]) -> Path:
    """Build a minimal telemetry DB with (ts_start, status) rows."""
    conn = sqlite3.connect(path)
    conn.execute(EVENTS_SCHEMA)
    conn.executemany(
        "INSERT INTO llm_events (provider, model, status, ts_start, concrete_provider, concrete_model)"
        " VALUES ('p', 'm', ?, ?, 'p', 'm')",
        [(status, ts) for ts, status in rows],
    )
    conn.commit()
    conn.close()
    return path


# ---------------------------------------------------------------- canary: rates


def test_fallback_and_error_rates() -> None:
    metrics = canary.CanaryMetrics(total_requests=10, fallback_count=2, error_count=1)

    assert metrics.fallback_rate == pytest.approx(0.2)
    assert metrics.error_rate == pytest.approx(0.1)


def test_rates_are_zero_without_requests() -> None:
    metrics = canary.CanaryMetrics()

    assert metrics.fallback_rate == 0.0
    assert metrics.error_rate == 0.0


# ------------------------------------------------------------ canary: decisions


def state(**overrides) -> canary.CanaryState:
    base = canary.CanaryState(
        active=True,
        config_file="config/virtual_models.yaml",
        backup_file="config/virtual_models.yaml.bak-1",
        deployed_at=time.time(),
        window_minutes=30,
        baseline=canary.CanaryMetrics(total_requests=100, fallback_count=10, error_count=5),
        min_samples=10,
        fallback_rate_threshold=0.10,
        error_rate_threshold=0.05,
    )
    for key, value in overrides.items():
        setattr(base, key, value)
    return base


def test_no_baseline_never_reverts() -> None:
    should, reason = state(baseline=None).should_revert(canary.CanaryMetrics(total_requests=999))

    assert should is False
    assert "baseline" in reason


def test_too_few_samples_never_reverts() -> None:
    current = canary.CanaryMetrics(total_requests=3, fallback_count=3, error_count=3)

    should, reason = state(min_samples=50).should_revert(current)

    assert should is False
    assert "insufficient samples" in reason


def test_reverts_on_fallback_rate_increase() -> None:
    current = canary.CanaryMetrics(total_requests=100, fallback_count=40, error_count=5)

    should, reason = state().should_revert(current)

    assert should is True
    assert "fallback rate" in reason


def test_reverts_on_error_rate_increase() -> None:
    current = canary.CanaryMetrics(total_requests=100, fallback_count=10, error_count=40)

    should, reason = state().should_revert(current)

    assert should is True
    assert "error rate" in reason


def test_within_thresholds_does_not_revert() -> None:
    current = canary.CanaryMetrics(total_requests=100, fallback_count=11, error_count=6)

    should, reason = state().should_revert(current)

    assert should is False
    assert "within thresholds" in reason


# --------------------------------------------------------- canary: persistence


def test_state_round_trips_including_baseline(tmp_path: Path) -> None:
    path = tmp_path / "canary_state.json"
    original = state()

    canary.save_canary_state(original, path)
    restored = canary.load_canary_state(path)

    assert restored.active is True
    assert restored.baseline is not None
    assert restored.baseline.fallback_rate == pytest.approx(0.1)


def test_missing_state_file_loads_inactive(tmp_path: Path) -> None:
    assert canary.load_canary_state(tmp_path / "absent.json").active is False


def test_corrupt_state_file_loads_inactive(tmp_path: Path) -> None:
    path = tmp_path / "canary_state.json"
    path.write_text("{not json")

    assert canary.load_canary_state(path).active is False


# ------------------------------------------------------------- canary: metrics


def test_compute_metrics_counts_statuses(tmp_path: Path) -> None:
    now = time.time()
    db = make_db(
        tmp_path / "telemetry.db",
        [(now - 10, "ok"), (now - 9, "fallback"), (now - 8, "error"), (now - 7, "ok")],
    )

    metrics = canary.compute_metrics(db, now - 60, now)

    assert metrics.total_requests == 4
    assert metrics.fallback_count == 1
    assert metrics.error_count == 1


def test_compute_metrics_on_missing_db_is_empty(tmp_path: Path) -> None:
    metrics = canary.compute_metrics(tmp_path / "absent.db", 0.0)

    assert metrics.total_requests == 0


def test_compute_metrics_outside_window_is_empty(tmp_path: Path) -> None:
    now = time.time()
    db = make_db(tmp_path / "telemetry.db", [(now - 5000, "ok")])

    assert canary.compute_metrics(db, now - 60, now).total_requests == 0


# --------------------------------------------------------------- canary: flow


def test_start_records_an_active_canary(tmp_path: Path) -> None:
    db = make_db(tmp_path / "telemetry.db", [(time.time() - 5, "ok")])
    state_path = tmp_path / "state.json"

    started = canary.start_canary(
        "config/virtual_models.yaml",
        "config/virtual_models.yaml.bak-1",
        telemetry_db=db,
        state_path=state_path,
    )

    assert started.active is True
    assert canary.load_canary_state(state_path).active is True


def test_check_retires_an_expired_canary(tmp_path: Path) -> None:
    state_path = tmp_path / "state.json"
    expired = state(deployed_at=time.time() - 7200, window_minutes=30)
    canary.save_canary_state(expired, state_path)

    after, reason = canary.check_canary(tmp_path / "absent.db", state_path)

    assert reason is None
    assert after.active is False


def test_check_reports_a_regression(tmp_path: Path) -> None:
    now = time.time()
    state_path = tmp_path / "state.json"
    canary.save_canary_state(state(deployed_at=now - 60, window_minutes=600), state_path)
    db = make_db(
        tmp_path / "telemetry.db",
        [(now - 30 + index, "fallback") for index in range(20)],
    )

    _, reason = canary.check_canary(db, state_path)

    assert reason is not None
    assert "fallback rate" in reason


def test_revert_restores_the_backup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(canary, "_REPO_ROOT", tmp_path)
    (tmp_path / "config").mkdir()
    config = tmp_path / "config" / "virtual_models.yaml"
    backup = tmp_path / "config" / "virtual_models.yaml.bak-1"
    config.write_text("current\n")
    backup.write_text("previous\n")
    state_path = tmp_path / "state.json"
    active = state()
    canary.save_canary_state(active, state_path)

    assert canary.revert_canary(active, state_path) is True
    assert config.read_text() == "previous\n"
    assert canary.load_canary_state(state_path).active is False


def test_revert_without_backup_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(canary, "_REPO_ROOT", tmp_path)

    assert canary.revert_canary(state(), tmp_path / "state.json") is False


# ------------------------------------------------------------- rollback tool


def write_config_with_backups(tmp_path: Path, contents: list[str]) -> Path:
    config = tmp_path / "virtual_models.yaml"
    config.write_text("current\n")
    now = int(time.time())
    for index, body in enumerate(contents):
        backup = tmp_path / f"virtual_models.yaml.bak-{now - 100 + index}"
        backup.write_text(body)
    return config


def test_find_backups_is_newest_first(tmp_path: Path) -> None:
    config = write_config_with_backups(tmp_path, ["oldest\n", "newest\n"])

    backups = rb.find_backups(config)

    assert len(backups) == 2
    assert backups[0].read_text() == "newest\n"


def test_rollback_restores_the_latest_backup(tmp_path: Path) -> None:
    config = write_config_with_backups(tmp_path, ["oldest\n", "newest\n"])

    assert rb.rollback(config) is True
    assert config.read_text() == "newest\n"


def test_rollback_dry_run_leaves_the_config_alone(tmp_path: Path) -> None:
    config = write_config_with_backups(tmp_path, ["previous\n"])

    assert rb.rollback(config, dry_run=True) is True
    assert config.read_text() == "current\n"


def test_rollback_without_backups_fails(tmp_path: Path) -> None:
    config = tmp_path / "virtual_models.yaml"
    config.write_text("current\n")

    assert rb.rollback(config) is False


def test_rollback_refuses_a_mismatched_backup(tmp_path: Path) -> None:
    config = write_config_with_backups(tmp_path, ["previous\n"])
    stranger = tmp_path / "other.yaml.bak-1"
    stranger.write_text("not mine\n")

    assert rb.rollback(config, backup_path=stranger) is False
    assert config.read_text() == "current\n"


def test_list_backups_reports_age_and_size(tmp_path: Path) -> None:
    config = write_config_with_backups(tmp_path, ["previous\n"])

    listed = rb.list_backups(config)

    assert len(listed) == 1
    assert listed[0]["size"] == len("previous\n")
    assert listed[0]["age_seconds"] >= 0


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(5, "5s ago"), (120, "2m ago"), (7300, "2h ago"), (200000, "2d ago")],
)
def test_format_age(seconds: float, expected: str) -> None:
    assert rb.format_age(seconds) == expected


# --------------------------------------------------- canary: CLI + one command


def test_cli_check_reverts_an_injected_regression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bad-but-deployed config comes back byte-for-byte on one command."""
    monkeypatch.setattr(canary, "_REPO_ROOT", tmp_path)
    (tmp_path / "config").mkdir()
    config = tmp_path / "config" / "virtual_models.yaml"
    backup = tmp_path / "config" / "virtual_models.yaml.bak-1"
    config.write_text("regressed: true\n")
    backup.write_bytes(b"previous: yes\n  nested: value\n")
    expected = hashlib.sha256(backup.read_bytes()).hexdigest()

    now = time.time()
    state_path = tmp_path / "state.json"
    canary.save_canary_state(
        state(deployed_at=now - 60, window_minutes=600), state_path
    )
    db = make_db(
        tmp_path / "telemetry.db",
        [(now - 30 + index, "fallback") for index in range(20)],
    )
    report = tmp_path / "canary.json"

    code = canary.main(
        [
            "check",
            "--state", str(state_path),
            "--telemetry-db", str(db),
            "--revert",
            "--report", str(report),
        ]
    )

    assert code == 0
    assert hashlib.sha256(config.read_bytes()).hexdigest() == expected
    assert canary.load_canary_state(state_path).active is False
    payload = json.loads(report.read_text())
    assert payload["regressed"] is True
    assert payload["reverted"] is True


def test_cli_check_without_revert_leaves_the_config_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(canary, "_REPO_ROOT", tmp_path)
    (tmp_path / "config").mkdir()
    config = tmp_path / "config" / "virtual_models.yaml"
    config.write_text("regressed: true\n")
    (tmp_path / "config" / "virtual_models.yaml.bak-1").write_text("previous\n")
    now = time.time()
    state_path = tmp_path / "state.json"
    canary.save_canary_state(
        state(deployed_at=now - 60, window_minutes=600), state_path
    )
    db = make_db(
        tmp_path / "telemetry.db",
        [(now - 30 + index, "fallback") for index in range(20)],
    )

    code = canary.main(
        ["check", "--state", str(state_path), "--telemetry-db", str(db)]
    )

    assert code == 3
    assert config.read_text() == "regressed: true\n"


def test_cli_start_records_a_window(tmp_path: Path) -> None:
    db = make_db(tmp_path / "telemetry.db", [(time.time() - 5, "ok")])
    state_path = tmp_path / "state.json"

    code = canary.main(
        [
            "start",
            "--config", "config/virtual_models.yaml",
            "--backup", "config/virtual_models.yaml.bak-1",
            "--state", str(state_path),
            "--telemetry-db", str(db),
        ]
    )

    assert code == 0
    loaded = canary.load_canary_state(state_path)
    assert loaded.active is True
    assert loaded.backup_file == "config/virtual_models.yaml.bak-1"


def test_rollback_is_byte_for_byte(tmp_path: Path) -> None:
    """The acceptance property: the restored file hashes the same as the backup."""
    config = tmp_path / "virtual_models.yaml"
    config.write_text("current\n")
    backup = tmp_path / "virtual_models.yaml.bak-100"
    backup.write_bytes(b"previous: yes\n  nested: value\n")
    expected = hashlib.sha256(backup.read_bytes()).hexdigest()

    assert rb.rollback(config) is True

    assert hashlib.sha256(config.read_bytes()).hexdigest() == expected
