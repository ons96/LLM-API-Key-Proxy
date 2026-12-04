#!/usr/bin/env python3
"""
Canary deployment manager for config rollout.

Tracks new config deployments, monitors telemetry during canary window,
and triggers automatic rollback on regressed fallback/error rates.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("canary")

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CANARY_STATE = _REPO_ROOT / "data" / "canary_state.json"
DEFAULT_TELEMETRY_DB = _REPO_ROOT / "data" / "telemetry.db"


@dataclass
class CanaryMetrics:
    """Telemetry metrics for a time window."""

    total_requests: int = 0
    fallback_count: int = 0
    error_count: int = 0
    window_start: float = 0.0
    window_end: float = 0.0

    @property
    def fallback_rate(self) -> float:
        return self.fallback_count / self.total_requests if self.total_requests > 0 else 0.0

    @property
    def error_rate(self) -> float:
        return self.error_count / self.total_requests if self.total_requests > 0 else 0.0


@dataclass
class CanaryState:
    """Persistent canary deployment state."""

    active: bool = False
    config_file: str = ""
    backup_file: str = ""
    deployed_at: float = 0.0
    window_minutes: int = 30
    baseline: Optional[CanaryMetrics] = None
    min_samples: int = 50
    fallback_rate_threshold: float = 0.10  # pp increase
    error_rate_threshold: float = 0.05     # pp increase

    def is_expired(self, now: float = None) -> bool:
        """Check if canary window has elapsed."""
        now = now or time.time()
        return now >= self.deployed_at + (self.window_minutes * 60)

    def time_remaining(self, now: float = None) -> float:
        """Seconds remaining in canary window."""
        now = now or time.time()
        return max(0.0, self.deployed_at + (self.window_minutes * 60) - now)

    def should_revert(self, current: CanaryMetrics) -> tuple[bool, str]:
        """Check if current metrics warrant rollback."""
        if not self.baseline:
            return False, "no baseline"
        if current.total_requests < self.min_samples:
            return False, f"insufficient samples ({current.total_requests} < {self.min_samples})"

        fb_increase = current.fallback_rate - self.baseline.fallback_rate
        err_increase = current.error_rate - self.baseline.error_rate

        if fb_increase > self.fallback_rate_threshold:
            return True, f"fallback rate increased {fb_increase:.3f} > {self.fallback_rate_threshold}"
        if err_increase > self.error_rate_threshold:
            return True, f"error rate increased {err_increase:.3f} > {self.error_rate_threshold}"
        return False, "metrics within thresholds"


def load_canary_state(path: Path = DEFAULT_CANARY_STATE) -> CanaryState:
    """Load canary state from JSON file."""
    if not path.exists():
        return CanaryState()
    try:
        with path.open("r") as f:
            data = json.load(f)
        # Reconstruct nested dataclasses
        baseline = None
        if data.get("baseline"):
            baseline = CanaryMetrics(**data["baseline"])
        data["baseline"] = baseline
        return CanaryState(**data)
    except Exception as exc:
        logger.warning("failed to load canary state: %s", exc)
        return CanaryState()


def save_canary_state(state: CanaryState, path: Path = DEFAULT_CANARY_STATE) -> None:
    """Save canary state to JSON file atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    import tempfile
    tmp_path = None
    try:
        data = asdict(state)
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as tmp:
            json.dump(data, tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp_path = Path(tmp.name)
        tmp_path.replace(path)
    except Exception as exc:
        logger.error("failed to save canary state: %s", exc)
        if tmp_path and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def compute_metrics(
    db_path: Path,
    since: float,
    until: float = None,
) -> CanaryMetrics:
    """Compute fallback/error rates from telemetry DB for time window."""
    if not db_path.exists():
        return CanaryMetrics()
    until = until or time.time()
    import sqlite3
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.execute("PRAGMA table_info(llm_events)")
        cols = {row["name"] for row in cur.fetchall()}
        required = {"provider", "model", "status", "ts_start", "concrete_provider", "concrete_model"}
        if not required.issubset(cols):
            return CanaryMetrics()

        # Count total, fallbacks (status=fallback), errors (status=error or 5xx)
        # Note: fallback detection depends on gateway logging concrete_provider != provider
        # or a specific 'fallback' status. We'll use status for now.
        cur = conn.execute(
            """
            SELECT
                COUNT(*) as total,
                SUM(CASE WHEN status='fallback' THEN 1 ELSE 0 END) as fallbacks,
                SUM(CASE WHEN status IN ('error', 'timeout', 'rate_limit') THEN 1 ELSE 0 END) as errors
            FROM llm_events
            WHERE ts_start >= ? AND ts_start < ?
            """,
            (since, until),
        )
        row = cur.fetchone()
        total = row["total"] or 0
        fallbacks = row["fallbacks"] or 0
        errors = row["errors"] or 0
        return CanaryMetrics(
            total_requests=total,
            fallback_count=fallbacks,
            error_count=errors,
            window_start=since,
            window_end=until,
        )
    except Exception as exc:
        logger.warning("failed to compute metrics: %s", exc)
        return CanaryMetrics()
    finally:
        conn.close()


def start_canary(
    config_file: str,
    backup_file: str,
    window_minutes: int = 30,
    min_samples: int = 50,
    fallback_threshold: float = 0.10,
    error_threshold: float = 0.05,
    telemetry_db: Path = DEFAULT_TELEMETRY_DB,
    state_path: Path = DEFAULT_CANARY_STATE,
) -> CanaryState:
    """Start a new canary deployment. Records baseline metrics from previous window."""
    now = time.time()
    # Baseline = window before deployment (same duration as canary window)
    baseline_start = now - (window_minutes * 60)
    baseline = compute_metrics(telemetry_db, baseline_start, now)

    state = CanaryState(
        active=True,
        config_file=config_file,
        backup_file=backup_file,
        deployed_at=now,
        window_minutes=window_minutes,
        baseline=baseline,
        min_samples=min_samples,
        fallback_rate_threshold=fallback_threshold,
        error_rate_threshold=error_threshold,
    )
    save_canary_state(state, state_path)
    logger.info(
        "Canary started for %s (backup: %s), baseline: total=%d fb_rate=%.3f err_rate=%.3f",
        config_file, backup_file, baseline.total_requests, baseline.fallback_rate, baseline.error_rate
    )
    return state


def check_canary(
    telemetry_db: Path = DEFAULT_TELEMETRY_DB,
    state_path: Path = DEFAULT_CANARY_STATE,
    config_file: Optional[str] = None,
) -> tuple[CanaryState, Optional[str]]:
    """Check active canary. Returns (state, revert_reason). Revert_reason is None if OK.

    When config_file is given, a canary deployed for a different config is
    ignored: the state slot is global, so an unrelated canary must not block or
    revert the caller's config.
    """
    state = load_canary_state(state_path)
    if not state.active:
        return state, None

    if config_file is not None and state.config_file and state.config_file != config_file:
        logger.debug(
            "Canary for %s not applicable to %s; ignoring",
            state.config_file, config_file,
        )
        return CanaryState(), None

    now = time.time()
    if state.is_expired(now):
        # Canary window passed without regression
        logger.info("Canary for %s completed successfully", state.config_file)
        state.active = False
        state.backup_file = ""
        save_canary_state(state, state_path)
        return state, None

    # Compute current window metrics (from deployment to now)
    current = compute_metrics(telemetry_db, state.deployed_at, now)
    should_revert, reason = state.should_revert(current)
    if should_revert:
        logger.warning("Canary regression detected for %s: %s", state.config_file, reason)
        return state, reason

    logger.debug(
        "Canary for %s ongoing: total=%d fb_rate=%.3f err_rate=%.3f (%.0fs left)",
        state.config_file, current.total_requests, current.fallback_rate, current.error_rate,
        state.time_remaining(now)
    )
    return state, None


def _resolve(stored: str) -> Path:
    """Stored paths may be repo-relative or absolute (config outside the repo)."""
    path = Path(stored)
    return path if path.is_absolute() else _REPO_ROOT / path


def revert_canary(
    state: CanaryState,
    state_path: Path = DEFAULT_CANARY_STATE,
) -> bool:
    """Revert config from backup and clear canary state."""
    import shutil
    config_path = _resolve(state.config_file)
    backup_path = _resolve(state.backup_file)
    if not backup_path.exists():
        logger.error("Backup not found for revert: %s", backup_path)
        return False
    try:
        shutil.copy2(backup_path, config_path)
        logger.info("Reverted %s from %s", config_path, backup_path)
    except Exception as exc:
        logger.error("Revert failed: %s", exc)
        return False
    state.active = False
    state.backup_file = ""
    save_canary_state(state, state_path)
    return True


def _self_test() -> None:
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        state_path = Path(tmpdir) / "canary_state.json"
        db_path = Path(tmpdir) / "telemetry.db"
        import sqlite3
        conn = sqlite3.connect(db_path)
        conn.execute("""
            CREATE TABLE llm_events (
                provider TEXT, model TEXT, status TEXT, ts_start REAL,
                concrete_provider TEXT, concrete_model TEXT
            )
        """)
        now = time.time()
        # Baseline window (30 min ending at now-1800): 100 requests, 5% fallback, 2% error
        baseline_end = now - 1800
        baseline_start = baseline_end - 1800
        for i in range(100):
            status = "success"
            if i < 5:
                status = "fallback"
            elif i < 7:
                status = "error"
            ts = baseline_start + (i * (baseline_end - baseline_start) / 100)
            conn.execute(
                "INSERT INTO llm_events (provider, model, status, ts_start) VALUES (?, ?, ?, ?)",
                ("p", "m", status, ts)
            )
        # Canary window (started at now-1800, now is now): 50 requests, 20% fallback, 10% error
        canary_start = baseline_end
        for i in range(50):
            status = "success"
            if i < 10:
                status = "fallback"
            elif i < 15:
                status = "error"
            ts = canary_start + (i * 1800 / 50)
            conn.execute(
                "INSERT INTO llm_events (provider, model, status, ts_start) VALUES (?, ?, ?, ?)",
                ("p", "m", status, ts)
            )
        conn.commit()
        conn.close()

        # Start canary at baseline_end (30 min ago), baseline is the 30 min before that
        # Use 60 min window so it hasn't expired yet
        state = CanaryState(
            active=True,
            config_file="config/virtual_models.yaml",
            backup_file="config/virtual_models.yaml.bak-123",
            deployed_at=baseline_end,
            window_minutes=60,
            min_samples=10,
            fallback_rate_threshold=0.10,
            error_rate_threshold=0.05,
        )
        # Manually set baseline
        state.baseline = compute_metrics(db_path, baseline_start, baseline_end)
        save_canary_state(state, state_path)

        assert state.active
        assert abs(state.baseline.fallback_rate - 0.05) < 0.01, f"got {state.baseline.fallback_rate}"
        assert abs(state.baseline.error_rate - 0.02) < 0.01, f"got {state.baseline.error_rate}"

        # Check canary - should detect regression
        state, reason = check_canary(telemetry_db=db_path, state_path=state_path)
        assert reason is not None, "expected regression reason"
        assert "fallback rate increased" in reason, f"got {reason}"

        # Revert (skip actual file copy since backup is fake)
        state.active = False
        state.backup_file = ""
        save_canary_state(state, state_path)
        assert not state.active
        print("canary self-test OK")


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.DEBUG, format="%(levelname)s %(name)s: %(message)s")
    _self_test()