#!/usr/bin/env python3
"""
Canary deployment manager for config rollout.

Tracks new config deployments, monitors telemetry during canary window,
and triggers automatic rollback on regressed fallback/error rates.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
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
) -> tuple[CanaryState, Optional[str]]:
    """Check active canary. Returns (state, revert_reason). Revert_reason is None if OK."""
    state = load_canary_state(state_path)
    if not state.active:
        return state, None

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


def _resolve_path(ref: str) -> Path:
    """Repo-relative or absolute path from the canary state."""
    path = Path(ref)
    return path if path.is_absolute() else _REPO_ROOT / path


def revert_canary(
    state: CanaryState,
    state_path: Path = DEFAULT_CANARY_STATE,
) -> bool:
    """Revert config from backup and clear canary state."""
    import shutil
    config_path = _resolve_path(state.config_file)
    backup_path = _resolve_path(state.backup_file)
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


# ---------------------------------------------------------------------------
# CLI
#
# Exit codes:
#   0 = clean: no active canary, still inside the window, or a successful revert
#   3 = regression detected and nothing was reverted (no --revert)
#   5 = a revert was attempted and failed
# ---------------------------------------------------------------------------


def _state_payload(state: CanaryState, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    payload = asdict(state)
    if extra:
        payload.update(extra)
    return payload


def _write_report(path: Optional[Path], payload: Dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Canary deployment manager for config rollouts")
    sub = parser.add_subparsers(dest="command", required=True)

    start = sub.add_parser("start", help="record a new canary window with a baseline")
    start.add_argument("--config", required=True, help="config file just deployed (repo-relative or absolute)")
    start.add_argument("--backup", required=True, help="timestamped backup to revert to")
    start.add_argument("--window-minutes", type=int, default=30)
    start.add_argument("--min-samples", type=int, default=50)
    start.add_argument("--fallback-threshold", type=float, default=0.10)
    start.add_argument("--error-threshold", type=float, default=0.05)
    start.add_argument("--telemetry-db", type=Path, default=DEFAULT_TELEMETRY_DB)
    start.add_argument("--state", type=Path, default=DEFAULT_CANARY_STATE)

    check = sub.add_parser("check", help="evaluate the active canary window")
    check.add_argument("--telemetry-db", type=Path, default=DEFAULT_TELEMETRY_DB)
    check.add_argument("--state", type=Path, default=DEFAULT_CANARY_STATE)
    check.add_argument(
        "--revert",
        action="store_true",
        help="restore the backup when the window regressed",
    )
    check.add_argument("--report", type=Path, default=None)

    revert = sub.add_parser("revert", help="restore the backup unconditionally")
    revert.add_argument("--state", type=Path, default=DEFAULT_CANARY_STATE)

    status = sub.add_parser("status", help="print the stored canary state")
    status.add_argument("--state", type=Path, default=DEFAULT_CANARY_STATE)
    status.add_argument("--report", type=Path, default=None)

    args = parser.parse_args(argv)

    if args.command == "start":
        state = start_canary(
            config_file=args.config,
            backup_file=args.backup,
            window_minutes=args.window_minutes,
            min_samples=args.min_samples,
            fallback_threshold=args.fallback_threshold,
            error_threshold=args.error_threshold,
            telemetry_db=args.telemetry_db,
            state_path=args.state,
        )
        print(json.dumps(_state_payload(state), sort_keys=True))
        return 0

    if args.command == "check":
        state, reason = check_canary(args.telemetry_db, args.state)
        reverted = False
        if reason is not None and args.revert:
            reverted = revert_canary(state, args.state)
        payload = _state_payload(
            state,
            {"regressed": reason is not None, "reason": reason, "reverted": reverted},
        )
        _write_report(args.report, payload)
        print(json.dumps(payload, sort_keys=True))
        if reason is None:
            return 0
        if reverted:
            return 0
        return 5 if args.revert else 3

    if args.command == "revert":
        state = load_canary_state(args.state)
        if not state.active:
            print("no active canary", file=sys.stderr)
            return 1
        return 0 if revert_canary(state, args.state) else 5

    if args.command == "status":
        payload = _state_payload(load_canary_state(args.state))
        _write_report(args.report, payload)
        print(json.dumps(payload, sort_keys=True))
        return 0

    parser.error(f"unknown command {args.command}")
    return 2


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
    logging.basicConfig(level=logging.DEBUG, format="%(levelname)s %(name)s: %(message)s")
    if "--self-test" in sys.argv[1:]:
        _self_test()
    else:
        sys.exit(main())