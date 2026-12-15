#!/usr/bin/env python3
"""Read-only attempt health for the client-verification loop (H4 extras).

Reads the router state DB (ROUTER_STATE_DB or --db) in read-only mode and
reports pending attempts, stale (ungraded too long) attempts, and grade
rates per deployment. Never writes, never prints session ids or hashes.

Exit codes: 0 healthy, 1 DB missing/unreadable, 2 stale pending attempts
older than --stale-hours exist (so cron/systemd can alarm on it).
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from pathlib import Path


def _connect(db_path: str) -> sqlite3.Connection:
    uri = f"file:{Path(db_path).expanduser()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def health(db_path: str, stale_hours: float, now: float | None = None) -> dict:
    now = time.time() if now is None else now
    cutoff = now - stale_hours * 3600
    with _connect(db_path) as conn:
        pending_rows = conn.execute(
            "SELECT attempt_id, deployment, created_at FROM attempts "
            "WHERE graded_at IS NULL ORDER BY created_at"
        ).fetchall()
        verdict_rows = conn.execute(
            "SELECT verdict, COUNT(*) FROM attempts WHERE verdict IS NOT NULL GROUP BY verdict"
        ).fetchall()
        deploy_rows = conn.execute(
            "SELECT deployment, COUNT(*), SUM(CASE WHEN grade = 1 THEN 1 ELSE 0 END) "
            "FROM attempts WHERE graded_at IS NOT NULL GROUP BY deployment ORDER BY deployment"
        ).fetchall()
    pending = len(pending_rows)
    stale = [r for r in pending_rows if r[2] < cutoff]
    oldest_age_h = round((now - pending_rows[0][2]) / 3600, 2) if pending_rows else None
    graded_total = sum(n for _, n in verdict_rows)
    passed = dict(verdict_rows).get("pass", 0)
    return {
        "db": db_path,
        "pending": pending,
        "pending_stale": len(stale),
        "oldest_pending_age_hours": oldest_age_h,
        "stale_threshold_hours": stale_hours,
        "graded": graded_total,
        "pass_rate": round(passed / graded_total, 3) if graded_total else None,
        "verdicts": {v: n for v, n in verdict_rows},
        "deployments": {
            d: {"graded": n, "passed": p, "pass_rate": round(p / n, 3) if n else None}
            for d, n, p in deploy_rows
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=os.environ.get("ROUTER_STATE_DB", ""), help="router state DB path")
    parser.add_argument("--stale-hours", type=float, default=24.0, help="pending older than this is stale")
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = parser.parse_args(argv)
    if not args.db:
        print("no DB: pass --db or set ROUTER_STATE_DB", file=sys.stderr)
        return 1
    if args.db == ":memory:" or not Path(args.db).expanduser().exists():
        print(f"DB not found/readable: {args.db}", file=sys.stderr)
        return 1
    try:
        report = health(args.db, args.stale_hours)
    except sqlite3.Error as exc:
        print(f"DB unreadable: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"pending: {report['pending']} (stale >{report['stale_threshold_hours']}h: {report['pending_stale']}, oldest age h: {report['oldest_pending_age_hours']})")
        print(f"graded: {report['graded']}, pass_rate: {report['pass_rate']}, verdicts: {report['verdicts']}")
        for name, stats in report["deployments"].items():
            print(f"  {name}: graded={stats['graded']} passed={stats['passed']} pass_rate={stats['pass_rate']}")
    return 2 if report["pending_stale"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
