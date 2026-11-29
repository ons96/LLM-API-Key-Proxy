#!/usr/bin/env python3
"""
Rollback config to a previous revision.

Restores config files from timestamped .bak files created by reorder_chains.py
and other config writers. One-command rollback to prior state.

Usage:
    python scripts/rollback_config.py --config config/virtual_models.yaml
    python scripts/rollback_config.py --config config/virtual_models.yaml --list
    python scripts/rollback_config.py --config config/virtual_models.yaml --backup virtual_models.yaml.bak-1735689600
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import List, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

logger = logging.getLogger("rollback_config")

DEFAULT_CONFIG_PATH = _REPO_ROOT / "config" / "virtual_models.yaml"


def find_backups(config_path: Path) -> List[Path]:
    """Find all .bak-* files for the given config, sorted newest first."""
    pattern = f"{config_path.name}.bak-*"
    backups = list(config_path.parent.glob(pattern))
    backups.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return backups


def list_backups(config_path: Path) -> List[dict]:
    """Return list of backup info dicts with path, timestamp, age."""
    backups = find_backups(config_path)
    result = []
    now = time.time()
    for bak in backups:
        stat = bak.stat()
        # Extract timestamp from filename: config.yaml.bak-<ts>
        ts_str = bak.name.split(".bak-")[-1]
        try:
            ts = int(ts_str)
        except ValueError:
            ts = int(stat.st_mtime)
        age_sec = now - ts
        result.append({
            "path": bak,
            "timestamp": ts,
            "age_seconds": age_sec,
            "age_human": format_age(age_sec),
            "size": stat.st_size,
        })
    return result


def format_age(seconds: float) -> str:
    """Format age in human-readable form."""
    if seconds < 60:
        return f"{int(seconds)}s ago"
    if seconds < 3600:
        return f"{int(seconds/60)}m ago"
    if seconds < 86400:
        return f"{int(seconds/3600)}h ago"
    return f"{int(seconds/86400)}d ago"


def rollback(
    config_path: Path,
    backup_path: Optional[Path] = None,
    dry_run: bool = False,
) -> bool:
    """Rollback config to backup. If backup_path not given, use latest."""
    backups = find_backups(config_path)
    if not backups:
        logger.error("No backup files found for %s", config_path)
        return False

    target = backup_path or backups[0]
    if not target.exists():
        logger.error("Backup not found: %s", target)
        return False

    if not target.is_file():
        logger.error("Backup is not a file: %s", target)
        return False

    # Verify it's a valid backup for this config
    expected_prefix = f"{config_path.name}.bak-"
    if not target.name.startswith(expected_prefix):
        logger.error("Backup %s does not match config %s", target.name, config_path.name)
        return False

    logger.info("Rolling back %s -> %s", config_path, target)
    if dry_run:
        logger.info("DRY RUN: would copy %s to %s", target, config_path)
        return True

    # Atomic write: copy to temp then replace
    import tempfile
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=config_path.parent,
            prefix=f".{config_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            shutil.copyfileobj(target.open("rb"), tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp_path = Path(tmp.name)

        # Preserve original mode
        mode = config_path.stat().st_mode & 0o777 if config_path.exists() else 0o644
        tmp_path.chmod(mode)
        tmp_path.replace(config_path)
        logger.info("Rollback complete: restored %s from %s", config_path, target.name)
        return True
    except Exception as exc:
        logger.error("Rollback failed: %s", exc)
        if tmp_path and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        return False


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Rollback config to previous revision from .bak files"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"Config file to rollback (default: {DEFAULT_CONFIG_PATH})",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available backups and exit",
    )
    parser.add_argument(
        "--backup",
        type=Path,
        help="Specific backup file to restore (default: latest)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without writing",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Debug logging"
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    config_path = args.config
    if not config_path.is_absolute():
        config_path = _REPO_ROOT / config_path

    if not config_path.exists():
        logger.error("Config not found: %s", config_path)
        return 1

    if args.list:
        backups = list_backups(config_path)
        if not backups:
            print(f"No backups found for {config_path}")
            return 0
        print(f"Backups for {config_path}:")
        for i, b in enumerate(backups):
            marker = " <- latest" if i == 0 else ""
            print(f"  {i+1}. {b['path'].name}  ({b['age_human']}, {b['size']} bytes){marker}")
        return 0

    success = rollback(config_path, args.backup, args.dry_run)
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())