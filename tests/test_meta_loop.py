"""Tests for scripts/meta_loop.py verify/aggregate gates.

Covers the two gates that make the nightly loop honest:
- verify --baseline rejects a proposal that trims a chain or drops a model
  (without --baseline a gutted config still verifies clean).
- aggregate --fail-on-empty exits non-zero when telemetry is empty.

Run: python -m pytest tests/test_meta_loop.py -v
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "scripts"))

import meta_loop  # noqa: E402

_LIVE_CONFIG = _REPO_ROOT / "config" / "virtual_models.yaml"


def _load_live() -> dict:
    with _LIVE_CONFIG.open() as handle:
        return yaml.safe_load(handle)


def _write(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def _gut(data: dict) -> dict:
    """Keep only the first chain entry of every model: the real regression shape."""
    for spec in data["virtual_models"].values():
        chain = spec.get("fallback_chain") or []
        spec["fallback_chain"] = [dict(chain[0], priority=1)] if chain else []
    return data


def _check(report: dict, name: str) -> dict:
    matches = [c for c in report["checks"] if c["name"] == name]
    assert matches, f"no {name} check in {[c['name'] for c in report['checks']]}"
    return matches[0]


class TestVerifyBaseline(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.live = _load_live()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_unchanged_config_passes_against_baseline(self) -> None:
        baseline = _write(self.tmp / "baseline.yaml", _load_live())
        current = _write(self.tmp / "current.yaml", _load_live())

        report = meta_loop.verify(current, baseline_path=baseline)

        self.assertTrue(report["ok"], report["errors"])
        self.assertTrue(_check(report, "baseline_models_kept")["ok"])
        self.assertTrue(_check(report, "chains_not_shrunk")["ok"])

    def test_gutted_chains_fail_against_baseline(self) -> None:
        baseline = _write(self.tmp / "baseline.yaml", _load_live())
        current = _write(self.tmp / "current.yaml", _gut(_load_live()))

        report = meta_loop.verify(current, baseline_path=baseline)

        self.assertFalse(report["ok"])
        shrunk = _check(report, "chains_not_shrunk")
        self.assertFalse(shrunk["ok"])
        self.assertIn("->", shrunk["detail"])
        self.assertTrue(
            any(err.startswith("chains_not_shrunk:") for err in report["errors"]),
            report["errors"],
        )

    def test_dropped_virtual_model_fails_against_baseline(self) -> None:
        baseline = _write(self.tmp / "baseline.yaml", _load_live())
        data = _load_live()
        dropped = sorted(data["virtual_models"])[0]
        del data["virtual_models"][dropped]
        current = _write(self.tmp / "current.yaml", data)

        report = meta_loop.verify(current, baseline_path=baseline)

        self.assertFalse(report["ok"])
        kept = _check(report, "baseline_models_kept")
        self.assertFalse(kept["ok"])
        self.assertIn(dropped, kept["detail"])

    def test_gutted_config_passes_without_baseline(self) -> None:
        """Documents the gap the flag closes: per-entry checks cannot see a trim."""
        current = _write(self.tmp / "current.yaml", _gut(_load_live()))

        report = meta_loop.verify(current)

        self.assertTrue(report["ok"], report["errors"])


class TestAggregateFailOnEmpty(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        # A DB with no telemetry rows: aggregate must not pretend it saw samples.
        self.db = self.tmp / "empty.db"
        self.db.write_bytes(b"")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _aggregate(self, *extra: str) -> int:
        return meta_loop.main(
            [
                "aggregate",
                "--telemetry",
                str(self.db),
                "--out",
                str(self.tmp / "scorecard.json"),
                "--report",
                str(self.tmp / "scorecard.md"),
                *extra,
            ]
        )

    def test_empty_telemetry_exits_zero_by_default(self) -> None:
        self.assertEqual(self._aggregate(), 0)

    def test_empty_telemetry_fails_closed_with_flag(self) -> None:
        self.assertEqual(self._aggregate("--fail-on-empty"), 1)


if __name__ == "__main__":
    unittest.main()
