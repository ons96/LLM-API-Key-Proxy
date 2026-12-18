"""Tests for measured time ordering (task-board #1543)."""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import reorder_chains as rc  # noqa: E402
from reorder_chains import TelemetryStat  # noqa: E402


class TimeOrderingTest(unittest.TestCase):
    def test_time_sort_key_prefers_measured_time_and_uses_tps_as_tiebreaker(self):
        fast = TelemetryStat(
            "p", "fast", 10, 1.0, 10.0, 100.0,
            median_total_ms=500.0, p90_total_ms=800.0, coding_ms=400.0,
        )
        slow = TelemetryStat(
            "p", "slow", 10, 1.0, 500.0, 100.0,
            median_total_ms=900.0, p90_total_ms=1200.0, coding_ms=800.0,
        )
        fast_key = rc.compute_time_sort_key("coding-fast", "p", "fast", fast)
        slow_key = rc.compute_time_sort_key("coding-fast", "p", "slow", slow)
        self.assertIsNotNone(fast_key)
        self.assertIsNotNone(slow_key)
        self.assertLess(fast_key, slow_key)

        low_tps = TelemetryStat(
            "p", "a", 10, 1.0, 10.0, 100.0,
            median_total_ms=500.0, coding_ms=400.0,
        )
        high_tps = TelemetryStat(
            "p", "b", 10, 1.0, 20.0, 100.0,
            median_total_ms=500.0, coding_ms=400.0,
        )
        self.assertLess(
            rc.compute_time_sort_key("coding-fast", "p", "b", high_tps),
            rc.compute_time_sort_key("coding-fast", "p", "a", low_tps),
        )

    def test_title_fast_uses_short_title_task_time(self):
        stat = TelemetryStat(
            "p", "m", 10, 1.0, 10.0, 100.0,
            median_total_ms=900.0, title_ms=120.0, coding_ms=700.0,
        )
        key = rc.compute_time_sort_key("title-fast", "p", "m", stat)
        self.assertEqual(key[0], 120.0)

    def test_no_samples_returns_none(self):
        self.assertIsNone(
            rc.compute_time_sort_key("coding-fast", "p", "m", None, None)
        )
        empty = TelemetryStat("p", "m", 0, 0.0, 0.0, 0.0)
        self.assertIsNone(
            rc.compute_time_sort_key("coding-fast", "p", "m", empty)
        )

    def test_order_chain_puts_timed_first_and_untimed_after(self):
        stats = {
            ("p", "slow"): TelemetryStat(
                "p", "slow", 10, 1.0, 10.0, 100.0,
                median_total_ms=900.0, coding_ms=800.0,
            ),
            ("p", "fast"): TelemetryStat(
                "p", "fast", 10, 1.0, 10.0, 100.0,
                median_total_ms=500.0, coding_ms=400.0,
            ),
        }
        chain = [
            {"provider": "p", "model": "untimed-1", "priority": 1},
            {"provider": "p", "model": "slow", "priority": 2},
            {"provider": "p", "model": "untimed-2", "priority": 3},
            {"provider": "p", "model": "fast", "priority": 4},
        ]
        ordered, reasons, used = rc.order_chain_by_measured_time(
            "coding-fast", chain, stats, {}
        )
        self.assertTrue(used)
        self.assertEqual(
            [e["model"] for e in ordered],
            ["fast", "slow", "untimed-1", "untimed-2"],
        )
        self.assertTrue(any("time_rank" in line for line in reasons))
        self.assertTrue(any("no timing samples" in line for line in reasons))

    def test_untimed_chain_keeps_original_order(self):
        chain = [
            {"provider": "p", "model": "a", "priority": 1},
            {"provider": "p", "model": "b", "priority": 2},
        ]
        ordered, reasons, used = rc.order_chain_by_measured_time(
            "coding-fast", chain, {}, {}
        )
        self.assertFalse(used)
        self.assertEqual(ordered, chain)
        self.assertEqual(reasons, [])

    def test_soft_failed_tail_stays_last(self):
        stats = {
            ("p", "live"): TelemetryStat(
                "p", "live", 10, 1.0, 10.0, 100.0,
                median_total_ms=500.0, coding_ms=400.0,
            ),
        }
        chain = [
            {"provider": "p", "model": "soft", "priority": 1, "last_resort": True},
            {"provider": "p", "model": "live", "priority": 2},
        ]
        ordered, reasons, used = rc.order_chain_by_measured_time(
            "coding-fast", chain, stats, {}
        )
        self.assertTrue(used)
        self.assertEqual([e["model"] for e in ordered], ["live", "soft"])
        self.assertTrue(any("last-resort tail" in line for line in reasons))

    def test_quality_join_matches_vendor_model_and_dotted_versions(self):
        path = Path(tempfile.mkdtemp(prefix="quality_join_")) / "rankings.yaml"
        path.write_text(yaml.safe_dump({
            "models": [
                {"id": "google/gemini-2-5-flash", "scores": {"composite_score": 78}},
                {"id": "openai/gpt-5-2", "scores": {"composite_score": 60}},
            ]
        }))
        scores = rc.load_quality_scores(path)
        self.assertAlmostEqual(
            rc.lookup_quality_score(scores, "cliproxyapi", "gemini-2.5-flash"),
            0.78,
        )
        self.assertAlmostEqual(
            rc.lookup_quality_score(scores, "groq", "openai/gpt-5.2"), 0.60
        )
        self.assertEqual(rc.lookup_quality_score(scores, "p", "unknown"), 0.0)

    def test_quality_chain_puts_higher_tier_before_faster_low_tier(self):
        stats = {
            ("p", "strong"): TelemetryStat(
                "p", "strong", 10, 1.0, 10.0, 100.0,
                median_total_ms=900.0, coding_ms=800.0,
            ),
            ("p", "weak"): TelemetryStat(
                "p", "weak", 10, 1.0, 80.0, 100.0,
                median_total_ms=300.0, coding_ms=200.0,
            ),
        }
        quality = {"p/strong": 0.78, "p/weak": 0.39}
        chain = [
            {"provider": "p", "model": "weak", "priority": 1},
            {"provider": "p", "model": "strong", "priority": 2},
        ]
        ordered, reasons, used = rc.order_chain_by_measured_time(
            "coding-smart", chain, stats, {}, None, quality
        )
        self.assertTrue(used)
        self.assertEqual([e["model"] for e in ordered], ["strong", "weak"])
        self.assertTrue(any("quality_tier" in line for line in reasons))

        fast_ordered, _, _ = rc.order_chain_by_measured_time(
            "chat-fast", chain, stats, {}, None, quality
        )
        self.assertEqual([e["model"] for e in fast_ordered], ["weak", "strong"])

    def test_quality_chain_orders_time_inside_same_tier(self):
        stats = {
            ("p", "slow"): TelemetryStat(
                "p", "slow", 10, 1.0, 10.0, 100.0,
                median_total_ms=900.0, coding_ms=800.0,
            ),
            ("p", "fast"): TelemetryStat(
                "p", "fast", 10, 1.0, 10.0, 100.0,
                median_total_ms=300.0, coding_ms=200.0,
            ),
        }
        quality = {"p/slow": 0.60, "p/fast": 0.60}
        chain = [
            {"provider": "p", "model": "slow", "priority": 1},
            {"provider": "p", "model": "fast", "priority": 2},
        ]
        ordered, _, used = rc.order_chain_by_measured_time(
            "agent-build", chain, stats, {}, None, quality
        )
        self.assertTrue(used)
        self.assertEqual([e["model"] for e in ordered], ["fast", "slow"])

    def test_dry_run_reorder_uses_time_rank_and_keeps_file(self):
        tmp = tempfile.mkdtemp(prefix="time_order_")
        try:
            tmp_path = Path(tmp)
            cfg_path = tmp_path / "virtual_models.yaml"
            cfg_path.write_text(yaml.safe_dump({
                "metadata": {"generated_at": "2026-01-01T00:00:00Z"},
                "virtual_models": {
                    "coding-fast": {
                        "description": "test",
                        "fallback_chain": [
                            {"provider": "dummy", "model": "slow", "priority": 1},
                            {"provider": "dummy", "model": "fast", "priority": 2},
                        ],
                    }
                },
            }))
            before = cfg_path.read_text()
            timings = {
                ("dummy", "slow"): {"coding_ms": 900.0, "title_ms": 100.0},
                ("dummy", "fast"): {"coding_ms": 100.0, "title_ms": 90.0},
            }
            total, reordered, log = rc.reorder_config(
                cfg_path,
                str(tmp_path / "missing-telemetry.db"),
                window_h=24,
                min_samples=5,
                max_tps=3000.0,
                max_ttft_ms=30000.0,
                dry_run=True,
                task_timings=timings,
            )
            self.assertEqual(reordered, 1)
            self.assertTrue(any("time_rank" in line for line in log), log)
            self.assertEqual(cfg_path.read_text(), before)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
