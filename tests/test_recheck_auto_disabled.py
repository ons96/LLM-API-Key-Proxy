"""Tests for the report-only auto-disabled provider recheck."""

import sys
import tempfile
import unittest
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import recheck_auto_disabled as rad  # noqa: E402


class AutoDisabledRecheckTest(unittest.TestCase):
    def test_select_targets_skips_manual_disables(self):
        doc = {
            "providers": {
                "auto": {
                    "enabled": False,
                    "_auto_disabled_reason": "429 rate limited",
                    "base_url": "https://a.example/v1",
                    "env_var": "A_KEY",
                    "free_tier_models": ["m1", "m2"],
                },
                "manual": {
                    "enabled": False,
                    "base_url": "https://m.example/v1",
                    "env_var": "M_KEY",
                    "free_tier_models": ["m3"],
                },
                "on": {
                    "enabled": True,
                    "base_url": "https://on.example/v1",
                    "free_tier_models": ["m4"],
                },
            }
        }
        targets = rad.select_targets(doc, {"A_KEY": "k"}, max_models=1)
        self.assertEqual(
            [(t["provider"], t["model"], t["has_key"]) for t in targets],
            [("auto", "m1", True)],
        )

    def test_run_recheck_is_report_only(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = tmp / "router_config.yaml"
            cfg.write_text(
                yaml.safe_dump(
                    {
                        "providers": {
                            "auto": {
                                "enabled": False,
                                "_auto_disabled_reason": "429 rate limited",
                                "base_url": "https://a.example/v1",
                                "env_var": "A_KEY",
                                "free_tier_models": ["m1"],
                            },
                            "manual": {
                                "enabled": False,
                                "base_url": "https://m.example/v1",
                                "free_tier_models": ["m2"],
                            },
                            "auto_empty": {
                                "enabled": False,
                                "_auto_disabled_reason": "401 bad token",
                                "base_url": "https://e.example/v1",
                                "env_var": "E_KEY",
                            },
                        }
                    }
                )
            )
            before = cfg.read_text()
            out = tmp / "report.json"
            report = rad.run_recheck(
                router_config_path=cfg,
                output_path=out,
                keys={"A_KEY": "k"},
                probe_fn=lambda base_url, model, key, timeout: {
                    "ok": True,
                    "status": 200,
                    "reason": "",
                    "latency_ms": 12,
                },
            )
            self.assertEqual(report["recovered_candidates"], ["auto/m1"])
            self.assertEqual(report["manual_disabled_skipped"], ["manual"])
            self.assertEqual(report["skipped_no_models"], ["auto_empty"])
            self.assertEqual(cfg.read_text(), before)
            self.assertTrue(out.exists())


if __name__ == "__main__":
    unittest.main()
