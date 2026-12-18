"""Tests for per-model live health filtering and title-fast speed ordering."""

import sys
import tempfile
import unittest
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import regenerate_chains as rc  # noqa: E402
from test_regenerate_chains import _fixtures  # noqa: E402


class HealthFilterTest(unittest.TestCase):
    def test_classify_credit_vs_model_errors(self):
        self.assertEqual(
            rc.classify_health_failure(403, "This key has $0.000020 left and this request needs $0.000120."),
            "credit_or_quota",
        )
        self.assertEqual(
            rc.classify_health_failure(403, "No permission to access group Rice"),
            "forbidden",
        )
        self.assertEqual(
            rc.classify_health_failure(410, "The model 'nvidia/x' is gone"),
            "model_gone",
        )
        self.assertEqual(
            rc.classify_health_failure(401, "invalid API key"),
            "provider_auth",
        )

    def test_only_failing_model_is_removed_and_title_fast_is_ordered_fastest_first(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            f = _fixtures(tmp)
            doc = yaml.safe_load(f["config"].read_text())
            doc["virtual_models"]["coding-fast"]["fallback_chain"] = [
                {"provider": "provA", "model": "m-dead", "priority": 1, "reasoning_effort": "None"},
                {"provider": "provA", "model": "m-live", "priority": 2, "reasoning_effort": "None"},
            ]
            doc["virtual_models"]["title-fast"] = {
                "description": "titles",
                "fallback_chain": [
                    {"provider": "provB", "model": "slow", "priority": 1},
                    {"provider": "provB", "model": "fast", "priority": 2},
                ],
                "settings": {"preserve_order": True},
            }
            f["config"].write_text(yaml.safe_dump(doc))

            def fake_probe(provider, model, url, key, timeout):
                if model == "m-dead":
                    return {"ok": False, "latency_ms": 5, "reason": "credit_or_quota (HTTP 403)"}
                if model == "fast":
                    return {"ok": True, "latency_ms": 5, "reason": ""}
                if model == "slow":
                    return {"ok": True, "latency_ms": 400, "reason": ""}
                return {"ok": True, "latency_ms": 100, "reason": ""}

            code, report = rc.regenerate(
                config_path=f["config"],
                providers_db_path=f["providers_db"],
                policy_path=f["policy"],
                coding_rankings_path=f["coding_rankings"],
                chat_rankings_path=f["chat_rankings"],
                telemetry_db=str(tmp / "missing-telemetry.db"),
                apply_changes=True,
                health_check=True,
                health_probe_fn=fake_probe,
            )
            self.assertEqual(code, 0, report.get("log"))
            out = yaml.safe_load(f["config"].read_text())
            chain = out["virtual_models"]["coding-fast"]["fallback_chain"]
            pairs = [(e["provider"], e["model"]) for e in chain]
            self.assertNotIn(("provA", "m-dead"), pairs)
            self.assertIn(("provA", "m-live"), pairs)
            excluded = report["health"]["excluded"]
            self.assertTrue(any(e["model"] == "m-dead" for e in excluded))

            title_chain = out["virtual_models"]["title-fast"]["fallback_chain"]
            title_models = [e["model"] for e in title_chain]
            self.assertIn("fast", title_models)
            self.assertIn("slow", title_models)
            self.assertLess(title_models.index("fast"), title_models.index("slow"))

    def test_health_check_skips_filter_when_gateway_unavailable(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            f = _fixtures(tmp)
            before = f["config"].read_text()

            def fake_probe(provider, model, url, key, timeout):
                return {"ok": False, "latency_ms": None, "reason": "gateway_unreachable", "gateway_unreachable": True}

            code, report = rc.regenerate(
                config_path=f["config"],
                providers_db_path=f["providers_db"],
                policy_path=f["policy"],
                coding_rankings_path=f["coding_rankings"],
                chat_rankings_path=f["chat_rankings"],
                telemetry_db=str(tmp / "missing-telemetry.db"),
                apply_changes=True,
                health_check=True,
                health_probe_fn=fake_probe,
            )
            self.assertEqual(code, 3)
            self.assertFalse(report["health"]["available"])
            self.assertEqual(report["health"]["excluded"], [])
            self.assertFalse(report["wrote"])
            self.assertEqual(before, f["config"].read_text())

    def test_title_fast_sort_puts_reasoning_models_last(self):
        results = {
            ("p", "reason"): {"latency_ms": 1, "reasoning": True},
            ("p", "plain"): {"latency_ms": 100, "reasoning": False},
        }
        entries = [
            {"provider": "p", "model": "reason"},
            {"provider": "p", "model": "plain"},
        ]
        ordered = sorted(
            entries,
            key=lambda e: rc._title_fast_sort_key(e, results, {}),
        )
        self.assertEqual(ordered[0]["model"], "plain")
        self.assertEqual(ordered[1]["model"], "reason")


if __name__ == "__main__":
    unittest.main()
