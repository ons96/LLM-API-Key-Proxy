"""Tests for per-model live health filtering and title-fast speed ordering."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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
                cliproxy_models=[],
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
                cliproxy_models=[],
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

    def test_soft_and_hard_failure_classification(self):
        for reason in (
            "timeout",
            "upstream_error (HTTP 500)",
            "upstream_error (HTTP 503)",
            "rate_limited (HTTP 429)",
            "provider_unreachable",
        ):
            self.assertTrue(rc.is_soft_failure(reason), reason)
        for reason in (
            "model_gone (HTTP 404)",
            "credit_or_quota (HTTP 402)",
            "provider_auth (HTTP 401)",
            "forbidden (HTTP 403)",
            "http_400 (HTTP 400)",
            "empty_completion",
        ):
            self.assertFalse(rc.is_soft_failure(reason), reason)

    def test_probe_retries_once_on_timeout_or_5xx_only(self):
        with mock.patch.object(
            rc,
            "_probe_model_once",
            side_effect=[
                {"ok": False, "latency_ms": None, "reason": "timeout"},
                {"ok": True, "latency_ms": 40.0, "reason": ""},
            ],
        ) as fake:
            result = rc.probe_model("p", "m", "http://127.0.0.1:8000", "key")
        self.assertTrue(result["ok"])
        self.assertEqual(fake.call_count, 2)
        self.assertEqual(result["attempts"], 2)

        with mock.patch.object(
            rc,
            "_probe_model_once",
            side_effect=[
                {"ok": False, "latency_ms": 5.0, "reason": "model_gone (HTTP 404)"},
            ],
        ) as fake:
            result = rc.probe_model("p", "m", "http://127.0.0.1:8000", "key")
        self.assertFalse(result["ok"])
        self.assertEqual(fake.call_count, 1)

    def test_disabled_provider_is_not_probed_or_added(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            f = _fixtures(tmp)
            db = yaml.safe_load(f["providers_db"].read_text())
            db["providers"].append({
                "id": "g4f_nvidia",
                "enabled": True,
                "free_tier": True,
                "capabilities": ["code"],
                "free_models": [{"id": "g4f-coder", "capabilities": ["code"]}],
            })
            f["providers_db"].write_text(yaml.safe_dump(db))
            router_cfg = tmp / "router_config.yaml"
            router_cfg.write_text(yaml.safe_dump({
                "providers": {"g4f_nvidia": {"enabled": False}}
            }))
            probed = []

            def fake_probe(provider, model, url, key, timeout):
                probed.append((provider, model))
                return {"ok": True, "latency_ms": 10, "reason": ""}

            rc.regenerate(
                config_path=f["config"],
                providers_db_path=f["providers_db"],
                policy_path=f["policy"],
                coding_rankings_path=f["coding_rankings"],
                chat_rankings_path=f["chat_rankings"],
                telemetry_db=str(tmp / "missing-telemetry.db"),
                apply_changes=True,
                health_check=True,
                health_probe_fn=fake_probe,
                router_config_path=router_cfg,
                cliproxy_models=[],
            )
            self.assertFalse(any(p == "g4f_nvidia" for p, _ in probed))
            out = yaml.safe_load(f["config"].read_text())
            chain = out["virtual_models"]["coding-fast"]["fallback_chain"]
            self.assertFalse(any(e.get("provider") == "g4f_nvidia" for e in chain))

    def test_soft_failed_model_stays_at_chain_tail(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            f = _fixtures(tmp)
            doc = yaml.safe_load(f["config"].read_text())
            doc["virtual_models"]["coding-fast"]["fallback_chain"] = [
                {"provider": "provA", "model": "m-soft", "priority": 1},
                {"provider": "provA", "model": "m-live", "priority": 2},
            ]
            f["config"].write_text(yaml.safe_dump(doc))

            def fake_probe(provider, model, url, key, timeout):
                if model == "m-soft":
                    return {"ok": False, "latency_ms": 30, "reason": "upstream_error (HTTP 503)"}
                return {"ok": True, "latency_ms": 20, "reason": ""}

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
                cliproxy_models=[],
            )
            self.assertEqual(code, 0, report.get("log"))
            soft = [e for e in report["health"]["soft_failed"] if e["model"] == "m-soft"]
            self.assertTrue(soft)
            self.assertFalse(any(e["model"] == "m-soft" for e in report["health"]["excluded"]))
            out = yaml.safe_load(f["config"].read_text())
            chain = out["virtual_models"]["coding-fast"]["fallback_chain"]
            pairs = [(e["provider"], e["model"]) for e in chain]
            self.assertLess(pairs.index(("provA", "m-live")), pairs.index(("provA", "m-soft")))
            soft_entry = [e for e in chain if e["provider"] == "provA" and e["model"] == "m-soft"][0]
            self.assertTrue(soft_entry.get("last_resort"))

    def test_second_chance_recovers_flaky_model(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            f = _fixtures(tmp)
            doc = yaml.safe_load(f["config"].read_text())
            doc["virtual_models"]["coding-fast"]["fallback_chain"] = [
                {"provider": "provA", "model": "m-flaky", "priority": 1},
                {"provider": "provA", "model": "m-live", "priority": 2},
            ]
            f["config"].write_text(yaml.safe_dump(doc))
            calls = {}

            def fake_probe(provider, model, url, key, timeout):
                key_pair = (provider, model)
                calls[key_pair] = calls.get(key_pair, 0) + 1
                if model == "m-flaky" and calls[key_pair] == 1:
                    return {
                        "ok": False,
                        "latency_ms": 30,
                        "reason": "upstream_error (HTTP 503)",
                    }
                return {"ok": True, "latency_ms": 25, "reason": ""}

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
                cliproxy_models=[],
            )
            self.assertEqual(code, 0, report.get("log"))
            self.assertEqual(calls[("provA", "m-flaky")], 2)
            self.assertEqual(report["health"]["second_chance_checked"], 1)
            self.assertTrue(
                any(
                    e["model"] == "m-flaky"
                    for e in report["health"]["second_chance_recovered"]
                )
            )
            self.assertFalse(
                any(e["model"] == "m-flaky" for e in report["health"]["soft_failed"])
            )
            out = yaml.safe_load(f["config"].read_text())
            chain = out["virtual_models"]["coding-fast"]["fallback_chain"]
            entry = [e for e in chain if e["model"] == "m-flaky"][0]
            self.assertFalse(entry.get("last_resort"))

    def test_healthy_model_wins_spare_capacity_over_soft_failures(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            f = _fixtures(tmp)
            db = yaml.safe_load(f["providers_db"].read_text())
            soft_models = [
                {"id": f"soft-{i}", "capabilities": ["code"]} for i in range(35)
            ]
            db["providers"].append({
                "id": "soft-prov",
                "enabled": True,
                "free_tier": True,
                "capabilities": ["code"],
                "free_models": soft_models,
            })
            db["providers"].append({
                "id": "z-healthy",
                "enabled": True,
                "free_tier": True,
                "capabilities": ["code"],
                "free_models": [{"id": "healthy-coder", "capabilities": ["code"]}],
            })
            f["providers_db"].write_text(yaml.safe_dump(db))

            def fake_probe(provider, model, url, key, timeout):
                if provider == "soft-prov":
                    return {"ok": False, "latency_ms": 20, "reason": "upstream_error (HTTP 503)"}
                return {"ok": True, "latency_ms": 10, "reason": ""}

            rc.regenerate(
                config_path=f["config"],
                providers_db_path=f["providers_db"],
                policy_path=f["policy"],
                coding_rankings_path=f["coding_rankings"],
                chat_rankings_path=f["chat_rankings"],
                telemetry_db=str(tmp / "missing-telemetry.db"),
                apply_changes=True,
                health_check=True,
                health_probe_fn=fake_probe,
                cliproxy_models=[],
            )
            out = yaml.safe_load(f["config"].read_text())
            chain = out["virtual_models"]["coding-fast"]["fallback_chain"]
            pairs = [(e["provider"], e["model"]) for e in chain]
            self.assertIn(("z-healthy", "healthy-coder"), pairs)
            healthy_pos = pairs.index(("z-healthy", "healthy-coder"))
            soft_positions = [i for i, (p, _) in enumerate(pairs) if p == "soft-prov"]
            if soft_positions:
                self.assertLess(healthy_pos, min(soft_positions))

    def test_cliproxyapi_text_models_added_but_image_excluded(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            f = _fixtures(tmp)
            router_cfg = tmp / "router_config.yaml"
            router_cfg.write_text(yaml.safe_dump({
                "providers": {
                    "cliproxyapi": {
                        "enabled": True,
                        "base_url": "http://127.0.0.1:9/v1",
                    }
                }
            }))

            def fake_probe(provider, model, url, key, timeout):
                return {"ok": True, "latency_ms": 10, "reason": ""}

            rc.regenerate(
                config_path=f["config"],
                providers_db_path=f["providers_db"],
                policy_path=f["policy"],
                coding_rankings_path=f["coding_rankings"],
                chat_rankings_path=f["chat_rankings"],
                telemetry_db=str(tmp / "missing-telemetry.db"),
                apply_changes=True,
                health_check=True,
                health_probe_fn=fake_probe,
                router_config_path=router_cfg,
                cliproxy_models=[
                    "gemini-2.5-flash-lite",
                    "gemini-3.1-flash-image",
                    "gemini-3-flash",
                ],
            )
            out = yaml.safe_load(f["config"].read_text())
            pair_set = {
                (e["provider"], e["model"])
                for e in out["virtual_models"]["coding-fast"]["fallback_chain"]
            }
            self.assertIn(("cliproxyapi", "gemini-2.5-flash-lite"), pair_set)
            self.assertIn(("cliproxyapi", "gemini-3-flash"), pair_set)
            self.assertNotIn(("cliproxyapi", "gemini-3.1-flash-image"), pair_set)

    def test_deprecated_notice_is_model_gone(self):
        payload = (
            b'{"choices":[{"message":{"content":'
            b'"Gemini 3 Pro is no longer available. Please switch to Gemini 3.1 Pro"}}]}'
        )

        class Resp:
            status = 200

            def read(self):
                return payload

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with mock.patch.object(rc.urllib.request, "urlopen", return_value=Resp()):
            result = rc._probe_model_once(
                "cliproxyapi", "gemini-3-pro-low",
                "http://127.0.0.1:8000", "key", 20.0, "Reply OK only.", 64,
            )
        self.assertFalse(result["ok"])
        self.assertIn("model_gone", result["reason"])


if __name__ == "__main__":
    unittest.main()
