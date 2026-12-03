#!/usr/bin/env python3
"""Tests for scripts/propose_policy.py"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "scripts"))

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "propose_policy",
    _REPO_ROOT / "scripts" / "propose_policy.py",
)
assert _spec is not None and _spec.loader is not None
propose_policy = importlib.util.module_from_spec(_spec)
sys.modules["propose_policy"] = propose_policy
_spec.loader.exec_module(propose_policy)

from propose_policy import (
    POLICY_SCHEMA,
    ALLOWED_VIRTUAL_MODELS,
    ALLOWED_PROVIDERS,
    MAX_CHAIN_LENGTH,
    MAX_CHAIN_DELTA,
    MAX_PRIORITY_SHIFT,
    validate_policy_schema,
    validate_guardrails,
    ProposalContext,
)


class TestSchemaValidation(unittest.TestCase):
    def setUp(self):
        self.current_policy = {
            "metadata": {
                "generated_at": "2026-11-30T15:00:00Z",
                "sources": ["telemetry"],
                "agent_profiles": ["oracle", "explore"],
            },
            "virtual_models": {
                "coding-elite": {
                    "description": "Best coding models",
                    "fallback_chain": [
                        {"provider": "groq", "model": "llama-3.3-70b-versatile", "priority": 1},
                        {"provider": "gemini", "model": "gemini-2.5-flash", "priority": 2},
                        {"provider": "cerebras", "model": "llama-3.3-70b", "priority": 3},
                    ],
                    "settings": {"timeout_ms": 180000, "retry_on_rate_limit": True},
                },
                "chat-fast": {
                    "description": "Fast chat models",
                    "fallback_chain": [
                        {"provider": "groq", "model": "llama-3.1-8b-instant", "priority": 1},
                        {"provider": "gemini", "model": "gemini-2.5-flash", "priority": 2},
                    ],
                    "settings": {"timeout_ms": 15000, "retry_on_rate_limit": True},
                },
            },
        }

    def test_valid_policy_passes_schema(self):
        """A well-formed policy should pass schema validation."""
        candidate = {
            "metadata": {
                "generated_at": "2026-11-30T15:00:00Z",
                "sources": ["telemetry", "proposer"],
                "agent_profiles": ["oracle", "explore"],
            },
            "virtual_models": {
                "coding-elite": {
                    "description": "Best coding models",
                    "fallback_chain": [
                        {"provider": "gemini", "model": "gemini-2.5-flash", "priority": 1},
                        {"provider": "groq", "model": "llama-3.3-70b-versatile", "priority": 2},
                        {"provider": "cerebras", "model": "llama-3.3-70b", "priority": 3},
                    ],
                    "settings": {"timeout_ms": 180000, "retry_on_rate_limit": True},
                },
            },
        }
        valid, error = validate_policy_schema(candidate)
        self.assertTrue(valid, f"Expected valid, got: {error}")

    def test_invalid_policy_fails_schema(self):
        """Policy with missing required fields should fail."""
        candidate = {
            "metadata": {},
            "virtual_models": {
                "coding-elite": {
                    "fallback_chain": []  # missing description
                }
            },
        }
        valid, error = validate_policy_schema(candidate)
        self.assertFalse(valid)
        self.assertIn("description", error)

    def test_extra_keys_rejected(self):
        """Additional properties not in schema should be rejected."""
        candidate = {
            "metadata": {},
            "virtual_models": {
                "coding-elite": {
                    "description": "test",
                    "fallback_chain": [
                        {"provider": "groq", "model": "llama", "priority": 1}
                    ],
                    "extra_field": "not allowed",  # additional property
                }
            },
            "extra_top_level": "not allowed",
        }
        valid, error = validate_policy_schema(candidate)
        self.assertFalse(valid)
        self.assertIn("Additional properties are not allowed", error)


class TestGuardrails(unittest.TestCase):
    def setUp(self):
        self.current_policy = {
            "virtual_models": {
                "coding-elite": {
                    "description": "Best coding models",
                    "fallback_chain": [
                        {"provider": "groq", "model": "llama-3.3-70b-versatile", "priority": 1},
                        {"provider": "gemini", "model": "gemini-2.5-flash", "priority": 2},
                        {"provider": "cerebras", "model": "llama-3.3-70b", "priority": 3},
                    ],
                },
                "chat-fast": {
                    "description": "Fast chat models",
                    "fallback_chain": [
                        {"provider": "groq", "model": "llama-3.1-8b-instant", "priority": 1},
                        {"provider": "gemini", "model": "gemini-2.5-flash", "priority": 2},
                    ],
                },
            }
        }

    def test_valid_reorder_passes(self):
        """Simple reorder within same entries should pass."""
        candidate = {
            "virtual_models": {
                "coding-elite": {
                    "description": "Best coding models",
                    "fallback_chain": [
                        {"provider": "gemini", "model": "gemini-2.5-flash", "priority": 1},
                        {"provider": "groq", "model": "llama-3.3-70b-versatile", "priority": 2},
                        {"provider": "cerebras", "model": "llama-3.3-70b", "priority": 3},
                    ],
                },
            }
        }
        valid, error = validate_guardrails(candidate, self.current_policy)
        self.assertTrue(valid, f"Expected valid, got: {error}")

    def test_disallowed_virtual_model_rejected(self):
        """Virtual model not in allow-list should be rejected."""
        candidate = {
            "virtual_models": {
                "coding-elite": {"description": "test", "fallback_chain": []},
                "new-model": {"description": "test", "fallback_chain": []},
            }
        }
        valid, error = validate_guardrails(candidate, self.current_policy)
        self.assertFalse(valid)
        self.assertIn("not in allow-list", error)

    def test_new_virtual_model_rejected(self):
        """Virtual model not in current policy should be rejected."""
        candidate = {
            "virtual_models": {
                "coding-elite": {"description": "test", "fallback_chain": []},
                "chat-smart": {"description": "test", "fallback_chain": []},  # not in current
            }
        }
        valid, error = validate_guardrails(candidate, self.current_policy)
        self.assertFalse(valid)
        self.assertIn("not present in current policy", error)

    def test_disallowed_provider_rejected(self):
        """Provider not in allow-list should be rejected."""
        candidate = {
            "virtual_models": {
                "coding-elite": {
                    "description": "test",
                    "fallback_chain": [
                        {"provider": "disallowed-provider", "model": "some-model", "priority": 1}
                    ],
                }
            }
        }
        valid, error = validate_guardrails(candidate, self.current_policy)
        self.assertFalse(valid)
        self.assertIn("not in allow-list", error)

    def test_chain_length_cap(self):
        """Chain exceeding MAX_CHAIN_LENGTH should be rejected."""
        long_chain = [
            {"provider": "groq", "model": f"model-{i}", "priority": i}
            for i in range(1, MAX_CHAIN_LENGTH + 2)
        ]
        candidate = {
            "virtual_models": {
                "coding-elite": {
                    "description": "test",
                    "fallback_chain": long_chain,
                }
            }
        }
        valid, error = validate_guardrails(candidate, self.current_policy)
        self.assertFalse(valid)
        self.assertIn("exceeds max", error)

    def test_chain_delta_cap(self):
        """Too many added/removed entries should be rejected."""
        # Add MAX_CHAIN_DELTA + 1 new entries
        new_entries = [
            {"provider": "groq", "model": f"new-model-{i}", "priority": i}
            for i in range(1, MAX_CHAIN_DELTA + 2)
        ]
        candidate = {
            "virtual_models": {
                "coding-elite": {
                    "description": "test",
                    "fallback_chain": new_entries,
                }
            }
        }
        valid, error = validate_guardrails(candidate, self.current_policy)
        self.assertFalse(valid)
        self.assertIn("delta too large", error)

    def test_priority_shift_cap(self):
        """Priority shift exceeding MAX_PRIORITY_SHIFT should be rejected."""
        candidate = {
            "virtual_models": {
                "coding-elite": {
                    "description": "test",
                    "fallback_chain": [
                        {"provider": "groq", "model": "llama-3.3-70b-versatile", "priority": 10},  # was 1
                        {"provider": "gemini", "model": "gemini-2.5-flash", "priority": 2},
                        {"provider": "cerebras", "model": "llama-3.3-70b", "priority": 3},
                    ],
                }
            }
        }
        valid, error = validate_guardrails(candidate, self.current_policy)
        self.assertFalse(valid)
        self.assertIn("priority shift", error)

    def test_empty_chain_rejected(self):
        """Empty fallback_chain should be rejected."""
        candidate = {
            "virtual_models": {
                "coding-elite": {
                    "description": "test",
                    "fallback_chain": [],
                }
            }
        }
        valid, error = validate_guardrails(candidate, self.current_policy)
        self.assertFalse(valid)
        self.assertIn("cannot be empty", error)

    def test_non_contiguous_priorities_rejected(self):
        """Non-contiguous priorities should be rejected."""
        candidate = {
            "virtual_models": {
                "coding-elite": {
                    "description": "test",
                    "fallback_chain": [
                        {"provider": "groq", "model": "llama-3.3-70b-versatile", "priority": 1},
                        {"provider": "gemini", "model": "gemini-2.5-flash", "priority": 3},  # gap
                    ],
                }
            }
        }
        valid, error = validate_guardrails(candidate, self.current_policy)
        self.assertFalse(valid)
        self.assertIn("contiguous", error)

    def test_remove_entry_within_delta(self):
        """Removing an entry within delta should pass."""
        candidate = {
            "virtual_models": {
                "coding-elite": {
                    "description": "test",
                    "fallback_chain": [
                        {"provider": "groq", "model": "llama-3.3-70b-versatile", "priority": 1},
                        {"provider": "cerebras", "model": "llama-3.3-70b", "priority": 2},  # gemini removed
                    ],
                }
            }
        }
        valid, error = validate_guardrails(candidate, self.current_policy)
        self.assertTrue(valid, f"Expected valid, got: {error}")

    def test_settings_preserved(self):
        """Settings object should be allowed."""
        candidate = {
            "virtual_models": {
                "coding-elite": {
                    "description": "test",
                    "fallback_chain": [
                        {"provider": "groq", "model": "llama-3.3-70b-versatile", "priority": 1},
                        {"provider": "gemini", "model": "gemini-2.5-flash", "priority": 2},
                        {"provider": "cerebras", "model": "llama-3.3-70b", "priority": 3},
                    ],
                    "settings": {"timeout_ms": 200000, "retry_on_rate_limit": False, "auto_continue_on_truncate": True},
                }
            }
        }
        valid, error = validate_guardrails(candidate, self.current_policy)
        self.assertTrue(valid, f"Expected valid, got: {error}")


class TestPromptBuilding(unittest.TestCase):
    def test_summarize_scorecard(self):
        scorecard = {
            "providers": {
                "groq/model1": {"success_rate": 0.99, "avg_latency_ms": 100, "avg_tps": 200, "total_calls": 1000},
                "gemini/model2": {"success_rate": 0.95, "avg_latency_ms": 200, "avg_tps": 150, "total_calls": 500},
            },
            "provider_health": {
                "groq/model1": {"is_healthy": True, "failure_rate": 0.01, "consecutive_failures": 0},
                "gemini/model2": {"is_healthy": False, "failure_rate": 0.05, "consecutive_failures": 2},
            },
            "rate_limits": {
                "gemini/model2": {"limit_type": "TPM", "retry_after_ms": 60000},
            },
        }
        summary = propose_policy.summarize_scorecard(scorecard)
        self.assertIn("TOP PERFORMERS", summary)
        self.assertIn("BOTTOM PERFORMERS", summary)
        self.assertIn("UNHEALTHY PROVIDERS", summary)
        self.assertIn("ACTIVE RATE LIMITS", summary)
        self.assertIn("groq/model1", summary)
        self.assertIn("gemini/model2", summary)

    def test_summarize_policy(self):
        policy = {
            "virtual_models": {
                "coding-elite": {
                    "fallback_chain": [
                        {"provider": "groq", "model": "m1", "priority": 1},
                        {"provider": "gemini", "model": "m2", "priority": 2},
                        {"provider": "cerebras", "model": "m3", "priority": 3},
                        {"provider": "nvidia", "model": "m4", "priority": 4},
                    ]
                }
            }
        }
        summary = propose_policy.summarize_policy(policy)
        self.assertIn("coding-elite", summary)
        self.assertIn("4 entries", summary)
        self.assertIn("groq/m1", summary)
        self.assertIn("... and 1 more", summary)


class TestAllowLists(unittest.TestCase):
    def test_allowed_virtual_models_not_empty(self):
        self.assertGreater(len(ALLOWED_VIRTUAL_MODELS), 0)
        self.assertIn("coding-elite", ALLOWED_VIRTUAL_MODELS)
        self.assertIn("chat-fast", ALLOWED_VIRTUAL_MODELS)
        self.assertIn("auto", ALLOWED_VIRTUAL_MODELS)

    def test_allowed_providers_not_empty(self):
        self.assertGreater(len(ALLOWED_PROVIDERS), 0)
        self.assertIn("groq", ALLOWED_PROVIDERS)
        self.assertIn("gemini", ALLOWED_PROVIDERS)
        self.assertIn("cerebras", ALLOWED_PROVIDERS)
        self.assertIn("freetheai", ALLOWED_PROVIDERS)


if __name__ == "__main__":
    unittest.main()