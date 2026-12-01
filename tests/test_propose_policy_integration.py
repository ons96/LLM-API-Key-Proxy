#!/usr/bin/env python3
"""Integration test for propose_policy.py with mocked model response."""

from __future__ import annotations

import json
import sys
import tempfile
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
    validate_policy_schema,
    validate_guardrails,
    ProposalContext,
    propose_policy,
    build_prompt,
)


def test_full_validation_flow():
    """Test the full validation flow with a valid candidate."""
    
    # Load fixtures
    scorecard_path = _REPO_ROOT / "tests" / "fixtures" / "propose_policy" / "scorecard.json"
    policy_path = _REPO_ROOT / "tests" / "fixtures" / "propose_policy" / "current_policy.yaml"
    rules_path = _REPO_ROOT / "tests" / "fixtures" / "propose_policy" / "rule_digest.txt"
    
    import yaml
    scorecard = json.loads(scorecard_path.read_text())
    current_policy = yaml.safe_load(policy_path.read_text())
    rule_digest = rules_path.read_text().strip()
    
    # Build a valid candidate (reordered coding-elite chain based on scorecard)
    candidate_vms = {
        "virtual_models": {
            "coding-elite": {
                "description": "Best to worst agentic coding performance",
                "fallback_chain": [
                    {"provider": "groq", "model": "llama-3.3-70b-versatile", "priority": 1},  # moved up (98% success)
                    {"provider": "gemini", "model": "gemini-2.5-flash", "priority": 2},  # added (98% success)
                    {"provider": "cerebras", "model": "llama-3.3-70b", "priority": 3},  # added (95% success)
                    {"provider": "groq", "model": "llama-3.1-8b-instant", "priority": 4},  # not in original but allowed
                    {"provider": "nvidia", "model": "nemotron-3-nano-30b-a3b", "priority": 5},  # kept (90% success)
                    {"provider": "openrouter", "model": "meta-llama/llama-3.3-70b-instruct:free", "priority": 6},  # kept (90% success)
                    {"provider": "freetheai", "model": "glm/glm-5.1", "priority": 7},  # kept but demoted (85% success)
                    # freetheai/glm/glm-5.2 removed due to rate limit and low success (85%)
                    # blaze-free/qwen3.7-plus-official removed due to low success (75%)
                ],
                "settings": {"timeout_ms": 180000, "retry_on_rate_limit": True, "auto_continue_on_truncate": True},
            },
            "coding-fast": {
                "description": "Fastest coding models",
                "fallback_chain": [
                    {"provider": "gemini", "model": "gemini-2.5-flash", "priority": 1},
                    {"provider": "groq", "model": "llama-3.1-8b-instant", "priority": 2},
                    {"provider": "groq", "model": "llama-3.3-70b-versatile", "priority": 3},
                    {"provider": "cerebras", "model": "llama-3.3-70b", "priority": 4},
                    {"provider": "nvidia", "model": "nemotron-3-nano-30b-a3b", "priority": 5},
                ],
                "settings": {"timeout_ms": 120000, "retry_on_rate_limit": True},
            },
            "chat-elite": {
                "description": "Most intelligent chat models",
                "fallback_chain": [
                    {"provider": "gemini", "model": "gemini-2.5-flash", "priority": 1},
                    {"provider": "gemini", "model": "gemini-3-flash", "priority": 2},
                    {"provider": "groq", "model": "llama-3.3-70b-versatile", "priority": 3},
                    {"provider": "cerebras", "model": "llama-3.3-70b", "priority": 4},
                ],
                "settings": {"timeout_ms": 180000, "retry_on_rate_limit": True},
            },
            "chat-fast": {
                "description": "Fastest chat models",
                "fallback_chain": [
                    {"provider": "groq", "model": "llama-3.1-8b-instant", "priority": 1},
                    {"provider": "gemini", "model": "gemini-2.5-flash", "priority": 2},
                    {"provider": "cerebras", "model": "llama-3.3-70b", "priority": 3},
                ],
                "settings": {"timeout_ms": 15000, "retry_on_rate_limit": True},
            },
            "auto": {
                "description": "Semantic auto-router default fallback",
                "fallback_chain": [
                    {"provider": "groq", "model": "llama-3.1-8b-instant", "priority": 1},
                    {"provider": "gemini", "model": "gemini-2.5-flash", "priority": 2},
                    {"provider": "cerebras", "model": "llama-3.3-70b", "priority": 3},
                ],
                "settings": {"timeout_ms": 180000, "retry_on_rate_limit": True, "auto_route": True},
            },
        }
    }
    
    candidate_policy = {
        "metadata": {
            "generated_at": "2026-11-30T15:00:00Z",
            "sources": ["telemetry", "proposer"],
            "agent_profiles": current_policy["metadata"]["agent_profiles"],
        },
        "virtual_models": candidate_vms["virtual_models"],
    }
    
    # Validate schema
    valid, error = validate_policy_schema(candidate_policy)
    assert valid, f"Schema validation failed: {error}"
    
    # Validate guardrails
    valid, error = validate_guardrails(candidate_policy, current_policy)
    assert valid, f"Guardrails validation failed: {error}"
    
    print("✓ Full validation flow passed")


def test_invalid_candidate_rejected():
    """Test that invalid candidates are properly rejected."""
    
    policy_path = _REPO_ROOT / "tests" / "fixtures" / "propose_policy" / "current_policy.yaml"
    import yaml
    current_policy = yaml.safe_load(policy_path.read_text())
    
    # Test 1: Chain too long
    long_chain = [{"provider": "groq", "model": f"m{i}", "priority": i} for i in range(1, 65)]
    candidate = {
        "virtual_models": {
            "coding-elite": {"description": "test", "fallback_chain": long_chain}
        }
    }
    valid, error = validate_guardrails(candidate, current_policy)
    assert not valid, "Should reject chain > 60"
    assert "exceeds max" in error
    
    # Test 2: Disallowed provider
    candidate = {
        "virtual_models": {
            "coding-elite": {
                "description": "test",
                "fallback_chain": [{"provider": "evil-corp", "model": "model", "priority": 1}]
            }
        }
    }
    valid, error = validate_guardrails(candidate, current_policy)
    assert not valid, "Should reject disallowed provider"
    assert "not in allow-list" in error
    
    # Test 3: Priority gap
    candidate = {
        "virtual_models": {
            "coding-elite": {
                "description": "test",
                "fallback_chain": [
                    {"provider": "groq", "model": "m1", "priority": 1},
                    {"provider": "gemini", "model": "m2", "priority": 3},  # gap
                ]
            }
        }
    }
    valid, error = validate_guardrails(candidate, current_policy)
    assert not valid, "Should reject non-contiguous priorities"
    assert "contiguous" in error
    
    # Test 4: Disallowed virtual model
    candidate = {
        "virtual_models": {
            "coding-elite": {"description": "test", "fallback_chain": []},
            "fake-model": {"description": "test", "fallback_chain": []}
        }
    }
    valid, error = validate_guardrails(candidate, current_policy)
    assert not valid, "Should reject disallowed virtual model"
    assert "not in allow-list" in error
    
    # Test 5: New virtual model not in current
    candidate = {
        "virtual_models": {
            "coding-elite": {"description": "test", "fallback_chain": []},
            "chat-smart": {"description": "test", "fallback_chain": []}  # not in current fixture
        }
    }
    valid, error = validate_guardrails(candidate, current_policy)
    assert not valid, "Should reject new virtual model"
    assert "not present in current policy" in error
    
    print("✓ Invalid candidate rejection tests passed")


def test_prompt_building():
    """Test prompt building with fixtures."""
    
    scorecard_path = _REPO_ROOT / "tests" / "fixtures" / "propose_policy" / "scorecard.json"
    policy_path = _REPO_ROOT / "tests" / "fixtures" / "propose_policy" / "current_policy.yaml"
    rules_path = _REPO_ROOT / "tests" / "fixtures" / "propose_policy" / "rule_digest.txt"
    
    import yaml
    scorecard = json.loads(scorecard_path.read_text())
    current_policy = yaml.safe_load(policy_path.read_text())
    rule_digest = rules_path.read_text().strip()
    
    context = ProposalContext(
        scorecard=scorecard,
        current_policy=current_policy,
        rule_digest=rule_digest,
    )
    
    prompt = build_prompt(context)
    
    # Verify prompt contains key elements
    assert "CURRENT POLICY SUMMARY" in prompt
    assert "TELEMETRY SCORECARD" in prompt
    assert "RULE DIGEST" in prompt
    assert "coding-elite" in prompt
    assert "groq/llama-3.3-70b-versatile" in prompt
    assert "TOP PERFORMERS" in prompt
    assert "BOTTOM PERFORMERS" in prompt
    assert "UNHEALTHY PROVIDERS" in prompt
    assert "ACTIVE RATE LIMITS" in prompt
    assert "OUTPUT FORMAT" in prompt
    assert "virtual_models" in prompt
    
    print("✓ Prompt building test passed")


if __name__ == "__main__":
    test_full_validation_flow()
    test_invalid_candidate_rejected()
    test_prompt_building()
    print("\nAll integration tests passed!")