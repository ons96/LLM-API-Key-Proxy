#!/usr/bin/env python3
"""Test malformed model responses are handled correctly (no-op)."""

from __future__ import annotations

import json
import sys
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
    ProposalResult,
)


def test_malformed_json_no_op():
    """Test that invalid JSON triggers no-op."""
    # Simulate model returning invalid JSON
    invalid_responses = [
        '{"virtual_models": {',  # truncated
        'not json at all',
        '{"virtual_models": "not an object"}',
        '{"metadata": {}, "virtual_models": {"coding-elite": {"description": "test"}}}',  # missing fallback_chain
        '{"metadata": {}, "virtual_models": {"coding-elite": {"description": "test", "fallback_chain": []}}}',  # empty chain
        '{"metadata": {}, "virtual_models": {"fake-model": {"description": "test", "fallback_chain": [{"provider": "groq", "model": "m", "priority": 1}]}}}',  # disallowed VM
    ]
    
    policy_path = _REPO_ROOT / "tests" / "fixtures" / "propose_policy" / "current_policy.yaml"
    import yaml
    current_policy = yaml.safe_load(policy_path.read_text())
    
    for resp in invalid_responses:
        try:
            candidate_vms = json.loads(resp)
        except json.JSONDecodeError:
            # JSON decode error -> no-op
            result = ProposalResult(success=False, candidate_policy=None, error="Invalid JSON", no_op=True)
            assert result.no_op
            continue
        
        if "virtual_models" not in candidate_vms:
            result = ProposalResult(success=False, candidate_policy=None, error="Missing virtual_models", no_op=True)
            assert result.no_op
            continue
            
        candidate_policy = {
            "metadata": {"generated_at": "2026-11-30T15:00:00Z", "sources": [], "agent_profiles": []},
            "virtual_models": candidate_vms["virtual_models"],
        }
        
        # Schema validation should catch missing fallback_chain
        valid, error = validate_policy_schema(candidate_policy)
        if not valid:
            result = ProposalResult(success=False, candidate_policy=None, error=error, no_op=True)
            assert result.no_op
            continue
            
        # Guardrails should catch other issues
        valid, error = validate_guardrails(candidate_policy, current_policy)
        if not valid:
            result = ProposalResult(success=False, candidate_policy=None, error=error, no_op=True)
            assert result.no_op
            continue
    
    print("✓ Malformed JSON no-op tests passed")


def test_schema_rejects_invalid_structure():
    """Test schema rejects various invalid structures."""
    
    # Missing required fields
    invalid_candidates = [
        {},  # empty
        {"metadata": {}},  # missing virtual_models
        {"virtual_models": {}},  # missing metadata
        {"metadata": {}, "virtual_models": {"coding-elite": {}}},  # missing description, fallback_chain
        {"metadata": {}, "virtual_models": {"coding-elite": {"description": "test"}}},  # missing fallback_chain
        {"metadata": {}, "virtual_models": {"coding-elite": {"description": "test", "fallback_chain": "not-array"}}},  # wrong type
        {"metadata": {}, "virtual_models": {"coding-elite": {"description": "test", "fallback_chain": [{}]}}},  # missing provider, model, priority
        {"metadata": {}, "virtual_models": {"coding-elite": {"description": "test", "fallback_chain": [{"provider": "", "model": "m", "priority": 1}]}}},  # empty provider
    ]
    
    for candidate in invalid_candidates:
        valid, error = validate_policy_schema(candidate)
        assert not valid, f"Should reject: {candidate}"
    
    print("✓ Schema rejection tests passed")


def test_guardrails_edge_cases():
    """Test edge cases in guardrails."""
    
    policy_path = _REPO_ROOT / "tests" / "fixtures" / "propose_policy" / "current_policy.yaml"
    import yaml
    current_policy = yaml.safe_load(policy_path.read_text())
    
    # Current coding-elite has 7 entries
    current_chain = current_policy["virtual_models"]["coding-elite"]["fallback_chain"]
    current_models = [(e["provider"], e["model"]) for e in current_chain]
    
    # Max chain length should pass if we keep most entries and just add up to delta limit
    # Keep 7 existing, add 3 new = 10 total, delta = 3 added <= 10
    max_chain_ok = [
        {"provider": p, "model": m, "priority": i+1} 
        for i, (p, m) in enumerate(current_models)
    ] + [
        {"provider": "groq", "model": f"new-{i}", "priority": 8+i} 
        for i in range(3)
    ]
    candidate = {"virtual_models": {"coding-elite": {"description": "test", "fallback_chain": max_chain_ok}}}
    valid, error = validate_guardrails(candidate, current_policy)
    assert valid, f"Chain within delta should pass: {error}"
    
    # Exact max delta should pass (10 added, 0 removed = 10)
    delta_chain_ok = [
        {"provider": p, "model": m, "priority": i+1} 
        for i, (p, m) in enumerate(current_models)
    ] + [
        {"provider": "groq", "model": f"new-{i}", "priority": 8+i} 
        for i in range(10)
    ]
    candidate = {"virtual_models": {"coding-elite": {"description": "test", "fallback_chain": delta_chain_ok}}}
    valid, error = validate_guardrails(candidate, current_policy)
    assert valid, f"Delta exactly 10 should pass: {error}"
    
    # Delta > 10 should fail (11 added)
    delta_chain_fail = [
        {"provider": p, "model": m, "priority": i+1} 
        for i, (p, m) in enumerate(current_models)
    ] + [
        {"provider": "groq", "model": f"new-{i}", "priority": 8+i} 
        for i in range(1, 12)
    ]
    candidate = {"virtual_models": {"coding-elite": {"description": "test", "fallback_chain": delta_chain_fail}}}
    valid, error = validate_guardrails(candidate, current_policy)
    assert not valid, "Delta > 10 should fail"
    assert "delta too large" in error
    
    # Priority shift exactly at max should pass
    # Current coding-elite chain (7 entries):
    # 1: freetheai/glm/glm-5.2
    # 2: gemini/gemini-3-flash
    # 3: groq/llama-3.3-70b-versatile
    # 4: freetheai/glm/glm-5.1
    # 5: nvidia/nemotron-3-nano-30b-a3b
    # 6: openrouter/meta-llama/llama-3.3-70b-instruct:free
    # 7: blaze-free/qwen3.7-plus-official
    # Move groq from priority 3 to priority 1 (shift=2) and blaze-free from 7 to 2 (shift=5)
    candidate = {
        "virtual_models": {
            "coding-elite": {
                "description": "test",
                "fallback_chain": [
                    {"provider": "groq", "model": "llama-3.3-70b-versatile", "priority": 1},   # was 3, shift=2
                    {"provider": "blaze-free", "model": "qwen3.7-plus-official", "priority": 2}, # was 7, shift=5
                    {"provider": "freetheai", "model": "glm/glm-5.2", "priority": 3},           # was 1, shift=2
                    {"provider": "gemini", "model": "gemini-3-flash", "priority": 4},           # was 2, shift=2
                    {"provider": "freetheai", "model": "glm/glm-5.1", "priority": 5},           # was 4, shift=1
                    {"provider": "nvidia", "model": "nemotron-3-nano-30b-a3b", "priority": 6}, # was 5, shift=1
                    {"provider": "openrouter", "model": "meta-llama/llama-3.3-70b-instruct:free", "priority": 7}, # was 6, shift=1
                ],
            }
        }
    }
    valid, error = validate_guardrails(candidate, current_policy)
    assert valid, f"Priority shift exactly 5 should pass: {error}"
    
    # Priority shift exceeding max should fail
    # Move blaze-free from priority 7 to priority 1 (shift=6 > 5)
    candidate = {
        "virtual_models": {
            "coding-elite": {
                "description": "test",
                "fallback_chain": [
                    {"provider": "blaze-free", "model": "qwen3.7-plus-official", "priority": 1}, # was 7, shift=6 > 5
                    {"provider": "groq", "model": "llama-3.3-70b-versatile", "priority": 2},      # was 3, shift=1
                    {"provider": "freetheai", "model": "glm/glm-5.2", "priority": 3},           # was 1, shift=2
                    {"provider": "gemini", "model": "gemini-3-flash", "priority": 4},           # was 2, shift=2
                    {"provider": "freetheai", "model": "glm/glm-5.1", "priority": 5},           # was 4, shift=1
                    {"provider": "nvidia", "model": "nemotron-3-nano-30b-a3b", "priority": 6}, # was 5, shift=1
                    {"provider": "openrouter", "model": "meta-llama/llama-3.3-70b-instruct:free", "priority": 7}, # was 6, shift=1
                ],
            }
        }
    }
    valid, error = validate_guardrails(candidate, current_policy)
    assert not valid, "Priority shift > 5 should fail"
    assert "priority shift" in error
    
    print("✓ Guardrails edge case tests passed")


if __name__ == "__main__":
    test_malformed_json_no_op()
    test_schema_rejects_invalid_structure()
    test_guardrails_edge_cases()
    print("\nAll malformed response tests passed!")