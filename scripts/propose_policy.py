#!/usr/bin/env python3
"""
Free-LLM config proposer with strict JSON schema.

Turns a telemetry scorecard into a candidate routing_policy.yaml using a free
cloud model (Groq / Google AI Studio / OpenRouter free), constrained to a valid
schema.

Deterministic guardrails:
- Allow-listed keys only
- Bounded deltas from the current policy
- Hard cap on chain length

Model output failing schema -> keep current policy and exit 0 (no-op).
Fail-soft: proposer outage must not fail the loop or mutate config.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Allow running as script from repo root
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

try:
    import httpx
except ImportError:
    httpx = None  # type: ignore

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore

try:
    import jsonschema
except ImportError:
    jsonschema = None  # type: ignore

logger = logging.getLogger("propose_policy")


# =============================================================================
# JSON Schema for routing policy (subset of virtual_models.yaml)
# =============================================================================

POLICY_SCHEMA: Dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["virtual_models"],
    "additionalProperties": False,
    "properties": {
        "metadata": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "generated_at": {"type": "string", "format": "date-time"},
                "sources": {"type": "array", "items": {"type": "string"}},
                "agent_profiles": {"type": "array", "items": {"type": "string"}},
            },
        },
        "virtual_models": {
            "type": "object",
            "minProperties": 1,
            "patternProperties": {
                "^[a-z0-9-]+$": {
                    "type": "object",
                    "required": ["description", "fallback_chain"],
                    "additionalProperties": False,
                    "properties": {
                        "description": {"type": "string"},
                        "fallback_chain": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 60,
                            "items": {
                                "type": "object",
                                "required": ["provider", "model", "priority"],
                                "additionalProperties": False,
                                "properties": {
                                    "provider": {"type": "string", "minLength": 1},
                                    "model": {"type": "string", "minLength": 1},
                                    "priority": {"type": "integer", "minimum": 1},
                                },
                            },
                        },
                        "settings": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "timeout_ms": {"type": "integer", "minimum": 1000, "maximum": 600000},
                                "retry_on_rate_limit": {"type": "boolean"},
                                "auto_continue_on_truncate": {"type": "boolean"},
                                "auto_route": {"type": "boolean"},
                                "default_max_tokens": {"type": "integer", "minimum": 1, "maximum": 100000},
                            },
                        },
                    },
                }
            },
            "additionalProperties": False,
        },
    },
}

# Allow-listed virtual model IDs (from current virtual_models.yaml)
ALLOWED_VIRTUAL_MODELS = frozenset([
    "coding-free",
    "glm5-elite",
    "coding-elite",
    "coding-smart",
    "coding-fast",
    "title-fast",
    "chat-elite",
    "chat-smart",
    "chat-fast",
    "auto",
    "chat-rp",
    "agent-oracle",
    "agent-explore",
    "agent-librarian",
    "agent-build",
    "agent-metis",
    "agent-momus",
    "safe-coding",
])

# Allow-listed providers (from router_config.yaml + known free providers)
ALLOWED_PROVIDERS = frozenset([
    "groq",
    "gemini",
    "cerebras",
    "nvidia",
    "mistral",
    "openrouter",
    "freetheai",
    "blaze-free",
    "futureppo",
    "tokenrouter",
    "pooled",
    "kilo",
    "kilocode",
    "iamhc",
    "koyeb-new",
    "zenllm-free",
    "antigravity",
    "supacoder",
    "cliproxyapi",
    "aihubmix",
    "larprouter",
    "crowllm",
    "privaite",
    "g4f_gemini",
    "g4f_groq",
    "g4f_nvidia",
    "g4f_ollama",
    "g4f_pollinations",
])

# Maximum chain length per virtual model
MAX_CHAIN_LENGTH = 60

# Maximum delta: max number of entries that can be added/removed/reordered per chain
MAX_CHAIN_DELTA = 10

# Maximum priority shift per entry
MAX_PRIORITY_SHIFT = 5


# =============================================================================
# Data classes
# =============================================================================

@dataclass
class ProposalContext:
    scorecard: Dict[str, Any]
    current_policy: Dict[str, Any]
    rule_digest: str


@dataclass
class ProposalResult:
    success: bool
    candidate_policy: Optional[Dict[str, Any]]
    error: Optional[str]
    no_op: bool = False


# =============================================================================
# Schema validation
# =============================================================================

def validate_policy_schema(policy: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """Validate policy against JSON schema. Returns (is_valid, error_message)."""
    if jsonschema is None:
        return False, "jsonschema not available"
    try:
        jsonschema.validate(instance=policy, schema=POLICY_SCHEMA)
        return True, None
    except jsonschema.ValidationError as e:
        return False, f"Schema validation failed: {e.message} at {' -> '.join(str(p) for p in e.path)}"
    except Exception as e:
        return False, f"Validation error: {e}"


def validate_guardrails(
    candidate: Dict[str, Any],
    current: Dict[str, Any]
) -> Tuple[bool, Optional[str]]:
    """Apply deterministic guardrails. Returns (passes, error_message)."""
    
    # 1. Allow-listed virtual models only
    current_vms = current.get("virtual_models", {})
    candidate_vms = candidate.get("virtual_models", {})
    
    for vm_id in candidate_vms:
        if vm_id not in ALLOWED_VIRTUAL_MODELS:
            return False, f"Virtual model '{vm_id}' not in allow-list"
        if vm_id not in current_vms:
            return False, f"Virtual model '{vm_id}' not present in current policy (no new models allowed)"
    
    # 2. Check each virtual model's chain
    for vm_id, vm_cfg in candidate_vms.items():
        current_vm = current_vms.get(vm_id, {})
        current_chain = current_vm.get("fallback_chain", [])
        candidate_chain = vm_cfg.get("fallback_chain", [])
        
        # Hard cap on chain length
        if len(candidate_chain) > MAX_CHAIN_LENGTH:
            return False, f"{vm_id}: chain length {len(candidate_chain)} exceeds max {MAX_CHAIN_LENGTH}"
        
        # Allow-listed providers only
        for entry in candidate_chain:
            provider = entry.get("provider", "").lower()
            if provider not in ALLOWED_PROVIDERS:
                return False, f"{vm_id}: provider '{provider}' not in allow-list"
        
        # Bounded delta from current policy
        current_keys = {(e["provider"].lower(), e["model"]) for e in current_chain}
        candidate_keys = {(e["provider"].lower(), e["model"]) for e in candidate_chain}
        
        added = candidate_keys - current_keys
        removed = current_keys - candidate_keys
        
        if len(added) + len(removed) > MAX_CHAIN_DELTA:
            return False, (
                f"{vm_id}: chain delta too large (added={len(added)}, removed={len(removed)}, "
                f"max={MAX_CHAIN_DELTA})"
            )
        
        # Priority shift check
        current_priority = {f"{e['provider'].lower()}/{e['model']}": e["priority"] for e in current_chain}
        for entry in candidate_chain:
            key = f"{entry['provider'].lower()}/{entry['model']}"
            if key in current_priority:
                shift = abs(entry["priority"] - current_priority[key])
                if shift > MAX_PRIORITY_SHIFT:
                    return False, (
                        f"{vm_id}: entry {key} priority shift {shift} exceeds max {MAX_PRIORITY_SHIFT}"
                    )
        
        # Must have at least one entry
        if not candidate_chain:
            return False, f"{vm_id}: fallback_chain cannot be empty"
        
        # Priorities must be 1..N contiguous
        priorities = sorted(e["priority"] for e in candidate_chain)
        expected = list(range(1, len(candidate_chain) + 1))
        if priorities != expected:
            return False, f"{vm_id}: priorities must be contiguous 1..N, got {priorities}"
    
    return True, None


# =============================================================================
# Free-tier model client
# =============================================================================

class FreeModelClient:
    """Client for free-tier LLM providers (Groq, OpenRouter, Gemini)."""
    
    def __init__(self):
        if httpx is None:
            raise RuntimeError("httpx not available")
        self.client = httpx.AsyncClient(timeout=60.0)
        self._provider_order = [
            ("groq", os.getenv("GROQ_API_KEY"), "https://api.groq.com/openai/v1/chat/completions"),
            ("openrouter", os.getenv("OPENROUTER_API_KEY"), "https://openrouter.ai/api/v1/chat/completions"),
            ("gemini", os.getenv("GEMINI_API_KEY"), "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"),
        ]
    
    async def __aenter__(self):
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.client.aclose()
    
    def _get_model_for_provider(self, provider: str) -> str:
        """Get the model name for a given provider."""
        models = {
            "groq": "llama-3.3-70b-versatile",
            "openrouter": "meta-llama/llama-3.3-70b-instruct:free",
            "gemini": "gemini-2.5-flash",
        }
        return models.get(provider, "llama-3.3-70b-versatile")
    
    async def complete(self, prompt: str) -> Optional[str]:
        """Try each provider in order until one succeeds."""
        for provider, api_key, endpoint in self._provider_order:
            if not api_key:
                logger.debug("Skipping %s: no API key", provider)
                continue
            
            try:
                if provider == "gemini":
                    response = await self._complete_gemini(prompt, api_key, endpoint)
                else:
                    response = await self._complete_openai_compatible(prompt, api_key, endpoint, provider)
                
                if response:
                    logger.info("Successfully got response from %s", provider)
                    return response
                    
            except Exception as e:
                logger.warning("Provider %s failed: %s", provider, e)
                continue
        
        logger.error("All free-tier providers failed")
        return None
    
    async def _complete_openai_compatible(
        self, prompt: str, api_key: str, endpoint: str, provider: str
    ) -> Optional[str]:
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        model = self._get_model_for_provider(provider)
        
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a routing policy optimizer. Output ONLY valid JSON."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.1,
            "max_tokens": 8000,
            "response_format": {"type": "json_object"},
        }
        
        response = await self.client.post(endpoint, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()
        
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        return content.strip() if content else None
    
    async def _complete_gemini(self, prompt: str, api_key: str, endpoint: str) -> Optional[str]:
        headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
        
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 8000,
                "responseMimeType": "application/json",
            },
        }
        
        response = await self.client.post(endpoint, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()
        
        candidates = data.get("candidates", [])
        if not candidates:
            return None
        content = candidates[0].get("content", {}).get("parts", [{}])[0].get("text", "")
        return content.strip() if content else None


# =============================================================================
# Prompt construction
# =============================================================================

def build_prompt(context: ProposalContext) -> str:
    """Build the prompt for the free-tier model."""
    
    # Summarize scorecard (aggregate metrics only, never prompts)
    scorecard_summary = summarize_scorecard(context.scorecard)
    
    # Summarize current policy (only virtual model IDs and chain lengths)
    policy_summary = summarize_policy(context.current_policy)
    
    prompt = f"""You are a routing policy optimizer for a free-tier LLM gateway.

CURRENT POLICY SUMMARY:
{policy_summary}

TELEMETRY SCORECARD (last 7 days, aggregate metrics only):
{scorecard_summary}

RULE DIGEST (constraints to honor):
{context.rule_digest}

TASK: Propose an OPTIMIZED routing policy that:
1. Reorders fallback chains to put healthier/higher-performing providers first
2. Removes consistently failing providers from chains
3. Keeps chain lengths reasonable (max 30 entries)
4. ONLY modifies order and presence of existing entries - NO new providers/models
5. Outputs ONLY the virtual_models section as valid JSON

CONSTRAINTS:
- Virtual model IDs MUST match exactly: {', '.join(sorted(ALLOWED_VIRTUAL_MODELS))}
- Provider IDs MUST be from allow-list: {', '.join(sorted(ALLOWED_PROVIDERS))}
- Each fallback_chain entry MUST have: provider, model, priority (1..N contiguous)
- Maximum chain length: {MAX_CHAIN_LENGTH}
- Maximum delta from current: {MAX_CHAIN_DELTA} entries added/removed per chain
- Maximum priority shift per entry: {MAX_PRIORITY_SHIFT}
- Settings object (timeout_ms, retry_on_rate_limit, etc.) MAY be preserved or adjusted

OUTPUT FORMAT (JSON only, no markdown, no explanation):
{{
  "virtual_models": {{
    "coding-elite": {{
      "description": "Best to worst agentic coding performance",
      "fallback_chain": [
        {{"provider": "freetheai", "model": "glm/glm-5.2", "priority": 1}},
        ...
      ],
      "settings": {{"timeout_ms": 180000, "retry_on_rate_limit": true}}
    }},
    ...
  }}
}}

Return ONLY the JSON object. No prose, no markdown fences."""
    
    return prompt


def summarize_scorecard(scorecard: Dict[str, Any]) -> str:
    """Summarize telemetry scorecard for the model (aggregate metrics only)."""
    providers = scorecard.get("providers", {})
    health = scorecard.get("provider_health", {})
    rate_limits = scorecard.get("rate_limits", {})
    
    lines = []
    
    # Top performers by success rate
    sorted_by_success = sorted(
        providers.items(),
        key=lambda x: x[1].get("success_rate", 0),
        reverse=True
    )
    lines.append("TOP PERFORMERS (by success rate):")
    for key, data in sorted_by_success[:10]:
        lines.append(f"  {key}: success={data.get('success_rate', 0):.2%}, "
                     f"latency={data.get('avg_latency_ms', 0):.0f}ms, "
                     f"tps={data.get('avg_tps', 0):.1f}, "
                     f"calls={data.get('total_calls', 0)}")
    
    # Bottom performers
    lines.append("\nBOTTOM PERFORMERS (by success rate):")
    for key, data in sorted_by_success[-5:]:
        lines.append(f"  {key}: success={data.get('success_rate', 0):.2%}, "
                     f"latency={data.get('avg_latency_ms', 0):.0f}ms, "
                     f"calls={data.get('total_calls', 0)}")
    
    # Health issues
    unhealthy = [(k, v) for k, v in health.items() if not v.get("is_healthy", True)]
    if unhealthy:
        lines.append("\nUNHEALTHY PROVIDERS:")
        for key, data in unhealthy[:10]:
            lines.append(f"  {key}: failure_rate={data.get('failure_rate', 0):.2%}, "
                         f"consecutive_failures={data.get('consecutive_failures', 0)}")
    
    # Active rate limits
    if rate_limits:
        lines.append("\nACTIVE RATE LIMITS:")
        for key, data in list(rate_limits.items())[:10]:
            lines.append(f"  {key}: type={data.get('limit_type')}, "
                         f"retry_after_ms={data.get('retry_after_ms')}")
    
    return "\n".join(lines)


def summarize_policy(policy: Dict[str, Any]) -> str:
    """Summarize current policy for the model."""
    vms = policy.get("virtual_models", {})
    lines = []
    for vm_id, vm_cfg in sorted(vms.items()):
        chain = vm_cfg.get("fallback_chain", [])
        lines.append(f"  {vm_id}: {len(chain)} entries")
        for entry in chain[:3]:  # Show first 3
            lines.append(f"    {entry['priority']}. {entry['provider']}/{entry['model']}")
        if len(chain) > 3:
            lines.append(f"    ... and {len(chain) - 3} more")
    return "\n".join(lines)


# =============================================================================
# Main proposal logic
# =============================================================================

async def propose_policy(context: ProposalContext) -> ProposalResult:
    """Main proposal function with fail-soft behavior."""
    
    # Build prompt
    prompt = build_prompt(context)
    
    # Try to get response from free-tier model
    try:
        async with FreeModelClient() as client:
            response = await client.complete(prompt)
    except Exception as e:
        logger.warning("Free-tier client error: %s", e)
        return ProposalResult(
            success=False,
            candidate_policy=None,
            error=f"Client error: {e}",
            no_op=True  # Fail-soft: no-op on proposer outage
        )
    
    if not response:
        logger.warning("No response from any free-tier provider")
        return ProposalResult(
            success=False,
            candidate_policy=None,
            error="All free-tier providers failed",
            no_op=True  # Fail-soft
        )
    
    # Parse JSON response
    try:
        candidate_vms = json.loads(response)
    except json.JSONDecodeError as e:
        logger.warning("Invalid JSON from model: %s", e)
        return ProposalResult(
            success=False,
            candidate_policy=None,
            error=f"Invalid JSON: {e}",
            no_op=True
        )
    
    # Validate structure: must have virtual_models key
    if not isinstance(candidate_vms, dict) or "virtual_models" not in candidate_vms:
        logger.warning("Response missing 'virtual_models' key")
        return ProposalResult(
            success=False,
            candidate_policy=None,
            error="Missing 'virtual_models' in response",
            no_op=True
        )
    
    # Build full candidate policy with metadata
    candidate_policy = {
        "metadata": {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "sources": ["telemetry", "proposer"],
            "agent_profiles": context.current_policy.get("metadata", {}).get("agent_profiles", []),
        },
        "virtual_models": candidate_vms["virtual_models"],
    }
    
    # Schema validation
    valid, error = validate_policy_schema(candidate_policy)
    if not valid:
        logger.warning("Schema validation failed: %s", error)
        return ProposalResult(
            success=False,
            candidate_policy=None,
            error=f"Schema validation: {error}",
            no_op=True
        )
    
    # Guardrails validation
    valid, error = validate_guardrails(candidate_policy, context.current_policy)
    if not valid:
        logger.warning("Guardrails validation failed: %s", error)
        return ProposalResult(
            success=False,
            candidate_policy=None,
            error=f"Guardrails: {error}",
            no_op=True
        )
    
    logger.info("Proposal validated successfully")
    return ProposalResult(
        success=True,
        candidate_policy=candidate_policy,
        error=None,
        no_op=False
    )


# =============================================================================
# CLI
# =============================================================================

def load_json_file(path: Path) -> Dict[str, Any]:
    """Load JSON file with error handling."""
    try:
        with path.open() as f:
            return json.load(f)
    except Exception as e:
        logger.error("Failed to load %s: %s", path, e)
        sys.exit(1)


def load_yaml_file(path: Path) -> Dict[str, Any]:
    """Load YAML file with error handling."""
    if yaml is None:
        logger.error("PyYAML not available")
        sys.exit(1)
    try:
        with path.open() as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        logger.error("Failed to load %s: %s", path, e)
        sys.exit(1)


def write_json_file(path: Path, data: Dict[str, Any]) -> None:
    """Write JSON file atomically."""
    import tempfile
    try:
        mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as handle:
            json.dump(data, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
            temp_path = Path(handle.name)
        temp_path.chmod(mode)
        temp_path.replace(path)
    except Exception as e:
        logger.error("Failed to write %s: %s", path, e)
        sys.exit(1)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Free-LLM config proposer with strict JSON schema"
    )
    parser.add_argument(
        "--scorecard", type=Path, required=True,
        help="Path to telemetry scorecard JSON"
    )
    parser.add_argument(
        "--current-policy", type=Path, required=True,
        help="Path to current policy YAML (virtual_models.yaml)"
    )
    parser.add_argument(
        "--rule-digest", type=Path, required=True,
        help="Path to rule digest text file"
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="Path to write candidate policy JSON"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Validate only, do not write output"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    
    args = parser.parse_args(argv)
    
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    
    # Load inputs
    scorecard = load_json_file(args.scorecard)
    current_policy = load_yaml_file(args.current_policy)
    rule_digest = args.rule_digest.read_text().strip()
    
    context = ProposalContext(
        scorecard=scorecard,
        current_policy=current_policy,
        rule_digest=rule_digest,
    )
    
    # Run proposal (async)
    import asyncio
    result = asyncio.run(propose_policy(context))
    
    if result.no_op:
        # Fail-soft: exit 0, no output written
        logger.info("Proposal failed validation or provider outage - no-op (exit 0)")
        print("NO_OP: keeping current policy")
        return 0
    
    if not result.success:
        logger.error("Proposal failed: %s", result.error)
        print(f"FAILED: {result.error}")
        return 1
    
    if args.dry_run:
        logger.info("Dry run - candidate policy validates")
        print("DRY RUN: candidate policy is valid")
        return 0
    
    # Write candidate policy
    write_json_file(args.output, result.candidate_policy)
    logger.info("Wrote candidate policy to %s", args.output)
    print(f"SUCCESS: candidate policy written to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())