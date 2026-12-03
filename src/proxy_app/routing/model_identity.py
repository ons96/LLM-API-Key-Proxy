"""Model identity resolution for smart routing (#1443).

Maps gateway (provider, model) pairs to actual upstream (provider, model) pairs
so that telemetry lookups, model rankings, and latency predictions use consistent keys.

Gateway providers (freetheai, blaze-free, futureppo, etc.) are proxies that forward
to real upstreams (google, openai, cerebras, z-ai, etc.). The adapter layer sets
custom_llm_provider="openai" for all of them, making concrete_provider in telemetry
useless. This module provides a configurable mapping from gateway model prefixes
to upstream providers.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Allow running as script for self-test
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from proxy_app.routing.yaml_cache import load_yaml_cached

logger = logging.getLogger(__name__)

# Default mapping from gateway model prefix to upstream provider.
# Gateway models often use prefixes like "bbl/", "glm/", "min/", "olm/", "opc/"
# to indicate the upstream provider family.
DEFAULT_PREFIX_MAP: Dict[str, str] = {
    "bbl/": "google",       # bbl/gemini-* -> Google Gemini
    "glm/": "z-ai",         # glm/glm-* -> Z.ai GLM
    "min/": "minimax",      # min/minimax-* -> MiniMax
    "olm/": "deepseek",     # olm/deepseek-*, olm/kimi-* -> DeepSeek / Moonshot
    "opc/": "deepseek",     # opc/deepseek-* -> DeepSeek
    "z-ai/": "z-ai",        # z-ai/glm-* -> Z.ai
    "meta-llama/": "meta",  # meta-llama/* -> Meta Llama
    "meta/": "meta",        # meta/llama-* -> Meta Llama
    "microsoft/": "microsoft",
    "google/": "google",
    "openai/": "openai",
    "anthropic/": "anthropic",
    "mistral/": "mistral",
    "cohere/": "cohere",
    "together/": "together",
    "nvidia/": "nvidia",
    "cerebras/": "cerebras",
    "groq/": "groq",
    "x-ai/": "x-ai",
    "arcee-ai/": "arcee-ai",
    "stepfun/": "stepfun",
    "minimax/": "minimax",
    "deepseek-ai/": "deepseek",
    "qwen/": "qwen",
    "alibaba/": "alibaba",
    "baichuan/": "baichuan",
    "internlm/": "internlm",
    "moonshot/": "moonshot",
    "kimi/": "moonshot",
    "yi/": "yi",
    "baidu/": "baidu",
    "thudm/": "thudm",
    "zhipu/": "zhipu",
}

# Gateway providers that are known proxies (need identity mapping).
# These use OpenAICompatibleAdapter with custom_llm_provider="openai".
GATEWAY_PROVIDERS = frozenset({
    "freetheai",
    "blaze-free",
    "futureppo",
    "tokenrouter",
    "pooled",
    "kilocode",
    "iamhc",
    "koyeb-new",
    "zenllm-free",
    "freemodel",
    "freemodel-anthropic",
    "zyf",
    "noobrouter",
    "wiwi",
    "aihubmix",
    "opencode_zen",
    "iflow",
    "bluesminds",
    "supacoder",
    "kilo",
    "g4f",
    "g4f_ollama",
    "g4f_pollinations",
    "g4f_nvidia",
    "g4f_gemini",
    "g4f_groq",
    "cliproxyapi",
    "antigravity",
})


@dataclass(frozen=True)
class UpstreamIdentity:
    """Resolved upstream provider and model."""
    provider: str
    model: str
    gateway_provider: str
    gateway_model: str
    confidence: float  # 1.0 = explicit config, 0.8 = prefix map, 0.5 = heuristic


class ModelIdentityResolver:
    """Resolves gateway (provider, model) to upstream (provider, model)."""

    def __init__(
        self,
        prefix_map: Optional[Dict[str, str]] = None,
        explicit_map: Optional[Dict[Tuple[str, str], Tuple[str, str]]] = None,
        gateway_providers: Optional[frozenset[str]] = None,
    ) -> None:
        self._prefix_map = prefix_map or DEFAULT_PREFIX_MAP.copy()
        self._explicit_map = explicit_map or {}
        self._gateway_providers = gateway_providers or GATEWAY_PROVIDERS

    @classmethod
    def from_config(cls, config_dir: str) -> "ModelIdentityResolver":
        """Load resolver from config files in config_dir."""
        prefix_map = DEFAULT_PREFIX_MAP.copy()
        explicit_map: Dict[Tuple[str, str], Tuple[str, str]] = {}

        # Load prefix map from model_identity.yaml if present
        identity_path = Path(config_dir) / "model_identity.yaml"
        if identity_path.exists():
            try:
                data = load_yaml_cached(str(identity_path), {}) or {}
                if "prefix_map" in data and isinstance(data["prefix_map"], dict):
                    prefix_map.update(data["prefix_map"])
                if "explicit_map" in data and isinstance(data["explicit_map"], list):
                    for entry in data["explicit_map"]:
                        if not isinstance(entry, dict):
                            continue
                        gw_prov = entry.get("gateway_provider")
                        gw_mod = entry.get("gateway_model")
                        up_prov = entry.get("upstream_provider")
                        up_mod = entry.get("upstream_model")
                        if all([gw_prov, gw_mod, up_prov, up_mod]):
                            explicit_map[(gw_prov, gw_mod)] = (up_prov, up_mod)
                logger.info(
                    "Loaded model identity config: %d prefixes, %d explicit mappings",
                    len(prefix_map), len(explicit_map)
                )
            except Exception as exc:
                logger.warning("Failed to load model_identity.yaml: %s", exc)

        # Also learn from router_config.yaml provider model lists
        router_config_path = Path(config_dir) / "router_config.yaml"
        if router_config_path.exists():
            try:
                data = load_yaml_cached(str(router_config_path), {}) or {}
                providers = data.get("providers", {})
                for prov_name, prov_cfg in providers.items():
                    if prov_name not in GATEWAY_PROVIDERS:
                        continue
                    models = prov_cfg.get("free_tier_models", [])
                    for model in models:
                        if "/" in model and not model.startswith(("openai/", "google/", "anthropic/")):
                            prefix = model.split("/", 1)[0] + "/"
                            if prefix not in prefix_map:
                                # Heuristic: if model looks like upstream/provider, use first part
                                pass  # Keep default prefix_map
            except Exception as exc:
                logger.debug("Could not learn from router_config: %s", exc)

        return cls(prefix_map=prefix_map, explicit_map=explicit_map)

    def resolve(self, gateway_provider: str, gateway_model: str) -> UpstreamIdentity:
        """Resolve a gateway (provider, model) to upstream identity."""
        # 1. Check explicit map first (highest confidence)
        explicit = self._explicit_map.get((gateway_provider, gateway_model))
        if explicit:
            return UpstreamIdentity(
                provider=explicit[0],
                model=explicit[1],
                gateway_provider=gateway_provider,
                gateway_model=gateway_model,
                confidence=1.0,
            )

        # 2. If not a gateway provider, assume it's already upstream
        if gateway_provider not in self._gateway_providers:
            return UpstreamIdentity(
                provider=gateway_provider,
                model=gateway_model,
                gateway_provider=gateway_provider,
                gateway_model=gateway_model,
                confidence=1.0,
            )

        # 3. Try prefix-based mapping
        for prefix, upstream_prov in self._prefix_map.items():
            if gateway_model.startswith(prefix):
                upstream_model = gateway_model[len(prefix):]
                return UpstreamIdentity(
                    provider=upstream_prov,
                    model=upstream_model,
                    gateway_provider=gateway_provider,
                    gateway_model=gateway_model,
                    confidence=0.8,
                )

        # 4. Fallback: try to parse "provider/model" from gateway_model
        if "/" in gateway_model:
            possible_prov, _, possible_mod = gateway_model.partition("/")
            if possible_prov in self._prefix_map.values() or possible_prov in {
                "google", "openai", "anthropic", "meta", "mistral", "cohere",
                "together", "nvidia", "cerebras", "groq", "z-ai", "minimax",
                "deepseek", "x-ai", "qwen", "alibaba", "stepfun", "moonshot",
            }:
                return UpstreamIdentity(
                    provider=possible_prov,
                    model=possible_mod,
                    gateway_provider=gateway_provider,
                    gateway_model=gateway_model,
                    confidence=0.6,
                )

        # 5. Last resort: use gateway provider as upstream (low confidence)
        return UpstreamIdentity(
            provider=gateway_provider,
            model=gateway_model,
            gateway_provider=gateway_provider,
            gateway_model=gateway_model,
            confidence=0.3,
        )

    def resolve_many(
        self, pairs: List[Tuple[str, str]]
    ) -> Dict[Tuple[str, str], UpstreamIdentity]:
        """Resolve multiple pairs efficiently."""
        return {pair: self.resolve(*pair) for pair in pairs}

    def get_unresolved(
        self, pairs: List[Tuple[str, str]], min_confidence: float = 0.5
    ) -> List[Tuple[str, str]]:
        """Return pairs that could not be resolved with sufficient confidence."""
        return [
            pair for pair in pairs
            if self.resolve(*pair).confidence < min_confidence
        ]


# Global resolver instance (lazy initialization)
_resolver: Optional[ModelIdentityResolver] = None


def get_resolver(config_dir: Optional[str] = None) -> ModelIdentityResolver:
    """Get or create the global model identity resolver."""
    global _resolver
    if _resolver is None:
        if config_dir is None:
            config_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            config_dir = os.path.join(config_dir, "..", "config")
        _resolver = ModelIdentityResolver.from_config(config_dir)
    return _resolver


def resolve_upstream(gateway_provider: str, gateway_model: str) -> Tuple[str, str]:
    """Convenience function: resolve and return (upstream_provider, upstream_model)."""
    identity = get_resolver().resolve(gateway_provider, gateway_model)
    return identity.provider, identity.model


def _demo() -> None:
    """Self-test."""
    resolver = ModelIdentityResolver()

    # Test explicit gateway providers
    test_cases = [
        ("freetheai", "glm/glm-5.2", "z-ai", "glm-5.2"),
        ("freetheai", "bbl/gemini-3.5-flash", "google", "gemini-3.5-flash"),
        ("freetheai", "min/minimax-m3", "minimax", "minimax-m3"),
        ("freetheai", "olm/deepseek-v4-pro", "deepseek", "deepseek-v4-pro"),
        ("freetheai", "opc/deepseek-v4-flash-free", "deepseek", "deepseek-v4-flash-free"),
        ("blaze-free", "qwen3.7-plus-official", "blaze-free", "qwen3.7-plus-official"),  # no prefix
        ("groq", "llama-3.3-70b-versatile", "groq", "llama-3.3-70b-versatile"),  # not gateway
        ("google", "gemini-3-flash", "google", "gemini-3-flash"),  # not gateway
    ]

    for gw_prov, gw_mod, exp_prov, exp_mod in test_cases:
        identity = resolver.resolve(gw_prov, gw_mod)
        assert identity.provider == exp_prov, f"{gw_prov}/{gw_mod}: got {identity.provider}, expected {exp_prov}"
        assert identity.model == exp_mod, f"{gw_prov}/{gw_mod}: got {identity.model}, expected {exp_mod}"
        print(f"  {gw_prov}/{gw_mod} -> {identity.provider}/{identity.model} (conf={identity.confidence})")

    # Test unresolved detection
    unresolved = resolver.get_unresolved([
        ("freetheai", "unknown/model"),
        ("blaze-free", "qwen3.7-plus-official"),
    ], min_confidence=0.5)
    assert ("blaze-free", "qwen3.7-plus-official") in unresolved
    print(f"  Unresolved (conf<0.5): {unresolved}")

    print("model_identity self-test: OK")


if __name__ == "__main__":
    _demo()
