"""Model Price Table + Cost Computation for L4 Meta-Loop (#1416).

Loads config/model_prices.yaml and computes costs for API calls.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from .yaml_cache import load_yaml_cached


@dataclass(frozen=True)
class ModelPrice:
    """Price per 1K tokens for a specific model."""
    input_per_1k: float
    output_per_1k: float


# Module-level cache
_price_data: Optional[Dict[str, Any]] = None


def _default_price_path() -> Path:
    """Get the default path to model_prices.yaml."""
    return Path(__file__).resolve().parent.parent.parent.parent / "config" / "model_prices.yaml"


def load_price_data(path: Optional[str] = None, force_reload: bool = False) -> Dict[str, Any]:
    """Load price data from YAML file."""
    global _price_data

    if _price_data is not None and not force_reload:
        return _price_data

    price_file = Path(path) if path else _default_price_path()

    # Test isolation
    if os.getenv("SKIP_REAL_MODEL_PRICES", "false").lower() == "true":
        _price_data = {"free_providers": [], "model_prices": {}, "provider_defaults": {}}
        return _price_data

    try:
        data = load_yaml_cached(str(price_file), {}) or {}
    except (OSError, ValueError, AttributeError) as exc:
        import logging
        logger = logging.getLogger(__name__)
        logger.warning(f"model_prices.yaml load failed: {exc}; using empty prices")
        data = {}

    _price_data = data
    return _price_data


def get_model_price(provider: str, model: str) -> ModelPrice:
    """Get price for a specific provider/model combination.

    Falls back to provider default, then global default.
    Free providers return 0.0 cost.
    """
    data = load_price_data()

    # Check if provider is free
    free_providers = set(data.get("free_providers", []))
    if provider in free_providers:
        return ModelPrice(input_per_1k=0.0, output_per_1k=0.0)

    # Check model-specific price
    model_key = f"{provider}/{model}"
    model_prices = data.get("model_prices", {})
    if model_key in model_prices:
        price = model_prices[model_key]
        return ModelPrice(
            input_per_1k=price.get("input", 0.0),
            output_per_1k=price.get("output", 0.0),
        )

    # Check provider default
    provider_defaults = data.get("provider_defaults", {})
    if provider in provider_defaults:
        price = provider_defaults[provider]
        return ModelPrice(
            input_per_1k=price.get("input", 0.0),
            output_per_1k=price.get("output", 0.0),
        )

    # Global default
    default_price = model_prices.get("default", {"input": 0.001, "output": 0.003})
    return ModelPrice(
        input_per_1k=default_price.get("input", 0.001),
        output_per_1k=default_price.get("output", 0.003),
    )


def compute_cost(
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> float:
    """Compute cost in USD for a request.

    Args:
        provider: Provider name
        model: Model name
        input_tokens: Number of input tokens
        output_tokens: Number of output tokens

    Returns:
        Cost in USD
    """
    price = get_model_price(provider, model)
    input_cost = (input_tokens / 1000.0) * price.input_per_1k
    output_cost = (output_tokens / 1000.0) * price.output_per_1k
    return input_cost + output_cost


def compute_cost_from_usage(
    provider: str,
    model: str,
    usage: Dict[str, Any],
) -> float:
    """Compute cost from LiteLLM/OpenAI usage dict.

    Args:
        provider: Provider name
        model: Model name
        usage: Usage dict with prompt_tokens and completion_tokens

    Returns:
        Cost in USD
    """
    input_tokens = usage.get("prompt_tokens", 0)
    output_tokens = usage.get("completion_tokens", 0)
    return compute_cost(provider, model, input_tokens, output_tokens)


def is_free_provider(provider: str) -> bool:
    """Check if a provider is in the free tier."""
    data = load_price_data()
    free_providers = set(data.get("free_providers", []))
    return provider in free_providers


def invalidate_cache() -> None:
    """Invalidate the cached price data (for testing or hot-reload)."""
    global _price_data
    _price_data = None


def _demo() -> None:
    """Self-check: python -m proxy_app.routing.cost_computer"""
    # Test free provider
    price = get_model_price("groq", "llama-3.3-70b-versatile")
    assert price.input_per_1k == 0.0 and price.output_per_1k == 0.0, "groq should be free"

    # Test paid model
    price = get_model_price("openai", "gpt-4o")
    assert price.input_per_1k == 0.0025 and price.output_per_1k == 0.01, "gpt-4o price mismatch"

    # Test cost computation
    cost = compute_cost("openai", "gpt-4o", 1000, 500)
    expected = (1000/1000)*0.0025 + (500/1000)*0.01  # 0.0025 + 0.005 = 0.0075
    assert abs(cost - expected) < 0.0001, f"cost mismatch: {cost} != {expected}"

    # Test free provider cost
    cost = compute_cost("groq", "llama-3.3-70b-versatile", 10000, 5000)
    assert cost == 0.0, "free provider cost should be 0"

    print("cost_computer OK")


if __name__ == "__main__":
    _demo()