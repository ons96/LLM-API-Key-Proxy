"""Routing Policy Loader for L4 Meta-Loop (#1412).

Loads config/routing_policy.yaml and provides typed access to routing policies.
This is the single configuration surface the nightly meta-loop writes to.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .yaml_cache import load_yaml_cached


@dataclass(frozen=True)
class GlobalPolicy:
    free_only_mode: bool = True
    max_chain_depth: int = 10
    dynamic_chain_enabled: bool = False
    cost_ceiling_usd: float = 0.0


@dataclass(frozen=True)
class TierFloors:
    T0: float = 0.00
    T1: float = 0.25
    T2: float = 0.40
    T3: float = 0.55
    T4: float = 0.70

    def get(self, tier: int) -> float:
        return getattr(self, f"T{tier}", 0.0)


@dataclass(frozen=True)
class VirtualModelOverride:
    candidates: List[Dict[str, Any]] = field(default_factory=list)
    max_candidates: Optional[int] = None
    tier_floor_override: Optional[Dict[str, float]] = None


@dataclass(frozen=True)
class ProviderPreference:
    cost_weight: float = 1.0
    latency_weight: float = 1.0
    quality_weight: float = 1.0
    enabled: bool = True
    max_concurrent: Optional[int] = None


@dataclass(frozen=True)
class FallbackPolicy:
    max_attempts: int = 5
    escalate_on_capability_error: bool = True
    retry_on_transient: bool = True
    respect_cooldown: bool = True


@dataclass(frozen=True)
class StickinessPolicy:
    enabled: bool = True
    ttl_seconds: int = 600
    max_entries: int = 512


@dataclass(frozen=True)
class QualityPolicy:
    coding_elite_min_swe_bench: float = 70.0
    coding_smart_min_swe_bench: float = 65.0
    hard_floor_composite: float = 0.0


@dataclass(frozen=True)
class RankingWeights:
    uptime_ema: float = 0.40
    quality: float = 0.25
    fail_penalty: float = 0.15
    cost_eff: float = 0.10
    spread_bonus: float = 0.10


@dataclass(frozen=True)
class MetaLoopState:
    last_proposal_timestamp: Optional[str] = None
    last_accepted_timestamp: Optional[str] = None
    proposal_count: int = 0
    acceptance_count: int = 0
    verification_passed: bool = False


@dataclass(frozen=True)
class RoutingPolicy:
    """Complete routing policy loaded from config/routing_policy.yaml."""
    global_: GlobalPolicy = field(default_factory=GlobalPolicy)
    tier_floors: TierFloors = field(default_factory=TierFloors)
    virtual_model_overrides: Dict[str, VirtualModelOverride] = field(default_factory=dict)
    provider_preferences: Dict[str, ProviderPreference] = field(default_factory=dict)
    cost_model: Dict[str, float] = field(default_factory=dict)
    fallback: FallbackPolicy = field(default_factory=FallbackPolicy)
    stickiness: StickinessPolicy = field(default_factory=StickinessPolicy)
    quality: QualityPolicy = field(default_factory=QualityPolicy)
    ranking_weights: RankingWeights = field(default_factory=RankingWeights)
    meta_loop: MetaLoopState = field(default_factory=MetaLoopState)

    def get_tier_floor(self, tier: int) -> float:
        """Get tier floor, checking virtual model override first."""
        return self.tier_floors.get(tier)

    def get_virtual_model_override(self, virtual_model_id: str) -> Optional[VirtualModelOverride]:
        """Get override for a specific virtual model."""
        return self.virtual_model_overrides.get(virtual_model_id)

    def get_provider_preference(self, provider: str) -> Optional[ProviderPreference]:
        """Get preference for a specific provider."""
        return self.provider_preferences.get(provider)

    def get_cost(self, provider: str) -> float:
        """Get estimated cost per 1k tokens for a provider."""
        return self.cost_model.get(provider, 0.0)


# Module-level cache
_routing_policy: Optional[RoutingPolicy] = None
_policy_path: Optional[Path] = None


def _default_policy_path() -> Path:
    """Get the default path to routing_policy.yaml."""
    return Path(__file__).resolve().parent.parent.parent / "config" / "routing_policy.yaml"


def load_routing_policy(path: Optional[str] = None, force_reload: bool = False, router_config_path: Optional[str] = None) -> RoutingPolicy:
    """Load routing policy from YAML file.

    Uses yaml_cache for caching. Set force_reload=True to bypass cache.
    If router_config_path is provided, reads free_only_mode from router_config.yaml as fallback.
    """
    global _routing_policy, _policy_path

    if _routing_policy is not None and not force_reload:
        return _routing_policy

    policy_file = Path(path) if path else _default_policy_path()
    _policy_path = policy_file

    # Test isolation: allow skipping real policy file
    if os.getenv("SKIP_REAL_ROUTING_POLICY", "false").lower() == "true":
        _routing_policy = RoutingPolicy()
        return _routing_policy

    try:
        data = load_yaml_cached(str(policy_file), {}) or {}
    except (OSError, ValueError, AttributeError) as exc:
        import logging
        logger = logging.getLogger(__name__)
        logger.warning(f"routing_policy.yaml load failed: {exc}; using defaults")
        data = {}

    # Read free_only_mode from router_config.yaml as fallback
    router_free_only_mode = None  # None means "not found, use dataclass default"
    if router_config_path:
        try:
            router_data = load_yaml_cached(router_config_path, {}) or {}
            if "free_only_mode" in router_data:
                router_free_only_mode = router_data["free_only_mode"]
        except Exception:
            pass

    # Parse global
    global_data = data.get("global", {})
    # Use dataclass default (True) if neither file specifies free_only_mode
    free_only_default = True
    if router_free_only_mode is not None:
        free_only_default = router_free_only_mode
    global_policy = GlobalPolicy(
        free_only_mode=global_data.get("free_only_mode", free_only_default),
        max_chain_depth=global_data.get("max_chain_depth", 10),
        dynamic_chain_enabled=global_data.get("dynamic_chain_enabled", False),
        cost_ceiling_usd=global_data.get("cost_ceiling_usd", 0.0),
    )

    # Parse tier_floors
    tier_data = data.get("tier_floors", {})
    tier_floors = TierFloors(
        T0=tier_data.get("T0", 0.00),
        T1=tier_data.get("T1", 0.25),
        T2=tier_data.get("T2", 0.40),
        T3=tier_data.get("T3", 0.55),
        T4=tier_data.get("T4", 0.70),
    )

    # Parse virtual_model_overrides
    vm_overrides = {}
    for vm_id, vm_data in (data.get("virtual_model_overrides") or {}).items():
        vm_overrides[vm_id] = VirtualModelOverride(
            candidates=vm_data.get("candidates", []),
            max_candidates=vm_data.get("max_candidates"),
            tier_floor_override=vm_data.get("tier_floor_override"),
        )

    # Parse provider_preferences
    provider_prefs = {}
    for prov_id, prov_data in (data.get("provider_preferences") or {}).items():
        provider_prefs[prov_id] = ProviderPreference(
            cost_weight=prov_data.get("cost_weight", 1.0),
            latency_weight=prov_data.get("latency_weight", 1.0),
            quality_weight=prov_data.get("quality_weight", 1.0),
            enabled=prov_data.get("enabled", True),
            max_concurrent=prov_data.get("max_concurrent"),
        )

    # Parse cost_model
    cost_model = data.get("cost_model") or {}

    # Parse fallback
    fallback_data = data.get("fallback", {})
    fallback = FallbackPolicy(
        max_attempts=fallback_data.get("max_attempts", 5),
        escalate_on_capability_error=fallback_data.get("escalate_on_capability_error", True),
        retry_on_transient=fallback_data.get("retry_on_transient", True),
        respect_cooldown=fallback_data.get("respect_cooldown", True),
    )

    # Parse stickiness
    sticky_data = data.get("stickiness", {})
    stickiness = StickinessPolicy(
        enabled=sticky_data.get("enabled", True),
        ttl_seconds=sticky_data.get("ttl_seconds", 600),
        max_entries=sticky_data.get("max_entries", 512),
    )

    # Parse quality
    quality_data = data.get("quality", {})
    quality = QualityPolicy(
        coding_elite_min_swe_bench=quality_data.get("coding_elite_min_swe_bench", 70.0),
        coding_smart_min_swe_bench=quality_data.get("coding_smart_min_swe_bench", 65.0),
        hard_floor_composite=quality_data.get("hard_floor_composite", 0.0),
    )

    # Parse ranking_weights
    rw_data = data.get("ranking_weights", {})
    ranking_weights = RankingWeights(
        uptime_ema=rw_data.get("uptime_ema", 0.40),
        quality=rw_data.get("quality", 0.25),
        fail_penalty=rw_data.get("fail_penalty", 0.15),
        cost_eff=rw_data.get("cost_eff", 0.10),
        spread_bonus=rw_data.get("spread_bonus", 0.10),
    )

    # Parse meta_loop (read-only state)
    ml_data = data.get("meta_loop", {})
    meta_loop = MetaLoopState(
        last_proposal_timestamp=ml_data.get("last_proposal_timestamp"),
        last_accepted_timestamp=ml_data.get("last_accepted_timestamp"),
        proposal_count=ml_data.get("proposal_count", 0),
        acceptance_count=ml_data.get("acceptance_count", 0),
        verification_passed=ml_data.get("verification_passed", False),
    )

    _routing_policy = RoutingPolicy(
        global_=global_policy,
        tier_floors=tier_floors,
        virtual_model_overrides=vm_overrides,
        provider_preferences=provider_prefs,
        cost_model=cost_model,
        fallback=fallback,
        stickiness=stickiness,
        quality=quality,
        ranking_weights=ranking_weights,
        meta_loop=meta_loop,
    )

    return _routing_policy


def get_routing_policy() -> RoutingPolicy:
    """Get the cached routing policy, loading if necessary."""
    if _routing_policy is None:
        return load_routing_policy()
    return _routing_policy


def invalidate_cache() -> None:
    """Invalidate the cached policy (for testing or hot-reload)."""
    global _routing_policy
    _routing_policy = None


def _demo() -> None:
    """Self-check: python -m proxy_app.routing.routing_policy"""
    policy = load_routing_policy()
    print(f"Global: free_only={policy.global_.free_only_mode}, max_depth={policy.global_.max_chain_depth}")
    print(f"Tier floors: T0={policy.tier_floors.T0}, T1={policy.tier_floors.T1}, T2={policy.tier_floors.T2}, T3={policy.tier_floors.T3}, T4={policy.tier_floors.T4}")
    print(f"VM overrides: {list(policy.virtual_model_overrides.keys())}")
    print(f"Provider prefs: {list(policy.provider_preferences.keys())}")
    print(f"Cost model entries: {len(policy.cost_model)}")
    print(f"Fallback: max_attempts={policy.fallback.max_attempts}")
    print(f"Quality: coding_elite_min={policy.quality.coding_elite_min_swe_bench}")
    print("routing_policy OK")


if __name__ == "__main__":
    _demo()