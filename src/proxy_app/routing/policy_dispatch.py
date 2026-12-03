"""Classify-then-dispatch hook for ``config/routing_policy.yaml`` (#1413).

The policy loader (#1412) is a pure reader; until now nothing acted on it. This
module is the single place a policy decision becomes a candidate order, kept
small enough to reason about before a request is served:

* It only ever *reorders* candidates that are already in the chain. It never
  introduces a provider the chain did not have, so health, quota and cooldown
  filtering downstream still decides what is actually callable.
* It is inert unless ``L4_POLICY_DISPATCH`` is truthy. With the flag off the
  rank map is empty, so every caller keeps today's order unchanged.
* Every other state - empty policy, unknown category, target absent from the
  chain - returns an empty rank plus a reason instead of an exception. A bad
  proposal can therefore never fail a request.

Targets are matched as ``provider/model`` against the candidate pair, exactly.
A target that is not spelled that way (a virtual model name, say) is treated as
absent rather than guessed at.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .routing_policy import RoutingPolicy

POLICY_DISPATCH_ENV = "L4_POLICY_DISPATCH"

# Why the plan came out the way it did; mirrored into decision telemetry.
REASON_DISABLED = "disabled"              # flag off: no ordering at all
REASON_NO_POLICY = "no-policy"            # no targets for this category
REASON_APPLIED = "policy"                 # the policy moved the first candidate
REASON_ALREADY_FIRST = "already-first"    # policy target already led the chain
REASON_NOT_IN_CHAIN = "target-not-in-chain"  # policy names nothing callable

_TRUTHY = ("1", "true", "yes", "on")

Pair = Tuple[str, str]


def policy_dispatch_enabled(env: Optional[Mapping[str, str]] = None) -> bool:
    """True when the hook may reorder candidates. Default off."""
    source = os.environ if env is None else env
    return str(source.get(POLICY_DISPATCH_ENV, "0")).strip().lower() in _TRUTHY


def _as_pair(target: str) -> Optional[Pair]:
    """``"provider/model"`` -> pair; anything else -> None."""
    text = str(target or "").strip()
    if "/" not in text:
        return None
    provider, model = text.split("/", 1)
    provider, model = provider.strip(), model.strip()
    if not provider or not model:
        return None
    return (provider, model)


@dataclass(frozen=True)
class DispatchPlan:
    """What the policy wants ordered, and why."""

    rank: Mapping[Pair, int] = field(default_factory=dict)
    category: str = ""
    policy_target: Optional[str] = None
    resolved_target: Optional[str] = None
    reason: str = REASON_DISABLED

    @property
    def changed(self) -> bool:
        """True only when this plan actually moves the leading candidate."""
        return bool(self.rank) and self.reason == REASON_APPLIED

    def metadata(self) -> Dict[str, str]:
        """Decision fields for ``routing_decision_metadata`` (#1414).

        Only identifier-shaped values survive the logger's sanitiser, so this
        drops the rest rather than raising.
        """
        out: Dict[str, str] = {}
        if self.category:
            out["prompt_category"] = self.category
        if self.policy_target:
            out["policy_target"] = self.policy_target
        if self.resolved_target:
            out["resolved_target"] = self.resolved_target
        if self.reason:
            out["decision_reason"] = self.reason
        return out


def plan_dispatch(
    pairs: Sequence[Pair],
    category: Optional[str],
    policy: Optional[RoutingPolicy],
    enabled: Optional[bool] = None,
) -> DispatchPlan:
    """Compute the policy ordering for one already-filtered candidate list.

    `pairs` must be the candidates that survived health/quota filtering, in the
    order they would be tried. The returned rank maps a matched pair to its
    position; sorting with ``rank.get(pair, len(rank))`` is stable, so
    unmatched candidates keep their relative order behind the policy ones.
    """
    ordered = [(str(p), str(m)) for p, m in pairs]
    cat = str(category or "").strip().lower()
    on = policy_dispatch_enabled() if enabled is None else bool(enabled)
    if not on:
        return DispatchPlan({}, cat, None, None, REASON_DISABLED)

    targets = policy.targets_for(cat) if policy is not None else ()
    if not targets:
        return DispatchPlan({}, cat, None, None, REASON_NO_POLICY)

    present = set(ordered)
    rank: Dict[Pair, int] = {}
    for target in targets:
        pair = _as_pair(target.target)
        if pair is None or pair not in present or pair in rank:
            continue
        rank[pair] = len(rank)

    if not rank:
        return DispatchPlan({}, cat, targets[0].target, None, REASON_NOT_IN_CHAIN)

    resolved = min(rank, key=lambda pair: rank[pair])
    resolved_text = f"{resolved[0]}/{resolved[1]}"
    if ordered and ordered[0] == resolved:
        # Already where the policy wants it: report clearly, but leave the
        # rank empty so callers do no sorting and log no misleading change.
        return DispatchPlan({}, cat, targets[0].target, resolved_text, REASON_ALREADY_FIRST)
    return DispatchPlan(rank, cat, targets[0].target, resolved_text, REASON_APPLIED)


def apply_plan(candidates: Sequence[Any], plan: DispatchPlan) -> List[Any]:
    """Return `candidates` reordered by `plan`, using ``.provider``/``.model``.

    A no-op (same objects, same order) when the plan carries no rank.
    """
    if not plan.rank:
        return list(candidates)
    width = len(plan.rank)
    return sorted(
        candidates,
        key=lambda c: plan.rank.get((str(c.provider), str(c.model)), width),
    )
