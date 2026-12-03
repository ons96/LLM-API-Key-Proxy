"""Tests for the classify-then-dispatch hook - task-board #1413.

The hook sits in the request path, so the properties pinned here are the ones
that keep a bad proposal from changing a served request:

- flag off => empty rank, so ordering is untouched
- the hook only reorders candidates it was already given (never adds one)
- a target that is not in the chain, an empty policy, or an unknown category is
  a no-op with a reason, not an exception
- the decision metadata is identifier-shaped (it feeds #1414 telemetry columns)
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from proxy_app.routing.policy_dispatch import (  # noqa: E402
    POLICY_DISPATCH_ENV,
    REASON_ALREADY_FIRST,
    REASON_APPLIED,
    REASON_DISABLED,
    REASON_NO_POLICY,
    REASON_NOT_IN_CHAIN,
    apply_plan,
    plan_dispatch,
    policy_dispatch_enabled,
)
from proxy_app.routing.routing_policy import PolicyTarget, RoutingPolicy  # noqa: E402


class _Candidate:
    def __init__(self, provider, model):
        self.provider = provider
        self.model = model

    def __repr__(self):
        return f"{self.provider}/{self.model}"


def policy_for(category, targets):
    return RoutingPolicy(
        categories={category: tuple(PolicyTarget(target=t) for t in targets)}
    )


# ---------------------------------------------------------------------------
# Flag
# ---------------------------------------------------------------------------


def test_flag_is_off_by_default(monkeypatch):
    monkeypatch.delenv(POLICY_DISPATCH_ENV, raising=False)

    assert policy_dispatch_enabled() is False


@pytest.mark.parametrize("value", ["1", "true", "YES", "on"])
def test_flag_on_values(monkeypatch, value):
    monkeypatch.setenv(POLICY_DISPATCH_ENV, value)

    assert policy_dispatch_enabled() is True


def test_disabled_plan_has_no_rank():
    plan = plan_dispatch(
        [("groq", "llama"), ("openai", "gpt")],
        "code-edit",
        policy_for("code-edit", ["openai/gpt"]),
        enabled=False,
    )

    assert plan.reason == REASON_DISABLED
    assert plan.rank == {}
    assert plan.changed is False


# ---------------------------------------------------------------------------
# No-op paths
# ---------------------------------------------------------------------------


def test_empty_policy_is_a_no_op():
    plan = plan_dispatch(
        [("groq", "llama")], "code-edit", RoutingPolicy(), enabled=True
    )

    assert plan.reason == REASON_NO_POLICY
    assert plan.rank == {}


def test_unknown_category_is_a_no_op():
    plan = plan_dispatch(
        [("groq", "llama")],
        "vision-caption",
        policy_for("code-edit", ["groq/llama"]),
        enabled=True,
    )

    assert plan.reason == REASON_NO_POLICY
    assert plan.rank == {}


def test_target_absent_from_chain_is_a_no_op():
    plan = plan_dispatch(
        [("groq", "llama")],
        "code-edit",
        policy_for("code-edit", ["openai/gpt"]),
        enabled=True,
    )

    assert plan.reason == REASON_NOT_IN_CHAIN
    assert plan.rank == {}
    assert plan.policy_target == "openai/gpt"


def test_target_already_first_reports_without_reordering():
    plan = plan_dispatch(
        [("openai", "gpt"), ("groq", "llama")],
        "code-edit",
        policy_for("code-edit", ["openai/gpt"]),
        enabled=True,
    )

    assert plan.reason == REASON_ALREADY_FIRST
    assert plan.rank == {}
    assert plan.changed is False
    assert plan.resolved_target == "openai/gpt"


def test_bare_model_target_is_ignored():
    plan = plan_dispatch(
        [("groq", "llama")],
        "code-edit",
        policy_for("code-edit", ["llama"]),
        enabled=True,
    )

    assert plan.rank == {}
    assert plan.reason == REASON_NOT_IN_CHAIN


# ---------------------------------------------------------------------------
# Applied
# ---------------------------------------------------------------------------


def test_policy_target_is_moved_first():
    plan = plan_dispatch(
        [("groq", "llama"), ("openai", "gpt")],
        "code-edit",
        policy_for("code-edit", ["openai/gpt"]),
        enabled=True,
    )

    assert plan.reason == REASON_APPLIED
    assert plan.changed is True
    assert plan.resolved_target == "openai/gpt"
    assert plan.category == "code-edit"


def test_multiple_targets_keep_policy_order():
    plan = plan_dispatch(
        [("a", "one"), ("b", "two"), ("c", "three")],
        "code-edit",
        policy_for("code-edit", ["c/three", "b/two"]),
        enabled=True,
    )

    ordered = apply_plan(
        [_Candidate(p, m) for p, m in [("a", "one"), ("b", "two"), ("c", "three")]],
        plan,
    )

    assert [repr(c) for c in ordered] == ["c/three", "b/two", "a/one"]
    assert plan.rank[("c", "three")] == 0
    assert plan.rank[("b", "two")] == 1


def test_unmatched_candidates_keep_their_relative_order():
    plan = plan_dispatch(
        [("a", "one"), ("b", "two"), ("c", "three")],
        "code-edit",
        policy_for("code-edit", ["c/three"]),
        enabled=True,
    )

    ordered = apply_plan(
        [_Candidate(p, m) for p, m in [("a", "one"), ("b", "two"), ("c", "three")]],
        plan,
    )

    assert [repr(c) for c in ordered] == ["c/three", "a/one", "b/two"]


def test_apply_plan_never_adds_or_drops_candidates():
    candidates = [_Candidate("a", "one"), _Candidate("b", "two")]
    plan = plan_dispatch(
        [("a", "one"), ("b", "two")],
        "code-edit",
        policy_for("code-edit", ["b/two"]),
        enabled=True,
    )

    ordered = apply_plan(candidates, plan)

    assert len(ordered) == 2
    assert set(map(repr, ordered)) == set(map(repr, candidates))


def test_apply_plan_with_empty_rank_preserves_order():
    candidates = [_Candidate("a", "one"), _Candidate("b", "two")]
    plan = plan_dispatch(candidates_pairs(candidates), "code-edit", RoutingPolicy(), enabled=True)

    assert apply_plan(candidates, plan) == candidates


def candidates_pairs(candidates):
    return [(c.provider, c.model) for c in candidates]


# ---------------------------------------------------------------------------
# Decision metadata
# ---------------------------------------------------------------------------


def test_router_hook_reads_the_policy_next_to_its_config(tmp_path, monkeypatch):
    """The wiring path: config-dir policy file + env flag, no request served."""
    import yaml

    from proxy_app.router_core import RouterCore
    from proxy_app.routing.request_features import TaskClass

    config_file = tmp_path / "router_config.yaml"
    config_file.write_text(yaml.safe_dump({"free_only_mode": True}))
    (tmp_path / "routing_policy.yaml").write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "categories": {"code-edit": {"targets": ["openai/gpt"]}},
            }
        )
    )
    router = RouterCore(str(config_file))

    class _Features:
        task_class = TaskClass.CODE_EDIT

    candidates = [_Candidate("groq", "llama"), _Candidate("openai", "gpt")]

    monkeypatch.setenv(POLICY_DISPATCH_ENV, "0")
    assert router._plan_policy_dispatch(candidates, _Features()) is None

    monkeypatch.setenv(POLICY_DISPATCH_ENV, "1")
    plan = router._plan_policy_dispatch(candidates, _Features())

    assert plan is not None
    assert plan.changed is True
    assert plan.resolved_target == "openai/gpt"


def test_metadata_carries_identifiers_only():
    plan = plan_dispatch(
        [("groq", "llama-3.3"), ("openai", "gpt")],
        "code-edit",
        policy_for("code-edit", ["openai/gpt"]),
        enabled=True,
    )

    metadata = plan.metadata()

    assert metadata["prompt_category"] == "code-edit"
    assert metadata["policy_target"] == "openai/gpt"
    assert metadata["resolved_target"] == "openai/gpt"
    assert metadata["decision_reason"] == REASON_APPLIED
    for value in metadata.values():
        assert " " not in value
