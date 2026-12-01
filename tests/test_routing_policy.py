"""Tests for src/proxy_app/routing/routing_policy.py - task-board #1412.

The meta-loop may rewrite ``config/routing_policy.yaml`` unattended, so the
loader's only real job is to be unbreakable: every bad input must come back as
"no policy" (use the default chain) and never as an exception.

Run: python -m pytest tests/test_routing_policy.py -q
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from proxy_app.routing import routing_policy as rp  # noqa: E402
from proxy_app.routing.request_features import TaskClass  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SHIPPED_POLICY = REPO_ROOT / "config" / "routing_policy.yaml"


def _parse(data):
    return rp.parse_routing_policy(data, source="test")


# ---------------------------------------------------------------------------
# Schema contract
# ---------------------------------------------------------------------------


def test_known_categories_match_task_class():
    """A category the classifier cannot produce is a dead config key."""
    assert set(rp.KNOWN_CATEGORIES) == {c.value for c in TaskClass}


def test_shipped_default_is_empty_and_changes_nothing():
    """The committed file must be inert: no targets, no routing change."""
    policy = rp.load_routing_policy(str(SHIPPED_POLICY))
    assert policy.reason == rp.REASON_LOADED
    assert policy.is_empty
    assert policy.categories == {}


def test_valid_policy_preserves_target_order():
    policy = _parse(
        {
            "version": 1,
            "categories": {"code-gen": {"targets": ["first/model", "second/model"]}},
        }
    )
    assert [t.target for t in policy.targets_for("code-gen")] == ["first/model", "second/model"]
    assert not policy.is_empty


def test_bare_string_and_list_shorthands():
    policy = _parse(
        {"version": 1, "categories": {"greeting": "fast/model", "short-qa": ["a/m", "b/m"]}}
    )
    assert [t.target for t in policy.targets_for("greeting")] == ["fast/model"]
    assert [t.target for t in policy.targets_for("short-qa")] == ["a/m", "b/m"]


def test_category_level_meta_applies_to_targets_without_their_own():
    policy = _parse(
        {
            "version": 1,
            "categories": {
                "reasoning": {
                    "targets": ["plain/model", {"target": "own/model", "max_tokens": 512}],
                    "max_tokens": 2048,
                    "latency_hint": "high",
                }
            },
        }
    )
    plain, own = policy.targets_for("reasoning")
    assert (plain.max_tokens, plain.latency_hint) == (2048, "high")
    assert own.max_tokens == 512, "per-target max_tokens wins over the category default"
    assert own.latency_hint == "high"


def test_unknown_category_is_ignored_not_fatal():
    policy = _parse(
        {
            "version": 1,
            "categories": {
                "coder": ["x/y"],  # not a TaskClass value
                "short-qa": ["a/m"],
            },
        }
    )
    assert policy.reason == rp.REASON_LOADED
    assert set(policy.categories) == {"short-qa"}


def test_category_lookup_is_case_and_whitespace_tolerant():
    policy = _parse({"version": 1, "categories": {"  Code-Gen ": ["a/m"]}})
    assert policy.targets_for("code-gen")
    assert policy.targets_for("CODE-GEN")
    assert policy.targets_for("unknown-category") == ()
    assert policy.targets_for(None) == ()


# ---------------------------------------------------------------------------
# Bounded input: hostile or accidental values are clamped, not obeyed
# ---------------------------------------------------------------------------


def test_targets_are_capped_and_long_names_rejected():
    many = [f"p{i}/m" for i in range(50)]
    policy = _parse({"version": 1, "categories": {"code-gen": many}})
    assert len(policy.targets_for("code-gen")) == rp.MAX_TARGETS_PER_CATEGORY

    too_long = "x" * (rp.MAX_TARGET_LENGTH + 1)
    policy = _parse({"version": 1, "categories": {"code-gen": [too_long, "ok/m"]}})
    assert [t.target for t in policy.targets_for("code-gen")] == ["ok/m"]


def test_bad_entries_are_skipped_not_fatal():
    policy = _parse(
        {
            "version": 1,
            "categories": {
                "code-gen": [None, 42, "", "   ", {"max_tokens": 10}, "real/model"],
            },
        }
    )
    assert [t.target for t in policy.targets_for("code-gen")] == ["real/model"]


@pytest.mark.parametrize("raw", [True, False, -1, 0, rp.MAX_TOKENS_CEILING + 1, "2048", None])
def test_max_tokens_coercion_rejects_nonsense(raw):
    policy = _parse(
        {"version": 1, "categories": {"code-gen": {"targets": ["a/m"], "max_tokens": raw}}}
    )
    assert policy.targets_for("code-gen")[0].max_tokens is None


def test_latency_hint_is_truncated():
    policy = _parse(
        {
            "version": 1,
            "categories": {"code-gen": {"targets": ["a/m"], "latency_hint": "h" * 200}},
        }
    )
    assert len(policy.targets_for("code-gen")[0].latency_hint) == 32


def test_non_string_keys_are_ignored():
    policy = _parse({"version": 1, "categories": {7: ["a/m"], "code-gen": ["b/m"]}})
    assert set(policy.categories) == {"code-gen"}


# ---------------------------------------------------------------------------
# Empty-safe fallbacks: these are the paths that keep the gateway serving
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "data, reason",
    [
        (None, rp.REASON_INVALID),
        ("not-a-mapping", rp.REASON_INVALID),
        (["version", 1], rp.REASON_INVALID),
        ({"version": 1, "categories": ["code-gen"]}, rp.REASON_INVALID),
        ({"version": 2, "categories": {"code-gen": ["a/m"]}}, rp.REASON_VERSION),
        ({"version": "1", "categories": {"code-gen": ["a/m"]}}, rp.REASON_VERSION),
        ({"version": True, "categories": {"code-gen": ["a/m"]}}, rp.REASON_VERSION),
    ],
)
def test_bad_documents_fall_back_to_the_empty_policy(data, reason):
    policy = _parse(data)
    assert policy.is_empty
    assert policy.reason == reason


def test_categories_null_is_treated_as_empty():
    policy = _parse({"version": 1, "categories": None})
    assert policy.reason == rp.REASON_LOADED
    assert policy.is_empty


def test_missing_file_is_empty_and_not_an_error(tmp_path):
    policy = rp.load_routing_policy(str(tmp_path / "nope.yaml"))
    assert policy.is_empty
    assert policy.reason == rp.REASON_MISSING


def test_empty_document_is_valid_and_inert(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    policy = rp.load_routing_policy(str(path))
    assert policy.reason == rp.REASON_LOADED
    assert policy.is_empty


def test_malformed_yaml_never_raises(tmp_path):
    path = tmp_path / "broken.yaml"
    path.write_text("version: 1\ncategories: [unclosed\n", encoding="utf-8")
    policy = rp.load_routing_policy(str(path))
    assert policy.is_empty
    assert policy.reason in {rp.REASON_LOADED, rp.REASON_INVALID}


def test_env_override_selects_the_file(tmp_path, monkeypatch):
    path = tmp_path / "policy.yaml"
    path.write_text(
        "version: 1\ncategories:\n  greeting:\n    - slow/model\n", encoding="utf-8"
    )
    monkeypatch.setenv("ROUTING_POLICY_PATH", str(path))
    policy = rp.load_routing_policy()
    assert [t.target for t in policy.targets_for("greeting")] == ["slow/model"]


def test_empty_policy_object_answers_every_category():
    assert rp.EMPTY_POLICY.targets_for("code-gen") == ()
    assert rp.EMPTY_POLICY.is_empty
