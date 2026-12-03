"""Tests for the golden routing replay - task-board #1417.

The replay is what makes a routing proposal objectively scorable, so the
properties pinned here are: a capability mismatch is an error, a policy target
no chain can reach is an error, and classifier agreement is reported and gated
rather than silently ignored.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import replay_policy as rp  # noqa: E402
from proxy_app.routing.routing_policy import PolicyTarget, RoutingPolicy  # noqa: E402


def entry(**overrides):
    base = {
        "id": "short-qa-001",
        "category": "short-qa",
        "requires": ["text"],
        "prompt": "what time is it?",
    }
    base.update(overrides)
    return base


def test_clean_corpus_passes():
    card = rp.evaluate([entry()], min_agreement=1.0)

    assert card["ok"] is True
    assert card["errors"] == []
    assert card["classifier_agreement"] == 1.0


def test_declared_capability_must_come_from_the_prompt():
    # Claims video support the prompt does not imply -> an error, not a score.
    card = rp.evaluate(
        [entry(id="vision-x", category="vision-caption", requires=["vision"], image=False)],
        min_agreement=0.0,
    )

    assert card["ok"] is False
    assert any("does not produce" in error for error in card["errors"])


def test_policy_target_must_be_reachable():
    policy = RoutingPolicy(
        categories={"short-qa": (PolicyTarget(target="ghost/model"),)}
    )
    card = rp.evaluate(
        [entry()], policy=policy, pairs={("real", "model")}, min_agreement=0.0
    )

    assert card["ok"] is False
    assert any("is not reachable" in error for error in card["errors"])


def test_reachable_policy_target_is_accepted():
    policy = RoutingPolicy(categories={"short-qa": (PolicyTarget(target="real/model"),)})
    card = rp.evaluate(
        [entry()], policy=policy, pairs={("real", "model")}, min_agreement=1.0
    )

    assert card["ok"] is True


def test_agreement_floor_is_enforced():
    card = rp.evaluate([entry()], min_agreement=1.1)

    assert card["ok"] is False
    assert card["classifier_agreement"] == 1.0


def test_corpus_file_is_valid_jsonl_and_complete():
    entries = rp.load_corpus(rp.DEFAULT_CORPUS)

    assert len(entries) >= 15
    assert len({item["id"] for item in entries}) == len(entries)
    for item in entries:
        assert item["category"]
        assert item["requires"], "every entry must name a required capability"
        for capability in item["requires"]:
            assert capability in rp.CAPABILITY_BITS


def test_scorecard_is_json_serialisable():
    card = rp.evaluate([entry()], min_agreement=0.0)

    assert json.loads(json.dumps(card))["entries"] == 1
