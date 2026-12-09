"""The evaluator anchor set (#1459).

The anchors are only worth having if they stay held out, so these tests pin the
properties that make them independent: the set's size, that every label names a
real task class and a chain that exists, and that no anchor prompt also appears
in the optimisation corpus. They deliberately do not assert a particular
classifier agreement: that is a measurement, and tuning it here would turn the
held-out set into another training corpus.
"""

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import anchor_set  # noqa: E402


def test_shipped_anchor_set_is_valid():
    entries = anchor_set.load_anchors()

    assert anchor_set.validate(entries) == []
    assert anchor_set.MIN_ANCHORS <= len(entries) <= anchor_set.MAX_ANCHORS


def test_every_task_class_has_at_least_one_anchor():
    entries = anchor_set.load_anchors()
    covered = {entry["category"] for entry in entries}

    assert covered == anchor_set.TASK_CLASS_VALUES


def test_anchor_prompts_are_not_in_the_optimisation_corpus():
    entries = anchor_set.load_anchors()
    corpus = {
        anchor_set.normalise_prompt(json.loads(line)["prompt"])
        for line in (REPO_ROOT / "tests" / "fixtures" / "golden_routing.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    }

    overlap = [e["id"] for e in entries if anchor_set.normalise_prompt(e["prompt"]) in corpus]
    assert overlap == []


def test_a_corpus_copy_is_rejected_as_not_held_out(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        json.dumps({"id": "c1", "category": "short-qa", "prompt": "What is a mutex?"}) + "\n",
        encoding="utf-8",
    )
    entries = anchor_set.load_anchors()
    entries.append(
        {
            "id": "anchor-leak",
            "prompt": "what  IS a mutex?",
            "category": "short-qa",
            "chain": ["chat-fast"],
            "why": "reworded copy of a corpus prompt",
        }
    )

    problems = anchor_set.validate(entries, corpus=corpus)

    assert any("held out" in problem for problem in problems)


def test_unknown_task_class_is_an_error(tmp_path):
    path = tmp_path / "anchors.jsonl"
    path.write_text(
        json.dumps({"id": "a", "prompt": "x", "category": "nope", "chain": ["chat-fast"], "why": "w"})
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(anchor_set.AnchorSetError):
        anchor_set.load_anchors(path)


def test_chain_must_name_a_real_virtual_model():
    entries = anchor_set.load_anchors()
    entries[0] = {**entries[0], "chain": ["not-a-virtual-model"]}

    problems = anchor_set.validate(entries)

    assert any("not a virtual model" in problem for problem in problems)


def test_set_size_is_bounded():
    entries = anchor_set.load_anchors()[: anchor_set.MIN_ANCHORS - 1]
    entries = [{**e, "prompt": e["prompt"] + f" ({i})"} for i, e in enumerate(entries)]

    problems = anchor_set.validate(entries)

    assert any("expected 20-40" in problem for problem in problems)


def test_score_reports_agreement_and_chain_match_without_gating():
    entries = anchor_set.load_anchors()
    policy = anchor_set.load_routing_policy(anchor_set.DEFAULT_POLICY)

    result = anchor_set.score(entries, policy)

    assert result["anchors"] == len(entries)
    assert 0.0 <= result["classifier_agreement"] <= 1.0
    assert 0.0 <= result["chain_match"] <= 1.0
    assert len(result["rows"]) == len(entries)
    # The shipped policy is empty by design, so no category can match a chain.
    assert result["chain_match"] == 0.0
