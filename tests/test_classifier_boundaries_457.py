"""Regression tests for the classifier boundary bugs in #457.

Found by the held-out anchor set (#1459). These tests are written from the
bug reports and general principles, deliberately NOT derived from the anchors,
so the anchor set stays a held-out measurement.

  - `_CODE_KW_RE` had no trailing word boundary, so "default" matched "def",
    "classification" matched "class", "letter" matched "let".
  - `_EDIT_VERB_RE` matched "why (does|is|are)", so every causal question was
    classified as a code edit.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from proxy_app.routing.request_features import (  # noqa: E402
    TaskClass,
    extract_request_features,
)


def _classify(text):
    body = {"messages": [{"role": "user", "content": text}]}
    return extract_request_features(body).task_class


def test_default_is_not_a_def_keyword():
    # "default" contains "def" without a boundary fix.
    assert _classify(
        "what port does postgres listen on by default?"
    ) == TaskClass.SHORT_QA


def test_classification_is_not_a_class_keyword():
    assert _classify(
        "what is the standard classification for a DNS A record?"
    ) != TaskClass.CODE_GEN


def test_letter_is_not_a_let_keyword():
    assert _classify(
        "how many letters are in the word banana?"
    ) != TaskClass.CODE_GEN


def test_why_question_without_code_is_not_a_code_edit():
    assert _classify(
        "why does a growing connection pool sometimes lower throughput?"
    ) != TaskClass.CODE_EDIT


def test_why_question_with_code_is_still_a_code_edit():
    assert _classify(
        "why does this function return None? def f(): return None"
    ) == TaskClass.CODE_EDIT


def test_real_edit_verbs_still_win():
    assert _classify(
        "fix the bug in this function"
    ) == TaskClass.CODE_EDIT


def test_real_code_generation_still_wins():
    assert _classify(
        "write a python function to parse a csv file"
    ) == TaskClass.CODE_GEN
