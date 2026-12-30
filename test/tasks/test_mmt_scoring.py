"""Regression tests for the MMT and MMT-MI option fallback."""

import pytest

from lmms_eval.tasks.mmt import utils


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("Not (A) but (B).", "B"),
        ("Not (B) but (A).", "A"),
        ("I considered (B), then (A), and picked (B).", "B"),
        ("Not A but B.", "B"),
        ("I considered (A) and (B). Final answer: C", "C"),
    ],
)
def test_mmt_reads_the_last_matched_option(reply, expected):
    assert utils.parse_multi_choice_response(reply, list("ABC")) == expected


def test_mmt_does_not_credit_the_rejected_option():
    doc = {"index": 2448, "split": "TEST", "answer": "A", "A": "first", "B": "second"}
    result = utils.mmt_process_results(doc, ["Not (A) but (B)."])
    assert result["accuracy"]["overall"] == 0.0
    assert result["submission"] == {2448: "B"}


def test_mmt_keeps_random_fallback_for_unreadable_replies(monkeypatch):
    monkeypatch.setattr(utils.random, "choice", lambda choices: choices[-1])
    assert utils.parse_multi_choice_response("I don't know.", ["A", "C"]) == "C"
