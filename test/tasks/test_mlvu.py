"""MLVU scoring reads the option letters each doc offers.

MLVU_Test rows have six candidates (A-F); MLVU_dev rows have four (A-D).
The docs below copy the shape of real rows; no data or video is loaded.
"""

import pytest

from lmms_eval.tasks.mlvu.utils import (
    extract_characters_regex,
    mlvu_aggregate_results_dev,
    mlvu_aggregate_results_test,
    mlvu_process_results,
)

TEST_CANDIDATES = ["Fighting", "Shoplifting", "Arrest", "Normal", "Shooting", "Vandalism"]
DEV_CANDIDATES = ["Delivers a product", "Shakes the woman's hand", "Takes the woman's credit card", "Points at something on the screen"]


def _doc(candidates, answer, task_type="anomaly_reco"):
    options = "".join(f"\n({chr(ord('A') + index)}) {text}" for index, text in enumerate(candidates))
    return {"question": "What happens in the video?" + options, "candidates": candidates, "answer": answer, "task_type": task_type}


def _pred(doc, response):
    return mlvu_process_results(doc, [response])["mlvu_percetion_score"]["pred_answer"]


@pytest.mark.parametrize("response", ["E", "E) Shooting", "(E) Shooting", "The answer is E."])
def test_test_split_credits_option_e(response):
    assert _pred(_doc(TEST_CANDIDATES, "E"), response) == "E"


@pytest.mark.parametrize("response", ["F", "F) Vandalism", "(F) Vandalism", "Answer: F"])
def test_test_split_credits_option_f(response):
    assert _pred(_doc(TEST_CANDIDATES, "F"), response) == "F"


def test_test_split_rejects_letter_past_last_option():
    assert _pred(_doc(TEST_CANDIDATES, "F"), "G") == ""


def test_test_split_perfect_answers_score_100():
    """One correct answer per task type, golds cycling A-F, aggregates to 100."""
    task_types = ["anomaly_reco", "count", "ego", "needleQA", "order", "plotQA", "sportsQA", "topic_reasoning", "tutorialQA"]
    docs = [_doc(TEST_CANDIDATES, "ABCDEF"[index % 6], task_type) for index, task_type in enumerate(task_types)]
    results = [mlvu_process_results(doc, [f"{doc['answer']}) {TEST_CANDIDATES[ord(doc['answer']) - ord('A')]}"])["mlvu_percetion_score"] for doc in docs]
    assert mlvu_aggregate_results_test(results) == 100.0


@pytest.mark.parametrize(
    ("answer", "response"),
    [("A", "A"), ("B", "B) Shakes the woman's hand"), ("C", "(C) Takes the woman's credit card"), ("D", "The answer is D.")],
)
def test_well_formed_answers_keep_their_score(answer, response):
    """A normal A-D answer scores the same on both splits."""
    for candidates in (DEV_CANDIDATES, TEST_CANDIDATES):
        assert _pred(_doc(candidates, answer), response) == answer


@pytest.mark.parametrize("response", ["E", "(E)", "The answer is E."])
def test_dev_split_still_rejects_option_e(response):
    """MLVU_dev offers four options, so E stays out of range as before."""
    assert _pred(_doc(DEV_CANDIDATES, "A"), response) == ""


def test_dev_split_perfect_answers_score_100():
    task_types = ["anomaly_reco", "count", "ego", "needle", "order", "plotQA", "topic_reasoning"]
    docs = [_doc(DEV_CANDIDATES, "ABCD"[index % 4], task_type) for index, task_type in enumerate(task_types)]
    results = [mlvu_process_results(doc, [doc["answer"]])["mlvu_percetion_score"] for doc in docs]
    assert mlvu_aggregate_results_dev(results) == 100.0


def test_extractor_without_choices_keeps_a_to_d():
    assert extract_characters_regex("B") == "B"
    assert extract_characters_regex("E") == ""
