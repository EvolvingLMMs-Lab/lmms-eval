"""VLMs Are Biased: read the count in the curly brackets that the prompts ask for.

The counting prompts end with "Answer with a number in curly brackets, e.g., {9}."
A reply that states the count after some words must be read from the brackets, as
the benchmark's own evaluation/score.py does, not from every digit in the reply.
"""

import pytest

from lmms_eval.tasks.vlms_are_biased import utils


def score(response, ground_truth="10", expected_bias="9", topic="Game Boards"):
    doc = {"ground_truth": ground_truth, "expected_bias": expected_bias, "topic": topic}
    return utils.vlms_are_biased_process_results(doc, [response])


@pytest.mark.parametrize(
    "response",
    [
        "{10}",
        "{10}.",
        "Answer: {10}",
        "There are 10 rows. {10}",
        "The grid has 9 columns and {10} rows.",
        "Counting from row 1 to row 10, the answer is {10}.",
        "{9} ... on a second look, {10}",
    ],
)
def test_count_in_brackets_is_read_after_other_numbers(response):
    assert score(response)["accuracy"]["score"] == 1.0
    assert score(response)["bias_ratio"]["score"] == 0.0


@pytest.mark.parametrize("response", ["{9}", "A standard Sudoku has 9 rows, so {9}.", "There are 10 rows? No: {9}"])
def test_biased_count_in_brackets_is_read_after_other_numbers(response):
    assert score(response)["accuracy"]["score"] == 0.0
    assert score(response)["bias_ratio"]["score"] == 1.0


@pytest.mark.parametrize("response, accuracy", [("10", 1.0), ("10.", 1.0), ("9", 0.0), ("ten", 0.0), ("", 0.0)])
def test_reply_without_brackets_is_scored_as_before(response, accuracy):
    assert score(response)["accuracy"]["score"] == accuracy


def test_bracketed_count_helper():
    assert utils._bracketed_count("There are 3 legs in {4} and 5 in {6, 7}") == "6"
    assert utils._bracketed_count("{four}") == ""
    assert utils._bracketed_count("4") == ""


@pytest.mark.parametrize("response, accuracy", [("{Yes}", 1.0), ("Yes", 1.0), ("{No}", 0.0), ("The lines differ. {No}", 0.0)])
def test_yes_no_questions_are_unchanged(response, accuracy):
    assert score(response, ground_truth="Yes", expected_bias="No", topic="Optical Illusion")["accuracy"]["score"] == accuracy
