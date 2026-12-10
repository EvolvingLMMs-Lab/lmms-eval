"""V*-Bench reads the option a reply states, not a letter at the edge of a word."""

import pytest

from lmms_eval.tasks.vstar_bench.utils import extract_answer_letter, vstar_option_letters, vstar_process_results

FOUR = "What is the color of the umbrella? (A) red (B) blue (C) white (D) black"
TWO = "Is the cup on the left or right side of the plate? (A) left (B) right"


def _doc(text=FOUR, label="A"):
    return {"question_id": 0, "text": text, "label": label, "category": "direct_attributes"}


def _score(reply, text=FOUR, label="A"):
    return vstar_process_results(_doc(text, label), [reply])["vstar_overall_acc"]["score"]


@pytest.mark.parametrize(
    "reply",
    [
        "Based on the image, the umbrella is red.",  # was read as "B"
        "Clearly the umbrella is red.",  # was read as "C"
        "Definitely red.",  # was read as "D"
        "The cat is next to the bed.",  # "bed." was read as "D"
        "It is a dark red.",  # "red." was read as "D"
        "The object is a tea cup.",  # "a tea" was read as "A"
        "A dog is on the left side",  # the article "A" was read as "A"
    ],
)
def test_words_that_start_or_end_with_an_option_letter_name_no_option(reply):
    assert extract_answer_letter(reply) is None
    for label in "ABCD":
        assert _score(reply, label=label) == 0.0


@pytest.mark.parametrize(
    ("reply", "letter"),
    [
        ("B", "B"),
        ("B.", "B"),
        ("(C) white", "C"),
        ("C) white", "C"),
        ("The answer is D.", "D"),
        ("Answer: A", "A"),
        ("The umbrella in the picture looks white, so I pick (C) here", "C"),
    ],
)
def test_stated_options_are_still_read(reply, letter):
    assert extract_answer_letter(reply) == letter
    assert _score(reply, label=letter) == 1.0


def test_two_option_questions_only_accept_offered_letters():
    assert vstar_option_letters(_doc(TWO)) == ["A", "B"]
    assert vstar_option_letters(_doc(FOUR)) == ["A", "B", "C", "D"]
    # "(C)" is not an option of a two-option question.
    assert _score("C", text=TWO, label="B") == 0.0
    assert _score("(B) right", text=TWO, label="B") == 1.0


def test_several_parenthesized_options_are_ambiguous():
    assert extract_answer_letter("It could be (A) or maybe (B), hard to say") is None


def test_empty_and_missing_replies_score_zero():
    assert _score("") == 0.0
    assert vstar_process_results(_doc(), [])["vstar_overall_acc"]["score"] == 0.0


@pytest.mark.parametrize(
    "reply",
    [
        "The answer is C.",  # C is not offered by a two-option question
        "Answer: C",
        "(C)",
        "Option A is wrong; the answer is C.",  # the rejected option A is not the pick
        "Option A is wrong.",
        "Option B isn't right.",
    ],
)
def test_two_option_questions_do_not_credit_an_unoffered_or_rejected_letter(reply):
    assert extract_answer_letter(reply, ["A", "B"]) is None
    for label in "AB":
        assert _score(reply, text=TWO, label=label) == 0.0


def test_a_rejected_option_does_not_hide_the_declared_answer():
    assert extract_answer_letter("Option A is wrong; the answer is C.") == "C"
    assert extract_answer_letter("Option A is not correct. Option C is correct.") == "C"
    assert extract_answer_letter("The answer is B because option A is wrong.") == "B"
