"""Hermetic checks for mantis multiple-choice scoring."""

import pytest

from lmms_eval.tasks.mantis.utils import get_prediction

_OPTIONS = ["cat", "basketball", "dog", "tree"]


@pytest.mark.parametrize(
    "response",
    [
        "Based on the images, basketball.",
        "Comparing image 1 with image 2, I cannot tell.",
        "As shown in the images, I cannot tell.",
        "Doing so is not possible.",
        "Answer: Based on the images, I cannot tell.",
    ],
)
def test_reply_naming_no_option_gets_no_letter(response: str) -> None:
    for ref in "ABCD":
        result = get_prediction("multi-choice", response, ref, _OPTIONS)
        assert result["correct"] is False
        assert result["parsed_answer"] == response


@pytest.mark.parametrize("response", ["C", "(C)", "c.", "1. (C)", "1) C", "1: C", "1 - (C)", "1 (C)", "1、(C)", "C是正确的", "dog"])
def test_reply_naming_the_option_is_credited(response: str) -> None:
    assert get_prediction("multi-choice", response, "C", _OPTIONS)["correct"] is True


@pytest.mark.parametrize("response", ["Dog", "dog.", "  Dog. ", "Answer: Dog", "Final Answer: dog.", "The answer is dog"])
def test_option_text_matches_ignoring_case_and_end_punctuation(response: str) -> None:
    assert get_prediction("multi-choice", response, "C", _OPTIONS)["correct"] is True
    for ref in "ABD":
        assert get_prediction("multi-choice", response, ref, _OPTIONS)["correct"] is False


@pytest.mark.parametrize("response", ["I don't think the answer is dog", "cat or dog", "It is not a dog.", "Answer: not dog", "dogs", ".", ""])
def test_option_text_inside_a_longer_reply_is_not_credited(response: str) -> None:
    for ref in "ABCD":
        assert get_prediction("multi-choice", response, ref, _OPTIONS)["correct"] is False
