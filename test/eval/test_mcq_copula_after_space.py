"""A Korean or Japanese copula after the declared letter, with or without a space."""

import pytest

from lmms_eval.tasks._task_utils.mcq_extract import extract_final_mcq_answer, extract_mcq_answer

ABCD = list("ABCD")


@pytest.mark.parametrize(
    "response, expected",
    [
        # ``정답은 B 입니다`` is as common as ``정답은 B입니다``. The copula after the space
        # was read like the word after ``the answer is a ...``, so the answer was dropped.
        ("정답은 B 입니다.", "B"),
        ("정답은 B 입니다", "B"),
        ("답은 C 입니다.", "C"),
        ("答えは B です。", "B"),
        # Attached copula, as before.
        ("정답은 B입니다.", "B"),
        ("答えはBです", "B"),
    ],
)
def test_final_answer_reads_the_letter_before_the_copula(response, expected):
    assert extract_final_mcq_answer(response, ABCD) == expected
    assert extract_mcq_answer(response, ABCD) == expected


@pytest.mark.parametrize(
    "response, final, short",
    [
        # A word that only starts with the copula is not the copula: unchanged.
        ("정답은 B 입니다만 C일 수도 있습니다", "", "B"),
        ("정답은 B입니다만", "", ""),
        # Other Korean words after the letter still make it a phrase: unchanged.
        ("정답은 B 고양이", "", "B"),
    ],
)
def test_other_words_after_the_letter_are_read_as_before(response, final, short):
    assert extract_final_mcq_answer(response, ABCD) == final
    assert extract_mcq_answer(response, ABCD) == short
