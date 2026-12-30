"""A Korean or Japanese copula after the declared letter, with or without a space or bold text."""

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
    "response",
    [
        "정답은 **B**입니다.",
        "정답은 **B** 입니다.",
        "정답은 (B)입니다.",
        "정답은 **(B)**입니다.",
        "정답은 **B: 고양이**입니다.",
        "정답은 **B. 고양이** 입니다.",
        "그림에는 고양이가 있습니다.\n\n따라서 정답은 **B**입니다.",
        "정답은 **A**입니다. 다시 보면 정답은 **B**입니다.",
        "答えは **B** です。",
        "答えは**B**です。",
    ],
)
def test_the_copula_may_follow_the_closing_wrapper(response):
    assert extract_final_mcq_answer(response, ABCD) == "B"
    assert extract_mcq_answer(response, ABCD) == "B"


@pytest.mark.parametrize(
    "response, final, short",
    [
        # A word that only starts with the copula is not the copula: unchanged.
        ("정답은 B 입니다만 C일 수도 있습니다", "", "B"),
        ("정답은 B입니다만", "", ""),
        ("정답은 **B**입니다만", "", ""),
        ("정답은 **B**와 **C**입니다.", "", ""),
        ("정답은 **B**가 아닙니다.", "", ""),
        # Other Korean words after the letter still make it a phrase: unchanged.
        ("정답은 B 고양이", "", "B"),
    ],
)
def test_other_words_after_the_letter_are_read_as_before(response, final, short):
    assert extract_final_mcq_answer(response, ABCD) == final
    assert extract_mcq_answer(response, ABCD) == short


@pytest.mark.parametrize(
    "response, expected",
    [
        # The last declaration wins when the copula follows the space, as without it.
        ("정답은 B 입니다. 따라서 최종 정답은 C 입니다.", "C"),
        ("答えは B です。しかし、答えは C です。", "C"),
        # The copula ends the declaration, so the explanation after it is not part of the answer.
        ("答えは B です。理由は…", "B"),
        ("정답은 B 입니다. 그 이유는 C가 아니기 때문입니다.", "B"),
    ],
)
def test_last_declaration_wins_with_a_spaced_copula(response, expected):
    assert extract_final_mcq_answer(response, ABCD) == expected


def test_seedbench_ko_scores_the_letter_not_the_first_character():
    # ``seedbench_ko`` falls back to the first character of the reply when the parser returns "".
    from lmms_eval.tasks.seedbench.ko_utils import seed_process_result

    doc = {"answer": "B", "data_type": "image", "question_id": "q"}
    scored = seed_process_result(doc, ["정답은 B 입니다."])["seed_image"]
    assert scored["pred"] == "B"
