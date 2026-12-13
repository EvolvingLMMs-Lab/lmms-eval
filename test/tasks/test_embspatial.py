import pytest

from lmms_eval.tasks.embspatial.utils import embspatial_process_results


def _doc(answer: int) -> dict:
    return {
        "question_id": "q0",
        "question": "How is the lamp positioned relative to the table?",
        "answer_options": ["left", "right", "above", "below"],
        "answer": answer,
        "relation": "above",
        "data_source": "scannet",
    }


def _is_correct(answer: int, reply: str) -> bool:
    return embspatial_process_results(_doc(answer), [reply])["embspatial_acc"]["is_correct"]


@pytest.mark.parametrize(
    ("reply", "answer"),
    [
        ("C", 2),
        ("(C)", 2),
        ("C.", 2),
        ("C) above", 2),
        ("The answer is C.", 2),
        ("Answer: B", 1),
        ("B, because the lamp is above", 1),
        ("B - left", 1),
        ("C; above", 2),
        ("C \u2013 above", 2),
        ("C\u2014above", 2),
        ("C above", 2),
    ],
)
def test_stated_letter_is_credited(reply: str, answer: int) -> None:
    assert _is_correct(answer, reply)


@pytest.mark.parametrize(
    ("reply", "answer"),
    [
        # The first letter of an opening word is not the chosen option.
        ("Based on the image, C", 1),  # was read as B
        ("Above the table.", 0),  # was read as A
        ("Directly above the table.", 3),  # was read as D
        ("Clearly the lamp is above the table.", 2),  # was read as C
    ],
)
def test_first_letter_of_a_word_is_not_an_answer(reply: str, answer: int) -> None:
    assert not _is_correct(answer, reply)
