import pytest

from lmms_eval.tasks.blink.utils import blink_process_results


def _is_correct(answer: str, reply: str, num_choices: int = 4) -> bool:
    doc = {"idx": "val_Counting_1", "answer": answer, "choices": [str(n) for n in range(num_choices)], "sub_task": "Counting"}
    return blink_process_results(doc, [reply])["blink_acc"]["is_correct"]


@pytest.mark.parametrize(
    ("reply", "answer"),
    [
        ("B", "(B)"),
        ("(B)", "(B)"),
        ("B.", "(B)"),
        ("(B) 2", "(B)"),
        ("B) 2", "(B)"),
        ("The correct answer is (B).", "(B)"),
        ("There are two birds, so I pick (B).", "(B)"),
        ("B, two birds", "(B)"),
        ("B - 2", "(B)"),
        ("B; 2", "(B)"),
        ("B \u2013 2", "(B)"),
        ("B\u20142", "(B)"),
        ("B two birds", "(B)"),
    ],
)
def test_stated_letter_is_credited(reply: str, answer: str) -> None:
    assert _is_correct(answer, reply)


@pytest.mark.parametrize(
    ("reply", "answer"),
    [
        # The first letter of an opening word is not the chosen option.
        ("Based on the image, C", "(B)"),  # was read as B
        ("Both images show the same style.", "(B)"),  # was read as B
        ("A dog is on the left.", "(A)"),  # was read as A
        ("Clearly the second one.", "(C)"),  # was read as C
        ("Definitely three.", "(D)"),  # was read as D
    ],
)
def test_first_letter_of_a_word_is_not_an_answer(reply: str, answer: str) -> None:
    assert not _is_correct(answer, reply)
