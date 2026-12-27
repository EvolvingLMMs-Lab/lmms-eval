import pytest

from lmms_eval.tasks.mathkangaroo.utils import mathkangaroo_process_results


def _is_correct(answer: str, reply: str) -> bool:
    return mathkangaroo_process_results({"ground_truth": answer}, [reply])["mathkangaroo_accuracy"] == 1.0


@pytest.mark.parametrize(
    "answer, reply",
    [
        ("B", "Let's check the answer choices. 12 * 3 = 36, so the correct option is B."),
        ("B", "The answer depends on the sum 2 + 7 = 9.\n\n**Final answer: B**"),
        ("D", "To answer correctly, count the triangles in a row. That gives 7, which is D."),
        ("B", "(B) a triangle"),
        ("B", "B. There are 12 children in a class."),
        ("C", "So the answer is **D: 165**.\n\nWait, that is wrong. So the answer is **C: 160**.\n\nLet me check it at 9:20. Each hour is 30"),
        ("D", "A und C sind falsch, also ist D"),
    ],
)
def test_reads_the_stated_letter_not_a_letter_of_the_prose(answer: str, reply: str) -> None:
    assert _is_correct(answer, reply)


@pytest.mark.parametrize(
    "reply",
    [
        "To answer this, add the numbers in a row.",
        "The answer choices are not visible.",
        "We cut off a corner and get a hexagon. A side is 2 cm long.",
        "Looking at the options:\n\nA: 75\nB: 80\nC: 90\nD: 105\nE: 110\n\nPerhaps there is a typo",
    ],
)
def test_a_reply_without_an_option_is_wrong_for_every_answer(reply: str) -> None:
    assert not any(_is_correct(answer, reply) for answer in "ABCDE")


@pytest.mark.parametrize("reply", ["B", "b", "(B)", "B.", "B)", "**B**", "Answer: B", "The answer is (B).", "Option B", "\\boxed{B}", "Die richtige Antwort ist B.", "12 + 7 = 19\nB"])
def test_common_formats_still_count(reply: str) -> None:
    assert _is_correct("B", reply)
    assert not _is_correct("C", reply)
