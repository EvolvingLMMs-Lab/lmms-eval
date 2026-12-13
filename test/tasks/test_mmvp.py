import pytest

from lmms_eval.tasks.mmvp.utils import mmvp_process_results


def _doc(question: str, options: str, answer: str) -> dict:
    return {"Index": 1, "Question": question, "Options": options, "Correct Answer": answer}


WINGS = ("Are the butterfly's wings closer to being open or closed?", "(a) Open (b) Closed")
DOG = ("Is the dog facing left or right from the camera's perspective?", "(a) Left (b) Right")
BUS = ("Is the school bus driving towards or away from the camera?", "(a) Towards the camera (b) Away from the camera")
KEY = ('Can you see the key "Z" in the image?', "(a) Yes (b) No")
CORN = ("Is the image more likely of a single ear of corn or multiple ears", "(a) Single (b) Multiple")


def _is_correct(question: tuple, answer: str, reply: str) -> bool:
    return mmvp_process_results(_doc(*question, answer), [reply])["mmvp_accuracy"]["is_correct"]


@pytest.mark.parametrize(
    ("reply", "answer"),
    [
        ("A", "(a)"),
        ("(a)", "(a)"),
        ("b.", "(b)"),
        ("B. Closed", "(b)"),
        ("B) Closed", "(b)"),
        ("B - Closed", "(b)"),
        ("B, the wings are closed", "(b)"),
        ("B closed", "(b)"),
        ("b - closed", "(b)"),
        ("A: Open", "(a)"),
        ("Open, A", "(a)"),
        ("Closed (B)", "(b)"),
        ("I think B", "(b)"),
        ("Answer: B", "(b)"),
        ("The answer is (b).", "(b)"),
        ("Option B", "(b)"),
        ("A open", "(a)"),
        ("A Open.", "(a)"),
        ("closed (b)", "(b)"),
    ],
)
def test_stated_letter_is_credited(reply: str, answer: str) -> None:
    assert _is_correct(WINGS, answer, reply)


@pytest.mark.parametrize(
    ("question", "reply", "answer"),
    [
        # Each reply picks the other option in words, yet was credited.
        # A word ending in "a" or "b", or the article "a", is not the chosen option.
        (BUS, "Away from the camera", "(a)"),  # was read as A ("camera")
        (KEY, "No, it is a different key.", "(a)"),  # was read as A ("a different")
        (CORN, "It is a pile of multiple ears.", "(a)"),  # was read as A ("a pile")
        # The first letter of a reply is not the chosen option.
        (WINGS, "Both wings are open.", "(b)"),  # was read as B
        (DOG, "A dog is looking to the right.", "(a)"),  # was read as A
        # Naming both letters is not a choice.
        (WINGS, "A or B", "(a)"),  # was read as A
    ],
)
def test_letter_inside_prose_is_not_an_answer(question: tuple, reply: str, answer: str) -> None:
    assert not _is_correct(question, answer, reply)
