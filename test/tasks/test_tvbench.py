"""Offline tests for TVBench targets and reply scoring."""

import pytest

from lmms_eval.tasks.tvbench.utils import tvbench_doc_to_target, tvbench_process_results

# Gold "4" is option A, where a stray "A" or "a" in a reply would be credited.
COUNT_DOC = {"question": "How many actions?", "answer": "4", "candidates": ["4", "3", "1", "2"]}

# Gold "cooking" is option B; its initial "C" matches option C ("dancing") if the first letter is read.
TEXT_DOC = {"question": "What action is shown?", "answer": "cooking", "candidates": ["walking", "cooking", "dancing", "jumping"]}


@pytest.mark.parametrize(
    ("answer", "candidates", "target"),
    [
        ("2", ["0", "3", "1", "2"], "D"),
        ("1", ["1", "3", "2", "0"], "A"),
        ("0", ["0", "3", "1", "2"], "A"),
        ("3", ["2", "3", "5", "4"], "B"),
        ("Sitting down.", ["Standing up.", "Sitting down."], "B"),
        ("C", ["C", "A"], "A"),
        ("1", ["2", "1"], "B"),
    ],
)
def test_target_matches_candidate_text(answer: str, candidates: list[str], target: str) -> None:
    """The target is the letter of the candidate equal to the answer, even when the answer is a number."""
    assert tvbench_doc_to_target({"answer": answer, "candidates": candidates}) == target


@pytest.mark.parametrize(
    "reply",
    ["A", "(A)", "A. 4", "Answer: A", "4", "4.", "Answer: 4", "a", "(a)", "The correct answer is A.", "Option A", "**A**", "I think the answer is A.", "There were a total of 4."],
)
def test_correct_count_reply_is_credited(reply: str) -> None:
    """A reply naming the gold option by letter or by its whole number is credited."""
    assert tvbench_process_results(COUNT_DOC, [reply]) == {"tvbench_acc": 1.0}


@pytest.mark.parametrize("reply", ["Answer: 3", "There were a total of 3.", "Answer: A total of 3.", "14", "-4", "4.7", "B", "3", "In the video, a man jumps 3 times.", "The person performs a sequence of 3 actions.", "A man jumps 3 times."])
def test_wrong_count_reply_is_not_credited(reply: str) -> None:
    """A wrong count is not credited through the A of Answer, the article a, or a partial number match."""
    assert tvbench_process_results(COUNT_DOC, [reply]) == {"tvbench_acc": 0.0}


@pytest.mark.parametrize("reply", ["The answer is a 3.", "A 3", "a 3", "A 3-second clip shows 3.", "3-4", "3.5 and 4", "4 or 3.5", "between 4-5"])
def test_article_before_a_number_and_ranges_are_not_credited(reply: str) -> None:
    """An article before a number is not option A, and a range or a decimal gives no whole-number answer."""
    assert tvbench_process_results(COUNT_DOC, [reply]) == {"tvbench_acc": 0.0}


@pytest.mark.parametrize("reply", ["The answer is a 4", "Answer: a 4.", "It is 4 times."])
def test_whole_number_after_an_article_is_still_credited(reply: str) -> None:
    """The gold count is still credited by its number when the reply has no letter."""
    assert tvbench_process_results(COUNT_DOC, [reply]) == {"tvbench_acc": 1.0}


@pytest.mark.parametrize(
    "reply",
    [
        "B",
        "(B)",
        "[B]",
        "b",
        "B. cooking",
        "**B**",
        "Option B",
        "The answer is B.",
        "Based on the video, B",
        "A person is in the kitchen, so the answer is B.",
        "Cooking",
        "cooking.",
        "Clearly cooking.",
        "Definitely cooking.",
        "A person is cooking.",
        "The person is cooking in a kitchen.",
    ],
)
def test_correct_text_reply_is_credited(reply: str) -> None:
    """Non-count replies are credited by stated option letter or unique candidate text, not opening letters or articles."""
    assert tvbench_process_results(TEXT_DOC, [reply]) == {"tvbench_acc": 1.0}


@pytest.mark.parametrize(
    "reply",
    [
        "C",
        "Dancing",
        "Based on the video, C",
        "Both images show dancing.",
        "Because they are jumping.",
        "A person is dancing.",
        "A person is walking, so the answer is D.",
        "Walking and cooking.",
    ],
)
def test_wrong_text_reply_is_not_credited(reply: str) -> None:
    """Wrong replies are not credited through an opening word's first letter or an article 'A'."""
    assert tvbench_process_results(TEXT_DOC, [reply]) == {"tvbench_acc": 0.0}


@pytest.mark.parametrize(
    "reply",
    [
        "B is correct",
        "B the man opens the door",
        "The answer is B because the man cooks",
        "B was shown",
        "It's B",
    ],
)
def test_stated_letter_followed_by_prose_is_credited(reply: str) -> None:
    """Only the article "A" is refused when a word follows; B and later letters are read as stated."""
    assert tvbench_process_results(TEXT_DOC, [reply]) == {"tvbench_acc": 1.0}
