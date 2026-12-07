import pytest

pytest.importorskip("math_verify")

from lmms_eval.tasks.aime.reasoning.utils import process_results

DOC = {"answer": "025", "problem": "Find the value."}


def boxed(answer):
    return f"<think>...</think><answer>\\boxed{{{answer}}}</answer>"


def test_leading_zero_answer_matches_gold():
    assert process_results(DOC, [boxed("025")])["exact_match"] == 1
    assert process_results(DOC, [boxed("26")])["exact_match"] == 0


@pytest.mark.parametrize("answer", ["$25$", "25\\%"])
def test_majority_vote_counts_answers_the_scorer_accepts(answer):
    metrics = process_results(DOC, [f"<answer>{answer}</answer>"] * 8)
    assert metrics["avg@8"] == 1.0
    assert metrics["maj@8"] == 1


def test_majority_vote_is_a_plurality_not_a_majority_of_correct_samples():
    plurality = process_results(DOC, [boxed("25")] * 3 + [boxed(str(n)) for n in range(1, 6)])
    assert plurality["avg@8"] == 3 / 8
    assert plurality["maj@8"] == 1
    wrong_plurality = process_results(DOC, [boxed("7")] * 5 + [boxed("25")] * 3)
    assert wrong_plurality["maj@8"] == 0


def test_non_ascii_digit_answer_scores_wrong_without_crashing():
    assert process_results(DOC, ["<answer>²</answer>"])["exact_match"] == 0
