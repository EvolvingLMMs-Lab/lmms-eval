"""realworldqa_reasoning reads option letters against the dataset's uppercase gold letter."""

import pytest

from lmms_eval.tasks.realworldqa.reasoning.utils import realworldqa_process_results


def _acc(answer, reply):
    doc = {"question": "Which object is closer?\nA. The car\nB. The tree\nC. The sign", "answer": answer}
    return realworldqa_process_results(doc, [reply])["acc_score"]


@pytest.mark.parametrize("reply", ["A", "<answer>(A)</answer>", "<answer>A. The car</answer>", "The answer is A.", "**A**"])
def test_stated_gold_letter_is_credited(reply):
    assert _acc("A", reply) == 1.0


@pytest.mark.parametrize("reply", ["<answer>B</answer>", "The answer is C."])
def test_other_letter_is_not_credited(reply):
    assert _acc("A", reply) == 0.0


@pytest.mark.parametrize(("answer", "reply"), [("Yes", "<answer>yes</answer>"), ("Red", "<answer>Red</answer>"), ("2", "<answer>2</answer>")])
def test_open_answers_still_match_in_any_case(answer, reply):
    assert _acc(answer, reply) == 1.0
