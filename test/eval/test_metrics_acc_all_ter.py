import pytest

from lmms_eval.api.metrics import acc_all, acc_all_stderr, mean_stderr
from lmms_eval.api.registry import is_higher_better


def _item(paragraph: int, question: int, prediction: int) -> tuple[int, dict]:
    return prediction, {"idx": {"paragraph": paragraph, "question": question}, "label": 1}


def test_acc_all_stderr_separates_reused_question_ids() -> None:
    items = [_item(0, 0, 1), _item(1, 0, 0), _item(2, 0, 1), _item(0, 1, 1), _item(1, 1, 1), _item(2, 1, 0)]
    assert acc_all(items) == pytest.approx(4 / 6)
    assert acc_all_stderr(items) == pytest.approx(mean_stderr([1, 0, 1, 1, 1, 0]))


def test_acc_all_requires_every_answer_within_a_question() -> None:
    items = [_item(0, 0, 0), _item(0, 0, 1), _item(0, 1, 1)]
    assert acc_all(items) == pytest.approx(0.5)
    assert acc_all_stderr(items) == pytest.approx(0.5)


def test_ter_is_lower_is_better() -> None:
    assert is_higher_better("ter") is False
