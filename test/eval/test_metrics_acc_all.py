import pytest

from lmms_eval.api.metrics import acc_all, acc_all_stderr, mean_stderr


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


def test_acc_all_stderr_is_the_one_a_task_with_acc_all_aggregation_gets() -> None:
    from lmms_eval.api.metrics import stderr_for_metric

    items = [_item(0, 0, 1), _item(1, 0, 0), _item(0, 1, 1), _item(1, 1, 1)]
    assert stderr_for_metric(acc_all, bootstrap_iters=100)(items) == pytest.approx(acc_all_stderr(items))
