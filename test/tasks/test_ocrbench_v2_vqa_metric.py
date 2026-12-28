import pytest

from lmms_eval.tasks.ocrbench_v2 import vqa_metric


def test_vqa_evaluation_scalar_long_answer_matches_list():
    answer = "the quick brown fox jumps"
    assert vqa_metric.vqa_evaluation(answer, answer) == pytest.approx(1.0)
    assert vqa_metric.vqa_evaluation(answer, answer) == pytest.approx(vqa_metric.vqa_evaluation(answer, [answer]))
    near_pred = "the quick brown fox jump"
    assert vqa_metric.vqa_evaluation(near_pred, answer) == pytest.approx(vqa_metric.vqa_evaluation(near_pred, [answer]))


def test_vqa_evaluation_scalar_short_answer_does_not_fallback_to_anls():
    assert vqa_metric.vqa_evaluation("bat", "cat") == 0
    assert vqa_metric.vqa_evaluation("bat", "cat") == vqa_metric.vqa_evaluation("bat", ["cat"])


def test_cn_vqa_evaluation_scalar_long_and_short_match_list():
    long_answer = "甲,乙,丙,丁"
    assert vqa_metric.cn_vqa_evaluation(long_answer, long_answer) == pytest.approx(1.0)
    assert vqa_metric.cn_vqa_evaluation(long_answer, long_answer) == pytest.approx(vqa_metric.cn_vqa_evaluation(long_answer, [long_answer]))
    assert vqa_metric.cn_vqa_evaluation("北京市", "北京海") == 0
    assert vqa_metric.cn_vqa_evaluation("北京市", "北京海") == vqa_metric.cn_vqa_evaluation("北京市", ["北京海"])


def test_vqa_evaluation_case_sensitive_scalar_matches_list():
    long_answer = "The Quick Brown Fox Jumps"
    assert vqa_metric.vqa_evaluation_case_sensitive(long_answer, long_answer) == pytest.approx(1.0)
    assert vqa_metric.vqa_evaluation_case_sensitive(long_answer, long_answer) == pytest.approx(vqa_metric.vqa_evaluation_case_sensitive(long_answer, [long_answer]))
    assert vqa_metric.vqa_evaluation_case_sensitive("Bat", "Cat") == 0


def test_counting_evaluation_list_exact_match_uses_normalized_prediction():
    assert vqa_metric.counting_evaluation("THREE", ["three"], "exact match") == 1
    assert vqa_metric.counting_evaluation("3\nitems", ["3 items"], "exact match") == 1


@pytest.mark.parametrize(
    ("predict", "answers", "eval_method", "expected"),
    [
        (3, ["3"], "exact match", 1),
        (3, "3", "exact match", 1),
        (3, 3, "exact match", 1),
        (4, ["4"], "regression", 1.0),
        (4.0, "4", "regression", 1.0),
        (float("nan"), ["4"], "regression", 0),
        (None, ["4"], "exact match", 0),
    ],
)
def test_counting_evaluation_handles_numeric_and_null_predictions(predict, answers, eval_method, expected):
    assert vqa_metric.counting_evaluation(predict, answers, eval_method) == pytest.approx(expected)
