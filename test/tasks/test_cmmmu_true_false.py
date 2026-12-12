import pytest

from lmms_eval.tasks.cmmmu.utils import eval_cmmmu, get_TF_prediction


def _judged(response, answer):
    entry = {"question_type": "判断", "answer": answer, "parsed_pred": get_TF_prediction(response)}
    return eval_cmmmu([entry])["acc"]


@pytest.mark.parametrize(
    "response",
    [
        # "不正确" and "不对" contain the positive keywords "正确" and "对". Checking the
        # positive keywords first read these false verdicts as "对".
        "这个说法不正确。",
        "答案：不对",
        "该陈述不准确",
        "该陈述是错误的",
    ],
)
def test_a_negated_verdict_is_false(response):
    assert _judged(response, "错") == 1.0
    assert _judged(response, "对") == 0.0


@pytest.mark.parametrize("response", ["这个说法正确。", "答案是对的", "该陈述准确"])
def test_a_positive_verdict_is_true(response):
    assert _judged(response, "对") == 1.0
    assert _judged(response, "错") == 0.0
