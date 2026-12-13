import pytest

from lmms_eval.tasks.cmmmu.utils import cmmmu_aggregate_results, cmmmu_process_results, eval_cmmmu, get_TF_prediction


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
        "不准确",
        "错",
        "错的",
        "不合适",
        "否定",
    ],
)
def test_a_negated_verdict_is_false(response):
    assert _judged(response, "错") == 1.0
    assert _judged(response, "对") == 0.0


@pytest.mark.parametrize("response", ["这个说法正确。", "答案是对的", "该陈述准确", "对", "正确", "肯定", "对的"])
def test_a_positive_verdict_is_true(response):
    assert _judged(response, "对") == 1.0
    assert _judged(response, "错") == 0.0


@pytest.mark.parametrize("response, answer", [("这个说法不正确。", "错"), ("答案：不对", "错"), ("这个说法正确。", "对")])
def test_the_task_score_follows_the_verdict(response, answer):
    # Same check through the task entry points: process_results, then the aggregation.
    doc = {"id": "1", "subcategory": "临床医学", "type": "判断", "answer": answer}
    record = cmmmu_process_results(doc, [response])["cmmmu_acc"]
    assert cmmmu_aggregate_results([record]) == 1.0
