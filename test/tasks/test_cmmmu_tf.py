"""Regression tests for CMMMU true/false (判断) keyword polarity scoring."""

import pytest

from lmms_eval.tasks.cmmmu.utils import cmmmu_aggregate_results, cmmmu_process_results


def _score_tf(response: str, answer: str) -> float:
    doc = {
        "id": "12803",
        "subcategory": "临床医学",
        "type": "判断",
        "answer": answer,
    }
    record = cmmmu_process_results(doc, [response])["cmmmu_acc"]
    return cmmmu_aggregate_results([record])


@pytest.mark.parametrize(
    "response",
    [
        "不对",
        "不正确",
        "不准确",
        "不对的",
        "这个说法不正确。",
        "答案是不对的。",
        "该诊断不准确。",
        "错",
        "错误",
        "错的",
        "不合适",
        "否定",
    ],
)
def test_cmmmu_tf_negative_replies_score_as_false(response: str) -> None:
    assert _score_tf(response, "错") == 1.0
    assert _score_tf(response, "对") == 0.0


@pytest.mark.parametrize(
    "response",
    [
        "对",
        "正确",
        "准确",
        "肯定",
        "对的",
        "这个说法正确。",
        "答案是对的。",
    ],
)
def test_cmmmu_tf_positive_replies_score_as_true(response: str) -> None:
    assert _score_tf(response, "对") == 1.0
    assert _score_tf(response, "错") == 0.0
