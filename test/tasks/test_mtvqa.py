import pytest

from lmms_eval.tasks.mtvqa import utils


def _results(scores_by_language):
    return [{"category": lang, "score": score} for lang, scores in scores_by_language.items() for score in scores]


def test_average_is_the_mean_of_the_language_accuracies():
    # KR: 3 of 4 right (75%), TH: 0 of 1 right (0%). The official acc.py
    # averages the two languages (37.5); pooling the five pairs gave 60.
    results = _results({"KR": [1.0, 1.0, 1.0, 0.0], "TH": [0.0]})
    assert utils.mtvqa_aggregate_results(results) == pytest.approx(37.5)


def test_equal_language_sizes_give_the_same_average_as_pooling():
    results = _results({"KR": [1.0, 0.0], "JA": [1.0, 1.0]})
    assert utils.mtvqa_aggregate_results(results) == pytest.approx(75.0)


def test_one_language():
    assert utils.mtvqa_aggregate_results(_results({"VI": [1.0, 0.0, 0.0, 0.0]})) == pytest.approx(25.0)


def test_no_results():
    assert utils.mtvqa_aggregate_results([]) == 0.0


def test_process_results_still_scores_containment():
    doc = {"category": "KR", "answer": "서울"}
    assert utils.mtvqa_process_results(doc, ["서울특별시입니다."]) == {"mtvqa_score": {"category": "KR", "score": 1.0}}
    assert utils.mtvqa_process_results(doc, ["부산"]) == {"mtvqa_score": {"category": "KR", "score": 0.0}}
