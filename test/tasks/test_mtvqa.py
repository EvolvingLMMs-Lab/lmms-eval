import datasets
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


def test_average_over_flattened_docs_weights_each_language_once():
    dataset = datasets.Dataset.from_dict(
        {
            "id": ["de_1", "th_1"],
            "lang": ["DE", "TH"],
            "qa_pairs": [
                "[{'question': 'q1', 'answer': 'eins'}, {'question': 'q2', 'answer': 'zwei'}, {'question': 'q3', 'answer': 'drei'}]",
                "[{'question': 'q4', 'answer': 'หนึ่ง'}]",
            ],
        }
    )
    docs = utils.mtvqa_process_docs(dataset)
    replies = {"q1": "eins", "q2": "falsch", "q3": "falsch", "q4": "หนึ่ง"}
    results = [utils.mtvqa_process_results(doc, [replies[doc["question"]]])["mtvqa_score"] for doc in docs]
    # DE 1 of 3 right, TH 1 of 1 right: the mean of the two is 66.7; pooling the four pairs gave 50.
    assert utils.mtvqa_aggregate_results(results) == pytest.approx((1 / 3 + 1) / 2 * 100)
