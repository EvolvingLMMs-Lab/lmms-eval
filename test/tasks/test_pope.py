from collections.abc import Callable

import pytest

from lmms_eval.tasks.pope import utils


def _process_samples(samples: list[tuple[str, str]], metric: str) -> list[dict[str, str | int | float]]:
    return [utils.pope_process_results({"question_id": index, "answer": answer}, [response])[metric] for index, (answer, response) in enumerate(samples)]


@pytest.mark.parametrize(
    ("metric", "aggregate", "expected"),
    [
        ("pope_recall", utils.pope_aggregate_recall, 0.25),
        ("pope_f1_score", utils.pope_aggregate_f1_score, 0.4),
    ],
    ids=["recall", "f1"],
)
def test_unparsed_positive_answers_count_as_misses(metric: str, aggregate: Callable[[list[dict[str, str | int | float]]], float], expected: float) -> None:
    samples = [
        ("yes", "yes"),
        ("yes", "There is no dog..."),
        ("yes", "I don't see a dog."),
        ("yes", "Not visible."),
        ("no", "no"),
        ("no", "no"),
    ]
    results = _process_samples(samples, metric)
    assert [result["prediction"] for result in results] == ["yes", "there is no dog...", "i don't see a dog.", "not visible.", "no", "no"]
    assert aggregate(results) == expected


def test_unparsed_negative_answer_is_incorrect_without_counting_as_positive() -> None:
    samples = [("yes", "yes"), ("no", "yes"), ("no", "Not visible."), ("no", "no")]

    # Two correct answers out of four, and one true positive out of two yes predictions.
    assert utils.pope_aggregate_accuracy(_process_samples(samples, "pope_accuracy")) == 0.5
    assert utils.pope_aggregate_precision(_process_samples(samples, "pope_precision")) == 0.5


def test_binary_predictions_keep_their_scores() -> None:
    samples = [("yes", "yes"), ("yes", "yes"), ("yes", "no"), ("no", "yes"), ("no", "yes"), ("no", "no")]

    assert utils.pope_aggregate_accuracy(_process_samples(samples, "pope_accuracy")) == 0.5
    assert utils.pope_aggregate_precision(_process_samples(samples, "pope_precision")) == 0.5
    assert utils.pope_aggregate_recall(_process_samples(samples, "pope_recall")) == 2 / 3
    assert utils.pope_aggregate_f1_score(_process_samples(samples, "pope_f1_score")) == pytest.approx(4 / 7)
    assert utils.pope_aggregate_yes_ratio(_process_samples(samples, "pope_yes_ratio")) == 2 / 3
