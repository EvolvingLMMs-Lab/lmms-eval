"""VLMs Are Biased: accuracy and bias ratio are averaged over topics, as the paper reports them.

The benchmark's evaluation/score.py prints each topic's accuracy and bias rate and
their "Mean over tasks"; the topics differ in size, so the mean over all rows differs.
"""

import math

import pytest

from lmms_eval.baselines.comparison import sample_score
from lmms_eval.tasks.vlms_are_biased import utils


def record(topic, response, ground_truth="10", expected_bias="9"):
    doc = {"ground_truth": ground_truth, "expected_bias": expected_bias, "topic": topic}
    return utils.vlms_are_biased_process_results(doc, [response])


def test_accuracy_and_bias_ratio_are_means_over_topics():
    # Three Flags rows, all correct; one Logos row, biased.
    results = [record("Flags", "{10}") for _ in range(3)] + [record("Logos", "{9}")]
    accuracy = [r["accuracy"] for r in results]
    bias_ratio = [r["bias_ratio"] for r in results]
    assert utils.vlms_are_biased_accuracy(accuracy) == pytest.approx(0.5)  # (1 + 0) / 2, not 3 / 4
    assert utils.vlms_are_biased_bias_ratio(bias_ratio) == pytest.approx(0.5)  # (0 + 1) / 2, not 1 / 4


def test_single_topic_is_the_mean_over_its_rows():
    results = [record("Animals", r) for r in ("{10}", "{9}", "{8}", "{10}")]
    assert utils.vlms_are_biased_accuracy([r["accuracy"] for r in results]) == pytest.approx(0.5)
    assert utils.vlms_are_biased_bias_ratio([r["bias_ratio"] for r in results]) == pytest.approx(0.25)


def test_yes_no_rows_keep_their_topic():
    yes_no = record("Optical Illusion", "{Yes}", ground_truth="Yes", expected_bias="No")
    assert yes_no["accuracy"] == {"topic": "Optical Illusion", "score": 1.0}
    assert yes_no["bias_ratio"] == {"topic": "Optical Illusion", "score": 0.0}


def test_records_keep_a_score_for_standard_errors_and_baselines():
    # The standard errors and --baseline comparisons read each sample's "score".
    biased = record("Flags", "{9}")
    assert sample_score(biased, "accuracy") == 0.0
    assert sample_score(biased, "bias_ratio") == 1.0


def test_no_results_give_nan():
    assert math.isnan(utils.vlms_are_biased_accuracy([]))
    assert math.isnan(utils.vlms_are_biased_bias_ratio([]))


def test_accuracy_by_topic_is_unchanged():
    results = [record("Flags", "{10}") for _ in range(3)] + [record("Logos", "{9}")]
    by_topic = utils.vlms_are_biased_aggregate_by_topic([r["accuracy_by_topic"] for r in results])
    assert by_topic == {"Flags": 1.0, "Logos": 0.0, "overall": 0.75}
