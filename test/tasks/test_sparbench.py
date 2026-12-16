"""SPAR-Bench scores numeric answers by mean relative accuracy (MRA) from 0.5 to 0.95.

https://github.com/LogosRoboticsGroup/SPAR/blob/main/lmms-eval/lmms_eval/tasks/sparbench/utils.py#L264-L294
"""

import pytest

from lmms_eval.tasks.sparbench import utils

MRA = "MRA:.5:.95:.05"


def score(task, answer, reply):
    return utils.sparbench_process_results({"task": task, "answer": answer}, [reply])["sparbench_score"]


def test_numeric_gold_answers_count_towards_overall_and_low():
    rows = [score(task, "0.9", "0.9") for task in utils.NA_QUESTION_TYPES]
    assert all(row[MRA] == 1.0 for row in rows)
    assert utils.sparbench_aggregate_low(rows) == 1.0
    assert utils.sparbench_aggregate_results(rows) == 100.0


def test_numeric_answers_get_partial_or_zero_credit():
    # Multi-view answers use the last number. A 22% error passes six of ten thresholds.
    assert score("distance_prediction_oo_mv", "0.9", "View 2: 1.1 m")[MRA] == 0.6
    assert score("depth_prediction_oc", "0.9", "2.0")[MRA] == 0.0
    assert score("depth_prediction_oc", "0.9", "unknown")[MRA] == 0.0


def test_missing_metric_dependency_is_reported(monkeypatch):
    monkeypatch.setitem(utils.METRICS_FOR_NA, MRA, "missing_metric")
    with pytest.raises(NameError, match="missing_metric"):
        score("depth_prediction_oc", "0.9", "0.9")


def test_choice_and_view_change_keep_their_own_metrics():
    assert score("position_matching", "B", "B")["accuracy"] == 1.0
    assert score("view_change_infer", "move_right:1", "move_left:1")["vci_metric"] == 0.8


@pytest.mark.parametrize("expression", [*utils.METRICS_FOR_NA.values(), *utils.METRICS_FOR_MCA.values()])
def test_metric_expressions_resolve_in_the_module(expression):
    # The scorer eval()s these strings in the module namespace, so a linter that drops an "unused" import breaks them silently.
    assert callable(eval(expression, vars(utils)))
