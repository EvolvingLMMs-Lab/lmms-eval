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


def test_view_change_error_is_relative_to_the_gold_motion():
    gold = "move_right:0.2,move_down:0.1,move_forward:0.4,rotate_down:20,rotate_left:30"
    # 27% too large on every axis: within the 0.5 to 0.7 thresholds, so five of ten.
    assert score("view_change_infer", gold, "move_right:0.254,move_down:0.127,move_forward:0.508,rotate_down:25.4,rotate_left:38.1")["vci_metric"] == pytest.approx(0.5)
    # Predicting no motion misses every axis of this view change.
    assert score("view_change_infer", gold, "move_right:0,move_down:0,move_forward:0,rotate_down:0,rotate_left:0")["vci_metric"] == 0.0


def test_view_change_counts_towards_middle():
    rows = [score("position_matching", "B", "B"), score("camera_motion_infer", "A", "A"), score("view_change_infer", "move_right:1", "move_left:1")]
    assert utils.sparbench_aggregate_middle(rows) == pytest.approx((1.0 + 1.0 + 0.8) / 3)


@pytest.mark.parametrize("expression", [*utils.METRICS_FOR_NA.values(), *utils.METRICS_FOR_MCA.values()])
def test_metric_expressions_resolve_in_the_module(expression):
    # The scorer eval()s these strings in the module namespace, so a linter that drops an "unused" import breaks them silently.
    assert callable(eval(expression, vars(utils)))
