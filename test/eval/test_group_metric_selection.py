from collections import defaultdict
from unittest.mock import Mock

import pytest

from lmms_eval.api.group import ConfigurableGroup
from lmms_eval.api.task import Task
from lmms_eval.evaluator_utils import consolidate_group_results

STRICT = {"metric": "exact_match", "aggregation": "mean", "weight_by_size": False, "filter_list": ["strict"]}
FLEXIBLE = {"metric": "exact_match", "aggregation": "mean", "weight_by_size": True, "filter_list": ["flexible"]}


def _aggregate(configs, results):
    tasks = {name: Mock(spec=Task, task_name=name) for name in results}
    group = ConfigurableGroup(config={"group": "group", "task": list(results), "aggregate_metric_list": configs})
    output, _, _, _ = consolidate_group_results(results, {}, {group: tasks})
    return output["group"]


@pytest.mark.parametrize("configs", [[STRICT, FLEXIBLE], [FLEXIBLE, STRICT]], ids=["strict-first", "flexible-first"])
def test_filter_config_uses_only_its_filter_and_weight(configs):
    results = defaultdict(dict)
    results["small"] = {
        "alias": "small",
        "exact_match,strict": 0.1,
        "exact_match,flexible": 0.2,
        "samples": 3,
        "sample_counts": {"exact_match,strict": 3, "exact_match,flexible": 3},
    }
    results["large"] = {
        "alias": "large",
        "exact_match,strict": 0.5,
        "exact_match,flexible": 0.6,
        "samples": 5,
        "sample_counts": {"exact_match,strict": 5, "exact_match,flexible": 5},
    }

    group = _aggregate(configs, results)

    assert group["exact_match,strict"] == pytest.approx(0.30)
    assert group["exact_match,flexible"] == pytest.approx(0.45)
    assert group["sample_counts"] == {"exact_match,strict": 8, "exact_match,flexible": 8}


def test_default_filter_does_not_aggregate_other_filters():
    results = defaultdict(dict)
    results["t1"] = {
        "alias": "t1",
        "exact_match,none": 0.4,
        "exact_match,flexible": 1.0,
        "samples": 2,
        "sample_counts": {"exact_match,none": 2, "exact_match,flexible": 2},
    }
    results["t2"] = {
        "alias": "t2",
        "exact_match,none": 0.8,
        "exact_match,flexible": 1.0,
        "samples": 8,
        "sample_counts": {"exact_match,none": 8, "exact_match,flexible": 8},
    }

    group = _aggregate([{"metric": "exact_match", "aggregation": "mean", "weight_by_size": True}], results)

    assert group["exact_match,none"] == pytest.approx(0.72)
    assert "exact_match,flexible" not in group
    assert "exact_match_stderr,flexible" not in group
    assert group["sample_counts"] == {"exact_match,none": 10}


@pytest.mark.parametrize(
    "configs",
    [
        [
            {"metric": "wm_abench_acc", "aggregation": "mean", "weight_by_size": False, "filter_list": ["none"]},
            {"metric": "wm_abench_acc_clean", "aggregation": "mean", "weight_by_size": True, "filter_list": ["none"]},
        ],
        [
            {"metric": "wm_abench_acc_clean", "aggregation": "mean", "weight_by_size": True, "filter_list": ["none"]},
            {"metric": "wm_abench_acc", "aggregation": "mean", "weight_by_size": False, "filter_list": ["none"]},
        ],
    ],
    ids=["short-first", "specific-first"],
)
def test_more_specific_suffixed_metric_config_wins(configs):
    results = defaultdict(dict)
    results["small"] = {
        "alias": "small",
        "wm_abench_acc,none": 0.1,
        "wm_abench_acc_clean,none": 0.2,
        "samples": 2,
        "sample_counts": {"wm_abench_acc,none": 2, "wm_abench_acc_clean,none": 2},
    }
    results["large"] = {
        "alias": "large",
        "wm_abench_acc,none": 0.5,
        "wm_abench_acc_clean,none": 0.6,
        "samples": 6,
        "sample_counts": {"wm_abench_acc,none": 6, "wm_abench_acc_clean,none": 6},
    }

    group = _aggregate(configs, results)

    assert group["wm_abench_acc,none"] == pytest.approx(0.30)
    assert group["wm_abench_acc_clean,none"] == pytest.approx(0.50)
    assert group["sample_counts"] == {"wm_abench_acc,none": 8, "wm_abench_acc_clean,none": 8}
