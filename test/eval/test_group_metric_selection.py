from collections import defaultdict
from pathlib import Path
from unittest.mock import Mock

import pytest

from lmms_eval.api.group import ConfigurableGroup
from lmms_eval.api.task import Task
from lmms_eval.evaluator_utils import consolidate_group_results
from lmms_eval.utils import eval_logger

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
    assert group["samples"] == 8


def _named_filter_results():
    results = defaultdict(dict)
    results["small"] = {
        "alias": "small",
        "exact_match,strict-match": 0.2,
        "exact_match,flexible-extract": 0.4,
        "samples": 2,
        "sample_counts": {"exact_match,strict-match": 2, "exact_match,flexible-extract": 2},
    }
    results["large"] = {
        "alias": "large",
        "exact_match,strict-match": 0.6,
        "exact_match,flexible-extract": 0.8,
        "samples": 6,
        "sample_counts": {"exact_match,strict-match": 6, "exact_match,flexible-extract": 6},
    }
    return results


def test_default_filter_with_only_named_leaf_filters_warns_once_and_skips():
    messages = []
    handler = eval_logger.add(messages.append, level="WARNING")
    try:
        group = _aggregate([{"metric": "exact_match", "aggregation": "mean", "weight_by_size": True}], _named_filter_results())
    finally:
        eval_logger.remove(handler)

    assert not any(key.startswith("exact_match") for key in group)
    assert len(messages) == 1
    message = str(messages[0])
    assert "Group 'group'" in message
    assert "metric='exact_match'" in message
    assert "filter_list=['none']" in message
    assert "exact_match,strict-match" in message
    assert "exact_match,flexible-extract" in message


def test_explicit_filters_aggregate_named_leaf_metrics_without_warning():
    messages = []
    handler = eval_logger.add(messages.append, level="WARNING")
    try:
        group = _aggregate(
            [
                {
                    "metric": "exact_match",
                    "aggregation": "mean",
                    "weight_by_size": True,
                    "filter_list": ["strict-match", "flexible-extract"],
                }
            ],
            _named_filter_results(),
        )
    finally:
        eval_logger.remove(handler)

    assert messages == []
    assert group["exact_match,strict-match"] == pytest.approx(0.50)
    assert group["exact_match,flexible-extract"] == pytest.approx(0.70)
    assert group["sample_counts"] == {"exact_match,strict-match": 8, "exact_match,flexible-extract": 8}


def test_base_metric_config_aggregates_underscore_suffixed_metrics():
    results = defaultdict(dict)
    results["small"] = {
        "alias": "small",
        "acc,none": 0.2,
        "acc_norm,none": 0.4,
        "samples": 2,
        "sample_counts": {"acc,none": 2, "acc_norm,none": 2},
    }
    results["large"] = {
        "alias": "large",
        "acc,none": 0.6,
        "acc_norm,none": 0.8,
        "samples": 6,
        "sample_counts": {"acc,none": 6, "acc_norm,none": 6},
    }

    group = _aggregate([{"metric": "acc", "aggregation": "mean", "weight_by_size": False}], results)

    assert group["acc,none"] == pytest.approx(0.40)
    assert group["acc_norm,none"] == pytest.approx(0.60)


def test_explicit_single_filter_drops_other_filter_rows_without_warning():
    messages = []
    handler = eval_logger.add(messages.append, level="WARNING")
    try:
        group = _aggregate(
            [{"metric": "exact_match", "aggregation": "mean", "weight_by_size": True, "filter_list": ["flexible-extract"]}],
            _named_filter_results(),
        )
    finally:
        eval_logger.remove(handler)

    assert messages == []
    assert "exact_match,strict-match" not in group
    assert group["exact_match,flexible-extract"] == pytest.approx(0.70)
    assert group["sample_counts"] == {"exact_match,flexible-extract": 8}


def test_mmlu_flan_n_shot_generative_aggregate_entries_name_leaf_filters():
    from lmms_eval.utils import load_yaml_config

    path = Path(__file__).resolve().parents[2] / "lmms_eval/tasks/mmlu/flan_n_shot/generative/_mmlu.yaml"
    config = load_yaml_config(str(path))
    entries = list(config["aggregate_metric_list"])
    for subtask in config["task"]:
        entries.extend(subtask.get("aggregate_metric_list", []))

    assert len(entries) == 5
    assert all(entry["filter_list"] == ["strict-match", "flexible-extract"] for entry in entries)


def test_shipped_mmlu_flan_generative_group_aggregates_both_leaf_filters():
    from lmms_eval.utils import load_yaml_config

    task_dir = Path(__file__).resolve().parents[2] / "lmms_eval/tasks/mmlu/flan_n_shot/generative"
    top_config = load_yaml_config(str(task_dir / "_mmlu.yaml"))
    top = ConfigurableGroup(config=top_config)
    expected_scores = {
        "mmlu_flan_n_shot_generative_stem": (0.30, 0.52),
        "mmlu_flan_n_shot_generative_other": (0.28, 0.60),
        "mmlu_flan_n_shot_generative_social_sciences": (0.30, 0.40),
        "mmlu_flan_n_shot_generative_humanities": (0.27, 0.55),
    }
    leaves_by_tag = defaultdict(list)
    for leaf_path in sorted(task_dir.glob("mmlu_*.yaml")):
        leaf_config = load_yaml_config(str(leaf_path), mode="simple")
        leaves_by_tag[leaf_config["tag"]].append(leaf_config["task"])

    results = defaultdict(dict)
    subgroup_tasks = {}
    for subtask_config in top_config["task"]:
        tag = subtask_config["task"][0]
        strict, flexible = expected_scores[tag]
        subgroup = ConfigurableGroup(config=subtask_config)
        subgroup_tasks[subgroup] = {}
        for leaf in leaves_by_tag[tag]:
            subgroup_tasks[subgroup][leaf] = Mock(spec=Task, task_name=leaf)
            results[leaf] = {
                "alias": leaf,
                "exact_match,strict-match": strict,
                "exact_match,flexible-extract": flexible,
                "exact_match,other-filter": 1.0,
                "samples": 2,
                "sample_counts": {"exact_match,strict-match": 2, "exact_match,flexible-extract": 2, "exact_match,other-filter": 2},
            }

    messages = []
    handler = eval_logger.add(messages.append, level="WARNING")
    try:
        output, versions, shown, _ = consolidate_group_results(results, {}, {top: subgroup_tasks})
    finally:
        eval_logger.remove(handler)

    assert messages == []
    assert shown
    assert sum(len(leaves) for leaves in leaves_by_tag.values()) == 57
    for tag, (strict, flexible) in expected_scores.items():
        group_name = tag.removeprefix("mmlu_flan_n_shot_generative_").replace("_", " ")
        assert output[group_name]["exact_match,strict-match"] == pytest.approx(strict)
        assert output[group_name]["exact_match,flexible-extract"] == pytest.approx(flexible)
        assert output[group_name]["sample_counts"] == {"exact_match,strict-match": 2 * len(leaves_by_tag[tag]), "exact_match,flexible-extract": 2 * len(leaves_by_tag[tag])}
        assert "exact_match,other-filter" not in output[group_name]

    overall = output["mmlu_flan_n_shot_generative"]
    assert overall["exact_match,strict-match"] == pytest.approx((0.30 * 38 + 0.28 * 26 + 0.30 * 24 + 0.27 * 26) / 114)
    assert overall["exact_match,flexible-extract"] == pytest.approx((0.52 * 38 + 0.60 * 26 + 0.40 * 24 + 0.55 * 26) / 114)
    assert overall["sample_counts"] == {"exact_match,strict-match": 114, "exact_match,flexible-extract": 114}
    assert overall["samples"] == 114
    assert "exact_match,other-filter" not in overall
    assert versions["mmlu_flan_n_shot_generative"] == 2
