"""Category statistics must use only questions in that category."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from lmms_eval.baselines.comparison import compare_with_baseline, paired_key
from lmms_eval.evaluator_utils import TaskOutput
from lmms_eval.tasks.omni_spatial import utils

CATEGORIES = {
    "Complex_Logic": "complex_logic",
    "Dynamic_Reasoning": "dynamic_reasoning",
    "Perspective_Taking": "perspective_taking",
    "Spatial_Interaction": "spatial_interaction",
}
AGGREGATIONS = {"omni_spatial_score": utils.omni_spatial_aggregate_overall}
AGGREGATIONS.update({metric: getattr(utils, f"omni_spatial_aggregate_{metric}") for metric in CATEGORIES.values()})


def _record(category: str, correct: bool) -> dict:
    return utils.omni_spatial_process_results({"answer": 0, "task_type": category, "sub_task_type": "test"}, ["A" if correct else "B"])


def _aggregate(records: list[dict]) -> TaskOutput:
    task = SimpleNamespace(aggregation=lambda: AGGREGATIONS, higher_is_better=lambda: {m: True for m in AGGREGATIONS}, args=None)
    output = TaskOutput(task=task, task_name="omni_spatial", task_config={})
    for record in records:
        for metric, item in record.items():
            output.sample_metrics[(metric, "none")].append(item)
    output.calculate_aggregate_metric(bootstrap_iters=0)
    output.calculate_clt_aggregate_metric()
    return output


@pytest.mark.parametrize("category,metric", CATEGORIES.items())
def test_records_belong_only_to_overall_and_their_category(category: str, metric: str) -> None:
    result = _record(category, True)
    assert set(result) == {"omni_spatial_score", metric}
    assert result[metric]["score"] == 1


def test_category_counts_stderr_and_accuracy_use_the_same_samples() -> None:
    scores = [1, 0, 0, 0]
    records = [_record("Complex_Logic", bool(score)) for score in scores]
    records += [_record("Dynamic_Reasoning", True) for _ in range(8)]
    output = _aggregate(records)
    assert output.agg_metrics["omni_spatial_score,none"] == 9 / 12
    assert output.agg_metrics["complex_logic,none"] == 1 / 4
    assert output.sample_counts["complex_logic,none"] == 4
    assert output.sample_counts["omni_spatial_score,none"] == 12
    assert output.agg_metrics["complex_logic_stderr_clt,none"] == pytest.approx(np.std(scores, ddof=1) / math.sqrt(4))
    assert "spatial_interaction,none" not in output.agg_metrics


@pytest.mark.parametrize("legacy_baseline", [False, True])
def test_category_baseline_pairs_only_category_questions(legacy_baseline: bool) -> None:
    current, baseline = [], []
    for i, category in enumerate(["Complex_Logic"] * 4 + ["Dynamic_Reasoning"] * 8):
        current.append({"doc_id": i, "filter": "none", **_record(category, i < 2)})
        old = _record(category, i >= 4)
        if legacy_baseline:
            old = {metric: old["omni_spatial_score"] for metric in AGGREGATIONS}
        baseline.append({"doc_id": i, "filter": "none", **old})
    result = compare_with_baseline({"complex_logic,none": 0.5}, current, baseline)
    assert result[paired_key("complex_logic", "n", "none")] == 4
    assert result[paired_key("complex_logic", "mean_diff", "none")] == 0.5
    assert result[paired_key("complex_logic", "baseline_mean", "none")] == 0.0
