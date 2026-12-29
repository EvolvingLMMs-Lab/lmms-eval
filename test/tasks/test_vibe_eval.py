"""Exercise VibeEval's metric routing and aggregation without calling Reka."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from lmms_eval.evaluator_utils import TaskOutput
from lmms_eval.tasks.vibe_eval import utils

AGGREGATIONS = {
    "hard": utils.vibe_aggregation_results_hard,
    "normal": utils.vibe_aggregation_results_normal,
    "all": utils.vibe_aggregation_results_all,
}


@pytest.mark.parametrize(
    "ratings, expected",
    [
        ([("normal", 5)], {"normal": (1, 100), "all": (1, 100)}),
        ([("hard", 1)], {"hard": (1, 0), "all": (1, 0)}),
        ([("normal", 5), ("hard", 1), ("normal", 3)], {"normal": (2, 75), "hard": (1, 0), "all": (3, 50)}),
    ],
)
def test_vibe_eval_difficulty_groups(monkeypatch, ratings, expected):
    monkeypatch.setattr(utils, "evaluate", lambda example, evaluator: replace(example, score=int(example.generation)))
    output = TaskOutput(task=SimpleNamespace(aggregation=lambda: AGGREGATIONS), task_name="vibe_eval")
    for difficulty, rating in ratings:
        doc = dict(example_id="1", category=f"difficulty-{difficulty}", prompt="Question", reference="Reference", media_url="image")
        for metric, item in utils.vibe_process_results(doc, [str(rating)]).items():
            output.sample_metrics[metric, "none"].append(item)

    output.calculate_aggregate_metric(bootstrap_iters=0)
    output.calculate_clt_aggregate_metric()
    assert output.sample_counts == {f"{key},none": count for key, (count, _) in expected.items()}
    for key in AGGREGATIONS.keys() - expected.keys():
        assert f"{key},none" not in output.agg_metrics
        assert f"{key}_stderr_clt,none" not in output.agg_metrics
    for key, (count, score) in expected.items():
        assert output.agg_metrics[f"{key},none"] == score
        if count == 1:
            assert output.agg_metrics[f"{key}_stderr_clt,none"] == "N/A"


@pytest.mark.parametrize("metric", ["normal", "hard", "all"])
def test_vibe_eval_empty_group(metric):
    assert AGGREGATIONS[metric]([]) is None


def test_vibe_eval_no_matching_ratings():
    assert utils.vibe_aggregation_results_hard([{"category": "difficulty-normal", "score": 5}]) is None
