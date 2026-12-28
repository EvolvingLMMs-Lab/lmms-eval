"""Regression tests for Video-MME-v2 question subsets and group scoring."""

from types import SimpleNamespace

import pytest

from lmms_eval.baselines.comparison import compare_with_baseline, paired_key
from lmms_eval.evaluator_utils import TaskOutput
from lmms_eval.tasks.videomme_v2 import utils


def _sample(video: int, question: int, level: int | str, correct: bool, group_type: str = "relevance", structure: str = "[]") -> dict:
    doc = {
        "video_id": str(video),
        "question_id": f"{video}-{question}",
        "level": level,
        "group_type": group_type,
        "group_structure": structure,
        "second_head": "test",
        "third_head": "test",
        "answer": "A",
    }
    return {"doc_id": video * 4 + question, "filter": "none", **utils.videomme_v2_process_results(doc, ["A" if correct else "B"])}


def _aggregate(samples: list[dict]) -> TaskOutput:
    metrics = {f"videomme_v2_{category}_{kind}": getattr(utils, f"videomme_v2_aggregate_{category}_{kind}") for category in ("overall", "relevance", "logic", "level_1", "level_2", "level_3") for kind in ("acc", "score")}
    task = SimpleNamespace(aggregation=lambda: metrics, higher_is_better=lambda: {metric: True for metric in metrics}, args=None)
    output = TaskOutput(task=task, task_name="videomme_v2", task_config={})
    for sample in samples:
        for metric in metrics.keys() & sample.keys():
            output.sample_metrics[(metric, "none")].append(sample[metric])
    output.calculate_aggregate_metric(bootstrap_iters=0)
    output.calculate_clt_aggregate_metric()
    return output


def test_level_accuracy_pairs_only_matching_questions():
    current = [_sample(video, question, video + 1, video == 0) for video in range(2) for question in range(1, 4)]
    baseline = [_sample(video, question, video + 1, video == 1) for video in range(2) for question in range(1, 4)]
    output = _aggregate(current)
    other = _aggregate(baseline)
    comparison = compare_with_baseline(output.agg_metrics, current, baseline)

    for category, count, accuracy, baseline_accuracy, diff in (("level_1", 3, 100, 0, 1), ("level_2", 3, 0, 100, -1), ("overall", 6, 50, 50, 0)):
        metric = f"videomme_v2_{category}_acc"
        key = f"{metric},none"
        assert output.agg_metrics[key] == accuracy
        assert other.agg_metrics[key] == baseline_accuracy
        assert comparison[paired_key(metric, "mean_diff", "none")] == diff
        assert comparison[paired_key(metric, "n", "none")] == count
        assert output.sample_counts[key] == count
    assert "videomme_v2_level_3_acc,none" not in output.agg_metrics


def test_question_subsets_preserve_complete_group_scores():
    samples = [_sample(0, question, str(level), correct) for question, (level, correct) in enumerate([(1, True), (1, True), (2, False), (3, False)], 1)] + [
        _sample(1, question, str(level), correct, "logic", "[1, [2, 3], 4]") for question, (level, correct) in enumerate([(1, True), (2, False), (3, True), (2, True)], 1)
    ]
    output = _aggregate(samples)
    for category, count, accuracy, stderr in (
        ("overall", 8, 62.5, (62.5 * 37.5 / 7) ** 0.5),
        ("relevance", 4, 50, 100 / (12**0.5)),
        ("logic", 4, 75, 25),
        ("level_1", 3, 100, 0),
        ("level_2", 3, 100 / 3, 100 / 3),
        ("level_3", 2, 50, 50),
    ):
        metric = f"videomme_v2_{category}_acc"
        assert output.agg_metrics[f"{metric},none"] == pytest.approx(accuracy)
        assert output.sample_counts[f"{metric},none"] == count
        assert output.agg_metrics[f"{metric}_stderr_clt,none"] == pytest.approx(stderr)

    for category, score in (("overall", (25 + 100 / 3) / 2), ("relevance", 25), ("logic", 100 / 3), ("level_1", 0), ("level_2", 100 / 3), ("level_3", 25)):
        key = f"videomme_v2_{category}_score,none"
        assert output.agg_metrics[key] == pytest.approx(score)
        assert output.sample_counts[key] == 8
