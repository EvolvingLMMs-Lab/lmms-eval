"""CLT and clustered stderr must be on the scale of the reported score.

VideoMME scores each question 0/1 but reports ``100 * accuracy``, so its stderr has to be
reported in percentage points as well.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from lmms_eval.api.metrics import clustered_stderr
from lmms_eval.evaluator_utils import TaskOutput
from lmms_eval.tasks.osi_bench.utils import aggregate_overall as osi_aggregate_overall
from lmms_eval.tasks.videomme.utils import videomme_aggregate_results


def _videomme_result(score: int, video: int) -> dict:
    answer = "A"
    return {
        "question_id": f"{video}-{score}",
        "duration": "short",
        "category": "Knowledge",
        "sub_category": "Humanity & History",
        "task_category": "Temporal Perception",
        "pred_answer": answer if score else "B",
        "answer": answer,
        "score": float(score),
        "videoID": f"v{video}",
    }


def _run(aggregate, items, cluster_key=None):
    task = SimpleNamespace(aggregation=lambda: {"m": aggregate}, higher_is_better=lambda: {"m": True}, args=None)
    output = TaskOutput(task=task, task_name="t", task_config={"cluster_key": cluster_key} if cluster_key else {})
    output.sample_metrics[("m", "none")] = items
    output.sample_len = len(items)
    output.calculate_aggregate_metric(bootstrap_iters=0)
    output.calculate_clt_aggregate_metric()
    return output.agg_metrics


def test_videomme_stderr_is_in_percentage_points():
    scores = [1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0]
    items = [_videomme_result(s, i // 3) for i, s in enumerate(scores)]
    metrics = _run(videomme_aggregate_results, items, cluster_key="videoID")

    se = np.std(scores, ddof=1) / math.sqrt(len(scores))
    assert metrics["m,none"] == pytest.approx(100 * np.mean(scores))
    assert metrics["m_stderr_clt,none"] == pytest.approx(100 * se)
    assert metrics["m_stderr_clustered,none"] == pytest.approx(100 * clustered_stderr(scores, [it["videoID"] for it in items]))


def test_mean_scale_stderr_is_unchanged():
    scores = [1.0, 0.0, 1.0, 1.0, 0.0]
    metrics = _run(lambda xs: sum(xs) / len(xs), scores)
    assert metrics["m_stderr_clt,none"] == pytest.approx(np.std(scores, ddof=1) / math.sqrt(len(scores)))


def test_rounded_percentage_stderr_is_in_percentage_points():
    # osi_bench reports round(100 * mean, 2): 7/24 -> 29.17, which is not exactly 100 * mean.
    scores = [1.0] * 7 + [0.0] * 17
    metrics = _run(osi_aggregate_overall, [{"score": s, "total": 1} for s in scores])

    assert metrics["m,none"] == pytest.approx(29.17)
    assert metrics["m_stderr_clt,none"] == pytest.approx(100 * np.std(scores, ddof=1) / math.sqrt(len(scores)))
