"""A task's ``cluster_key`` must name a field of the per-sample result.

``calculate_clt_aggregate_metric`` reads the cluster id from the dict that
``process_results`` returns, not from the doc. When the field is missing the
clustered stderr is silently N/A.
"""

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from lmms_eval.api.metrics import clustered_stderr
from lmms_eval.evaluator_utils import TaskOutput
from lmms_eval.tasks.longvideo_reason import utils as lvr_utils
from lmms_eval.tasks.sis_bench import utils as sis_utils
from lmms_eval.tasks.vcrbench import utils as vcr_utils

TASKS_DIR = Path(lvr_utils.__file__).resolve().parents[1]
OPTIONS = "A. First option.\nB. Second option.\nC. Third option.\nD. Fourth option."


def _cluster_key(config: str) -> str:
    match = re.search(r"^cluster_key:\s*['\"]?([\w.-]+)", (TASKS_DIR / config).read_text(), re.MULTILINE)
    assert match, f"{config} sets no cluster_key"
    return match.group(1)


def _sis_doc(i: int, video: int) -> dict:
    return {
        "question_id": f"q{i}",
        "video_name": f"AirScape/AirScape_{video:04d}.mp4",
        "task_type": "action_recognition",
        "question": "What is the drone doing?",
        "options": {"A": "Ascending", "B": "Descending", "C": "Hovering", "D": "Turning"},
        "answer": "A",
    }


def _lvr_doc(i: int, video: int) -> dict:
    return {
        "problem_id": i,
        "problem": f"What happens next?\n{OPTIONS}",
        "problem_type": "goal",
        "videos": f"longvila_videos/clip_{video}.mp4",
        "answer": "<answer>B</answer>",
    }


def _vcr_doc(i: int, video: int) -> dict:
    return {"qid": i, "video_file": f"video_{video}.mp4", "goal": "make a pizza", "ground_truth": [2, 0, 3, 1]}


# 4 videos with 3 questions each; questions on the same video are scored alike,
# so the clustered stderr is larger than the naive one.
SCORES = [1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1]
VIDEOS = [i // 3 for i in range(len(SCORES))]

CASES = {
    "sis_bench": ("sis_bench/sis_bench.yaml", "sis_bench_overall_accuracy", sis_utils.sis_bench_aggregate_overall, sis_utils.sis_bench_process_results, _sis_doc, "A", "B"),
    "longvideo_reason": (
        "longvideo_reason/_default_template_yaml",
        "longvideo_reason_overall_accuracy",
        lvr_utils.longvideo_reason_aggregate_overall,
        lvr_utils.longvideo_reason_process_results,
        _lvr_doc,
        "<think>x</think><answer>B</answer>",
        "<think>x</think><answer>C</answer>",
    ),
    "vcrbench": ("vcrbench/_default_template_yaml", "vcrbench_accuracy", vcr_utils.vcrbench_aggregate_accuracy, vcr_utils.vcrbench_process_results, _vcr_doc, "Correct order: 3, 1, 4, 2", "Correct order: 3, 2, 4, 1"),
}


def _task_output(metric, aggregate, items, cluster_key):
    task = SimpleNamespace(aggregation=lambda: {metric: aggregate}, higher_is_better=lambda: {metric: True}, args=None)
    output = TaskOutput(task=task, task_name="t", task_config={"cluster_key": cluster_key})
    output.sample_metrics[(metric, "none")] = items
    output.sample_len = len(items)
    output.calculate_aggregate_metric(bootstrap_iters=0)
    return output


@pytest.mark.parametrize("name", sorted(CASES))
def test_clustered_stderr_is_computed_from_the_task_records(name):
    config, metric, aggregate, process_results, make_doc, right, wrong = CASES[name]
    items = [process_results(make_doc(i, video), [right if score else wrong])[metric] for i, (score, video) in enumerate(zip(SCORES, VIDEOS))]
    cluster_key = _cluster_key(config)

    output = _task_output(metric, aggregate, items, cluster_key)
    output.calculate_clt_aggregate_metric()

    assert [item["score"] for item in items] == SCORES
    expected = 100 * clustered_stderr(SCORES, VIDEOS)
    assert output.agg_metrics[f"{metric}_stderr_clustered,none"] == pytest.approx(expected)
    assert expected > output.agg_metrics[f"{metric}_stderr_clt,none"]


def test_missing_cluster_field_warns_once():
    from loguru import logger

    items = [{"score": float(score), "video": video} for score, video in zip(SCORES, VIDEOS)]
    output = _task_output("m", lambda xs: sum(x["score"] for x in xs) / len(xs), items, cluster_key="videos")
    output.sample_metrics[("m2", "none")] = items
    messages = []
    sink_id = logger.add(lambda m: messages.append(str(m)), level="WARNING")
    try:
        output.calculate_clt_aggregate_metric()
    finally:
        logger.remove(sink_id)

    assert output.agg_metrics["m_stderr_clustered,none"] == "N/A"
    assert len([m for m in messages if "cluster_key 'videos'" in m]) == 1


def test_present_cluster_field_does_not_warn():
    from loguru import logger

    items = [{"score": float(score), "video": video} for score, video in zip(SCORES, VIDEOS)]
    output = _task_output("m", lambda xs: sum(x["score"] for x in xs) / len(xs), items, cluster_key="video")
    messages = []
    sink_id = logger.add(lambda m: messages.append(str(m)), level="WARNING")
    try:
        output.calculate_clt_aggregate_metric()
    finally:
        logger.remove(sink_id)

    assert not [m for m in messages if "cluster_key" in m]
