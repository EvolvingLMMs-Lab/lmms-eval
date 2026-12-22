"""Exercise the bounded evaluator path without provider credentials or network calls."""

from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lmms_eval.api.instance import Instance
from lmms_eval.api.judge_prefetch import prefetch_judgments, prefetchable_judge
from lmms_eval.evaluator import _process_document_results
from lmms_eval.filters import build_filter_ensemble
from lmms_eval.models.model_utils import usage_metrics


@pytest.fixture
def output(monkeypatch):
    monkeypatch.setenv("API_TYPE", "openai")
    monkeypatch.setattr(usage_metrics, "_BUDGET", None)
    scorer = Mock(return_value={"metric": 0.5})
    task = SimpleNamespace(
        config=SimpleNamespace(process_results=prefetchable_judge(scorer), repeats=1),
        process_results=scorer,
        instances=[Instance("generate_until", (), 0, {"task": "example", "doc_id": i, "repeats": 1}) for i in range(3)],
        eval_docs=[{"image": i} for i in range(3)],
        eval_docs_no_media=[{"text": i} for i in range(3)],
        _filters=[build_filter_ensemble("none", [["take_first", None]])],
    )
    return SimpleNamespace(task_name="example", task=task)


def final_score(task, requests, predictions, scores):
    for req, prediction in zip(requests, predictions):
        req.filtered_resps["none"] = prediction
    doc_id = requests[0].doc_id
    return _process_document_results(
        (doc_id, task.eval_docs[doc_id], requests),
        task=task,
        filter_key="none",
        reasoning_tags=getattr(task.config, "reasoning_tags", None),
        log_samples=False,
        prefetched=scores.get(id(requests[0])),
    ).metrics


def test_waits_for_whole_document_and_reuses_filtered_prediction(output):
    task = output.task
    task.config.reasoning_tags = [["<think>", "</think>"]]
    first, second, missing = task.instances
    second.doc_id, second.idx = first.doc_id, 1
    task.instances.reverse()
    scores = {}
    with prefetch_judgments([output], SimpleNamespace(process_with_media=False), 1, scores) as offer:
        offer(second, "second")
        offer(second, "duplicate")
        assert not scores
        offer(first, "<think>hidden</think>first")
        offer(missing, "[LMMS_EVAL_REQUEST_FAILED after retries]")
    assert list(scores) == [id(first)]
    assert final_score(task, [first, second], ["<think>hidden</think>first", "second"], scores) == {"metric": 0.5}
    task.process_results.assert_called_once_with({"text": 0}, ["first", "second"])


def test_saturation_defers_excess_work_and_scores_every_document_once(output):
    started, release = Event(), Event()
    task = output.task
    scores = {}

    def score(doc, predictions):
        started.set()
        assert release.wait(timeout=5)
        return {"metric": doc["image"]}

    task.process_results.side_effect = score
    with prefetch_judgments([output], None, 1, scores) as offer:
        try:
            for req in task.instances:
                offer(req, "answer")
            assert started.wait(timeout=2)
            assert len(scores) == 2
            assert not release.is_set()
        finally:
            release.set()
    assert [final_score(task, [r], ["answer"], scores)["metric"] for r in task.instances] == [0, 1, 2]
    assert task.process_results.call_count == 3


@pytest.mark.parametrize("reason", ["unmarked", "budget", "custom_filter", "auto_strip", "repeated", "local", "padding"])
def test_unsupported_work_stays_on_normal_path(output, reason, monkeypatch):
    task = output.task
    if reason == "unmarked":
        task.config.process_results = None
    elif reason == "budget":
        usage_metrics.set_budget(100)
    elif reason == "custom_filter":
        task._filters = [build_filter_ensemble("none", [["lowercase", None]])]
    elif reason == "auto_strip":
        task.config.auto_strip_thinking = True
    elif reason == "repeated":
        task.config.repeats = 2
    elif reason == "local":
        monkeypatch.setenv("API_TYPE", "local")
    else:
        for req in task.instances:
            req.metadata["__padding_only__"] = True
    with prefetch_judgments([output], None, 1, {}) as offer:
        assert offer is None
    task.process_results.assert_not_called()


def test_judge_exception_is_propagated_without_resubmission(output):
    scores = {}
    task = output.task
    task.process_results.side_effect = RuntimeError("provider failed")
    req = task.instances[0]
    with prefetch_judgments([output], None, 1, scores) as offer:
        offer(req, "answer")
    with pytest.raises(RuntimeError, match="provider failed"):
        final_score(task, [req], ["answer"], scores)
    task.process_results.assert_called_once()


def test_mismatched_input_cannot_silently_reuse_a_judgment(output):
    scores = {}
    req = output.task.instances[0]
    with prefetch_judgments([output], None, 1, scores) as offer:
        offer(req, "answer")
    with pytest.raises(RuntimeError, match="differs"):
        final_score(output.task, [req], ["other answer"], scores)
    output.task.process_results.assert_called_once()
