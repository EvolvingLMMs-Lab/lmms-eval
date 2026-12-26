"""Offline checks for judge attribution across overlapping tasks."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from lmms_eval.models.model_utils import usage_metrics as usage


@pytest.fixture(autouse=True)
def clean_usage():
    usage.reset_usage_metrics()
    yield
    usage.reset_usage_metrics()


def test_concurrent_judges_keep_separate_task_names():
    usage.set_task_context("evaluator")
    both_active = Barrier(2, timeout=5)

    def score(name, tokens):
        with usage.judge_task_context(name):
            both_active.wait()
            usage.log_usage("judge", source="judge", input_tokens=tokens)
            both_active.wait()

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(score, "first", 3)
        second = pool.submit(score, "second", 7)
        first.result()
        second.result()

    totals = usage.summarize_usage_metrics()["by_task"]
    assert {task: stats["input_tokens"] for task, stats in totals.items()} == {"first": 3, "second": 7}


def test_judge_context_restores_after_error_and_respects_explicit_task():
    usage.set_task_context("evaluator")
    with usage.judge_task_context("outer"):
        with pytest.raises(RuntimeError, match="failure"), usage.judge_task_context("inner"):
            raise RuntimeError("failure")
        usage.log_usage("judge", source="judge", input_tokens=1)
        usage.log_usage("judge", source="judge", task_name="explicit", input_tokens=2)
        usage.log_usage("model", input_tokens=4)
    usage.log_usage("judge", source="judge", input_tokens=8)

    totals = usage.summarize_usage_metrics()["by_task"]
    assert {task: stats["input_tokens"] for task, stats in totals.items()} == {"outer": 1, "explicit": 2, "evaluator": 12}


def test_token_budget_detected_before_any_calls():
    assert not usage.has_token_budget()
    usage.set_budget(0)
    assert usage.has_token_budget()
    assert not usage.is_budget_exceeded()
    usage.set_budget(None)
    assert not usage.has_token_budget()
