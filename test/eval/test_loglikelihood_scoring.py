"""Built-in scoring of ``output_type: loglikelihood`` tasks.

Loglikelihood backends return ``(nll, is_greedy)`` for each request, where
``nll`` is the continuation's negative log-likelihood (see the argmin in the
multiple_choice branch and ``Qwen3_VL.loglikelihood``). The evaluator passes
``process_results`` one response per request, so a loglikelihood document
arrives as ``[(nll, is_greedy)]``.
"""

import math
from types import SimpleNamespace

import pytest

import lmms_eval.api.metrics  # noqa: F401 - registers the built-in metrics
from lmms_eval.api.registry import (
    DEFAULT_METRIC_REGISTRY,
    METRIC_REGISTRY,
    get_metric_aggregation,
    is_higher_better,
)
from lmms_eval.api.task import ConfigurableTask
from lmms_eval.filters.selection import TakeFirstFilter


def _loglikelihood_task(metrics=None):
    """A task shell with the default loglikelihood metrics, without loading a dataset."""
    task = object.__new__(ConfigurableTask)
    task.OUTPUT_TYPE = "loglikelihood"
    task._config = SimpleNamespace(process_results=None, task="loglikelihood-scoring")
    names = metrics or DEFAULT_METRIC_REGISTRY["loglikelihood"]
    task._metric_fn_list = {name: METRIC_REGISTRY[name] for name in names}
    return task


def _score(task, backend_response):
    """Score one document the way the evaluator does: take_first filter, then one entry per request."""
    filtered = list(TakeFirstFilter().apply([[backend_response]], None))[0]
    return ConfigurableTask.process_results.retry_with(stop=lambda *_args, **_kwargs: True)(task, {}, [filtered])


def test_loglikelihood_document_is_scored_from_its_single_request():
    task = _loglikelihood_task()

    scores = _score(task, (2.5, True))

    assert scores["acc"] == 1
    assert scores["perplexity"] == pytest.approx(-2.5)


def test_perplexity_is_exp_of_mean_negative_log_likelihood():
    task = _loglikelihood_task()
    aggregate = get_metric_aggregation("perplexity")

    items = [_score(task, (nll, False))["perplexity"] for nll in (1.0, 3.0)]

    assert aggregate(items) == pytest.approx(math.exp(2.0))


def test_lower_negative_log_likelihood_gives_lower_perplexity():
    task = _loglikelihood_task(["perplexity"])
    aggregate = get_metric_aggregation("perplexity")

    better = aggregate([_score(task, (nll, False))["perplexity"] for nll in (0.5, 1.0)])
    worse = aggregate([_score(task, (nll, False))["perplexity"] for nll in (2.0, 4.0)])

    assert is_higher_better("perplexity") is False
    assert better < worse
    assert better >= 1.0
