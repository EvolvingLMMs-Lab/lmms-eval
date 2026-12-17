"""LiveBench aggregation when judge calls fail.

A sample whose judge call fails gets rating -1, which ``livebench_aggregate_results``
leaves out. When every call fails (the judge is down), the total must not divide by zero.
"""

import importlib.util

import pytest


@pytest.fixture(scope="module", params=["utils", "utils_v2"])
def live_bench(request):
    """The task module: 2024-06/07 use ``utils``, 2024-09 uses ``utils_v2``."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("OPENAI_API_KEY", "test-key")
        spec = importlib.util.find_spec(f"lmms_eval.tasks.live_bench.{request.param}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


def _result(module, rating, sample_id):
    # Shape of livebench_process_results output: rating -1 is what a failed judge call returns.
    return {"rating": rating, "explanation": "Connection error." if rating == -1 else "ok", "model_name": "gpt-4o", "subtask": module.SUBTASKS[0], "id": sample_id}


def test_every_judgment_failed_gives_no_score_instead_of_raising(live_bench):
    results = [_result(live_bench, -1, str(i)) for i in range(3)]

    assert live_bench.livebench_aggregate_results(results) is None


def test_failed_judgments_are_left_out_of_the_score(live_bench):
    results = [_result(live_bench, -1, "1"), _result(live_bench, 8, "2"), _result(live_bench, 6, "3")]

    assert live_bench.livebench_aggregate_results(results) == pytest.approx(70.0)
