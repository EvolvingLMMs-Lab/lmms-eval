"""OCRBench v1 aggregation must not carry scores over between evaluations."""

from types import SimpleNamespace

from lmms_eval.tasks.ocrbench import utils


def _results(score):
    return [{"question_type": "Regular Text Recognition", "score": score}, {"question_type": "Doc-oriented VQA", "score": score}]


def test_aggregate_does_not_accumulate_across_calls(tmp_path):
    args = SimpleNamespace(output_path=str(tmp_path))
    first = utils.ocrbench_aggregate_accuracy(_results(1), args)
    second = utils.ocrbench_aggregate_accuracy(_results(1), args)
    assert first == 2 / 1000
    assert second == first
