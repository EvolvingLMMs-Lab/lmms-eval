import json
import threading
import time
from types import SimpleNamespace

import pytest

from lmms_eval.api.instance import Instance, TokenCounts
from lmms_eval.evaluator import _process_document_results, _thread_map_ordered


def test_thread_map_runs_concurrently_and_returns_input_order():
    barrier = threading.Barrier(4, timeout=5)
    completion_order = []
    completion_lock = threading.Lock()

    def work(value):
        barrier.wait()
        time.sleep((3 - value) * 0.01)
        with completion_lock:
            completion_order.append(value)
        return value * 10

    results = _thread_map_ordered(work, range(4), max_workers=4)

    assert completion_order != [0, 1, 2, 3]
    assert results == [0, 10, 20, 30]


def test_thread_map_one_worker_is_serial():
    completion_order = []

    def work(value):
        completion_order.append(value)
        return value

    assert _thread_map_ordered(work, range(4), max_workers=1) == [0, 1, 2, 3]
    assert completion_order == [0, 1, 2, 3]


def test_thread_map_rejects_non_positive_worker_count():
    with pytest.raises(ValueError, match="at least 1"):
        _thread_map_ordered(lambda value: value, [], max_workers=0)


def test_process_document_results_preserves_serial_scoring_and_logging_contract():
    doc = {"question": "What is the answer?", "target": "Paris", "image": b"binary-image"}
    request = Instance(
        request_type="generate_until",
        arguments=("prompt", {"until": ["stop"]}, None, 5, "test_task", "test"),
        idx=0,
        metadata={"task": "test_task", "doc_id": 5, "repeats": 1},
    )
    request.doc = doc
    request.resps = ["<think>private chain</think> Paris"]
    request.filtered_resps["default"] = "<think>private chain</think> Paris"
    request.token_counts = [TokenCounts(input_tokens=11, output_tokens=7)]

    seen_results = []

    class FakeTask:
        config = SimpleNamespace(repeats=1)

        def process_results(self, current_doc, results):
            assert current_doc is doc
            seen_results.append(results)
            return {"accuracy": float(results == ["Paris"])}

        def doc_to_target(self, current_doc):
            return current_doc["target"]

    processed = _process_document_results(
        (5, doc, [request]),
        task=FakeTask(),
        filter_key="default",
        reasoning_tags=[["<think>", "</think>"]],
        log_samples=True,
    )

    assert seen_results == [["Paris"]]
    assert processed.metrics == {"accuracy": 1.0}
    assert processed.per_sample_scores == {}
    assert processed.logged_sample["doc_id"] == 5
    assert processed.logged_sample["doc"] == {"question": "What is the answer?", "target": "Paris"}
    assert processed.logged_sample["target"] == "Paris"
    assert processed.logged_sample["resps"] == [["<think>private chain</think> Paris"]]
    assert processed.logged_sample["filtered_resps"] == ["Paris"]
    assert processed.logged_sample["token_counts"] == [{"input_tokens": 11, "output_tokens": 7}]
    assert processed.logged_sample["accuracy"] == 1.0


def test_process_document_results_computes_repeat_scores():
    doc = {"target": "A"}
    requests = []
    for index, response in enumerate(("A", "B")):
        request = Instance(
            request_type="generate_until",
            arguments=("prompt", {}, None, 3, "test_task", "test"),
            idx=index,
            metadata={"task": "test_task", "doc_id": 3, "repeats": 2},
        )
        request.doc = doc
        request.filtered_resps["default"] = response
        requests.append(request)

    class FakeTask:
        config = SimpleNamespace(repeats=2)

        def process_results(self, current_doc, results):
            return {"accuracy": float(results[0] == current_doc["target"])}

    processed = _process_document_results(
        (3, doc, requests),
        task=FakeTask(),
        filter_key="default",
        reasoning_tags=None,
        log_samples=False,
    )

    assert processed.metrics == {"accuracy": 1.0}
    assert processed.per_sample_scores == {"accuracy": [1.0, 0.0]}
    assert processed.logged_sample is None


def _repeated_request(responses, doc_id=7):
    """Build a request the way the evaluator does under ``--repeats K``.

    The task creates one ``Instance`` per document and the evaluator sends it
    to the model ``K`` times, so the instance holds ``K`` raw responses.
    """
    request = Instance(
        request_type="generate_until",
        arguments=("prompt", {}, None, doc_id, "test_task", "test"),
        idx=0,
        metadata={"task": "test_task", "doc_id": doc_id, "repeats": len(responses)},
    )
    request.resps = list(responses)
    return request


def _apply_ensembles(task, request, doc):
    for ensemble in task._filters:
        ensemble.apply([request], [doc])


def test_process_document_results_scores_every_repeat_of_one_request():
    from lmms_eval.filters import build_filter_ensemble

    doc = {"target": "4"}

    class FakeTask:
        config = SimpleNamespace(repeats=3)
        _cli_repeats = True
        _filters = [build_filter_ensemble("none", [["take_first", None]])]

        def process_results(self, current_doc, results):
            return {"acc": float(results[0].strip() == current_doc["target"])}

    task = FakeTask()
    request = _repeated_request(["4", "5", "4"])
    _apply_ensembles(task, request, doc)

    processed = _process_document_results((7, doc, [request]), task=task, filter_key="none", reasoning_tags=None, log_samples=False)

    assert processed.metrics == {"acc": 1.0}
    assert processed.per_sample_scores == {"acc": [1.0, 0.0, 1.0]}


def test_process_document_results_runs_the_filter_pipeline_on_each_repeat():
    from lmms_eval.filters import build_filter_ensemble

    doc = {"target": "18"}

    class FakeTask:
        config = SimpleNamespace(repeats=3)
        _cli_repeats = True
        _filters = [
            build_filter_ensemble("strict-match", [["regex", {"regex_pattern": "#### (\\-?[0-9\\.\\,]+)"}], ["take_first", None]]),
            build_filter_ensemble("none", [["take_first", None]]),
        ]

        def process_results(self, current_doc, results):
            return {"exact_match": float(results[0] == current_doc["target"])}

    task = FakeTask()
    request = _repeated_request(["so #### 18", "<think>#### 18</think> #### 17", "no idea"])
    _apply_ensembles(task, request, doc)

    strict = _process_document_results(
        (7, doc, [request]),
        task=task,
        filter_key="strict-match",
        reasoning_tags=[["<think>", "</think>"]],
        log_samples=False,
    )
    # The regex filter must see each raw response; the second one keeps its
    # reasoning block for the regex, so the first "#### 18" match is read.
    assert strict.per_sample_scores == {"exact_match": [1.0, 1.0, 0.0]}
    assert request.resps == ["so #### 18", "<think>#### 18</think> #### 17", "no idea"]


def test_repeats_produce_stability_metrics_in_task_output():
    from lmms_eval.evaluator_utils import TaskOutput
    from lmms_eval.filters import build_filter_ensemble

    docs = [{"target": "4"}, {"target": "2"}]
    repeat_responses = [["4", "5", "4"], ["2", "2", "2"]]

    class FakeTask:
        config = SimpleNamespace(repeats=3)
        _cli_repeats = True
        _filters = [build_filter_ensemble("none", [["take_first", None]])]

        def process_results(self, current_doc, results):
            return {"acc": float(results[0] == current_doc["target"])}

        def aggregation(self):
            return {"acc": lambda items: sum(items) / len(items)}

    task = FakeTask()
    task_output = TaskOutput(task=task, task_name="test_task", task_config={"repeats": 3})
    for doc_id, (doc, responses) in enumerate(zip(docs, repeat_responses)):
        request = _repeated_request(responses, doc_id=doc_id)
        _apply_ensembles(task, request, doc)
        processed = _process_document_results((doc_id, doc, [request]), task=task, filter_key="none", reasoning_tags=None, log_samples=False)
        for metric_name, scores in processed.per_sample_scores.items():
            task_output.per_sample_metrics[(metric_name, "none")].append(scores)

    task_output.calculate_stability_metrics()

    assert task_output.agg_metrics["acc_expected_accuracy,none"] == pytest.approx(5 / 6)
    assert task_output.agg_metrics["acc_consensus_accuracy,none"] == 1.0
    assert task_output.agg_metrics["acc_consistency_rate,none"] == 0.5
    assert task_output.agg_metrics["acc_internal_variance,none"] == pytest.approx((1 / 3) / 2)


def test_yaml_repeats_with_take_first_k_keep_the_default_scoring():
    """Tasks that set ``repeats`` in YAML score all responses together; no per-repeat split, no crash."""
    from lmms_eval.filters import build_filter_ensemble

    doc = {"target": "4"}

    class FakeTask:
        config = SimpleNamespace(repeats=8)
        _filters = [build_filter_ensemble("none", [["take_first_k", {"k": 8}]]), build_filter_ensemble("maj@8", [["take_first_k", {"k": 8}], ["majority_vote", None]])]

        def process_results(self, current_doc, results):
            return {"hit": float(current_doc["target"] in results[0]), "n": float(len(results[0]))}

    task = FakeTask()
    request = _repeated_request(["1", "2", "4", "4", "4", "5", "6", "7"])
    _apply_ensembles(task, request, doc)

    for key in ("none", "maj@8"):
        processed = _process_document_results((7, doc, [request]), task=task, filter_key=key, reasoning_tags=None, log_samples=False)
        assert processed.per_sample_scores == {}
        # take_first_k sees all 8 responses; majority_vote reduces them to one value.
        assert processed.metrics["hit"] == 1.0


def test_cli_repeats_with_mismatched_response_count_warns_and_skips():
    from loguru import logger

    from lmms_eval import evaluator
    from lmms_eval.filters import build_filter_ensemble

    doc = {"target": "4"}

    class FakeTask:
        config = SimpleNamespace(repeats=3, task="mismatch_task")
        _cli_repeats = True
        _filters = [build_filter_ensemble("none", [["take_first", None]])]

        def process_results(self, current_doc, results):
            return {"acc": float(results[0] == current_doc["target"])}

    task = FakeTask()
    request = _repeated_request(["4", "5"])
    request.metadata["repeats"] = 3
    _apply_ensembles(task, request, doc)

    messages = []
    sink_id = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    evaluator._REPEAT_MISMATCH_WARNED.discard("mismatch_task")
    try:
        processed = _process_document_results((7, doc, [request]), task=task, filter_key="none", reasoning_tags=None, log_samples=False)
    finally:
        logger.remove(sink_id)
    assert processed.per_sample_scores == {}
    assert any("mismatch_task" in message and "expected 3 responses" in message for message in messages)


def test_logged_resps_keep_the_raw_generation_when_a_filter_extracts_the_answer():
    doc = {"target": "B"}
    request = Instance(
        request_type="generate_until",
        arguments=("prompt", {"until": ["stop"]}, None, 0, "test_task", "test"),
        idx=0,
        metadata={"task": "test_task", "doc_id": 0, "repeats": 1},
    )
    request.doc = doc
    raw = "<think>B or C?</think> The answer is (B) because it is larger."
    request.resps = [raw]
    request.filtered_resps["flexible-extract"] = "B"  # what a regex/MCQ filter keeps
    request.token_counts = [None]

    class FakeTask:
        config = SimpleNamespace(repeats=1)

        def process_results(self, current_doc, results):
            return {"exact_match": float(results == ["B"])}

        def doc_to_target(self, current_doc):
            return current_doc["target"]

    for reasoning_tags in ([["<think>", "</think>"]], None):
        request.filtered_resps["flexible-extract"] = "B"
        processed = _process_document_results((0, doc, [request]), task=FakeTask(), filter_key="flexible-extract", reasoning_tags=reasoning_tags, log_samples=True)
        assert processed.logged_sample["resps"] == [[raw]]
        assert processed.logged_sample["filtered_resps"] == ["B"]
        assert processed.metrics == {"exact_match": 1.0}


def test_samples_file_keeps_the_raw_generation_next_to_the_extracted_answer(tmp_path):
    from lmms_eval.loggers.evaluation_tracker import EvaluationTracker

    doc = {"target": "B"}
    request = Instance(
        request_type="generate_until",
        arguments=("prompt", {"until": ["stop"]}, None, 0, "test_task", "test"),
        idx=0,
        metadata={"task": "test_task", "doc_id": 0, "repeats": 1},
    )
    request.doc = doc
    raw = "The answer is (B) because it is larger."
    request.resps = [raw]
    request.filtered_resps["flexible-extract"] = "B"
    request.token_counts = [None]

    class FakeTask:
        config = SimpleNamespace(repeats=1)

        def process_results(self, current_doc, results):
            return {"exact_match": 1.0}

        def doc_to_target(self, current_doc):
            return current_doc["target"]

    processed = _process_document_results((0, doc, [request]), task=FakeTask(), filter_key="flexible-extract", reasoning_tags=[["<think>", "</think>"]], log_samples=True)
    tracker = EvaluationTracker(output_path=str(tmp_path))
    tracker.date_id = "run"  # normally set when the aggregated results are saved
    tracker.general_config_tracker.model_name_sanitized = "model"
    tracker.save_results_samples("test_task", [processed.logged_sample])

    (samples_file,) = tmp_path.rglob("*_samples_test_task.jsonl")
    saved = json.loads(samples_file.read_text().splitlines()[0])
    assert saved["resps"] == [raw]
    assert saved["filtered_resps"] == "B"
