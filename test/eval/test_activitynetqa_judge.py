import importlib
from types import SimpleNamespace

import pytest


@pytest.fixture
def activitynetqa_utils(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    return importlib.import_module("lmms_eval.tasks.activitynetqa.utils")


def _sample_doc():
    return {
        "question": "what is the person doing",
        "answer": "dancing",
        "video_name": "v_1",
        "question_id": "v_1_0",
        "type": 1,
    }


@pytest.mark.parametrize(
    "review,expected",
    [
        ("{'pred': 'yes', 'score': 4}", ["yes", 4]),
        ("{'pred': 'Yes, correct', 'score': 5}", ["yes", 5]),
        ("{'pred': 'NO', 'score': 1}", ["no", 1]),
        ("Result: {'pred': 'yes', 'score': 4.8}.", ["yes", 4]),
        ("```python\n{'pred': 'no', 'score': 0}\n```", ["no", 0]),
    ],
)
def test_parse_score_valid_replies(activitynetqa_utils, review, expected):
    assert activitynetqa_utils.parse_score(review) == expected


@pytest.mark.parametrize(
    "review",
    [
        "",
        "Sorry, I can't evaluate this.",
        "{'pred': 'yes', 'score': }",
        "{'pred': 'yes', 'score': 'not-a-number'}",
        "{'pred': 'yes'}",
        "{'score': 4}",
        "{1, 2, 3}",
        "{'pred': None, 'score': 4}",
        None,
    ],
)
def test_parse_score_unparseable_returns_fallback(activitynetqa_utils, review):
    assert activitynetqa_utils.parse_score(review) == ["no", 0]


@pytest.mark.parametrize(
    "reply,expected_correctness,expected_score",
    [
        ("{'pred': 'yes', 'score': 4}", "yes", 4),
        ("", "no", 0),
        ("Sorry, I can't evaluate this.", "no", 0),
        ("{'pred': 'yes', 'score': }", "no", 0),
        ("{'pred': 'yes', 'score': 'bad'}", "no", 0),
    ],
)
def test_process_results_handles_valid_and_failed_judge_replies(activitynetqa_utils, monkeypatch, reply, expected_correctness, expected_score):
    monkeypatch.setattr(activitynetqa_utils, "get_eval", lambda *args, **kwargs: (reply, "judge"))

    out = activitynetqa_utils.activitynetqa_process_results(_sample_doc(), ["dancing"])

    for metric_key in ("gpt_eval_score", "gpt_eval_accuracy"):
        assert out[metric_key]["Correctness"] == expected_correctness
        assert out[metric_key]["score"] == expected_score


def test_process_results_aggregates_cleanly_after_unparseable_reply(activitynetqa_utils, monkeypatch):
    replies = iter(["{'pred': 'yes', 'score': 4}", ""])
    monkeypatch.setattr(activitynetqa_utils, "get_eval", lambda *args, **kwargs: (next(replies), "judge"))

    first = activitynetqa_utils.activitynetqa_process_results(_sample_doc(), ["dancing"])
    second = activitynetqa_utils.activitynetqa_process_results(_sample_doc(), ["dancing"])

    args = SimpleNamespace()
    accuracy = activitynetqa_utils.activitynetqa_aggregate_accuracy([first["gpt_eval_accuracy"], second["gpt_eval_accuracy"]], args)
    score = activitynetqa_utils.activitynetqa_aggregate_score([first["gpt_eval_score"], second["gpt_eval_score"]], args)

    assert accuracy == 50.0
    assert score == 2.0


def test_gpt_eval_handles_unparseable_judge_reply(activitynetqa_utils, monkeypatch):
    replies = iter(["{'pred': 'yes', 'score': 5}", "", "Sorry, I can't evaluate this."])
    monkeypatch.setattr(activitynetqa_utils, "get_eval", lambda *args, **kwargs: (next(replies), "judge"))

    rows = [
        {"video_name": "v_1", "Q": "q1", "A": "a1", "pred": "a1", "question_id": "1", "type": 1},
        {"video_name": "v_2", "Q": "q2", "A": "a2", "pred": "a2", "question_id": "2", "type": 1},
        {"video_name": "v_3", "Q": "q3", "A": "a3", "pred": "a3", "question_id": "3", "type": 1},
    ]

    evaluated = activitynetqa_utils.activitynetqa_gpt_eval(rows, SimpleNamespace())

    assert [(r["Correctness"], r["score"]) for r in evaluated] == [("yes", 5), ("no", 0), ("no", 0)]


def test_process_results_flags_unparseable_judge_reply(activitynetqa_utils, monkeypatch):
    replies = iter(["{'pred': 'yes', 'score': 4}", "Sorry, I can't evaluate this."])
    monkeypatch.setattr(activitynetqa_utils, "get_eval", lambda *args, **kwargs: (next(replies), "judge"))

    ok = activitynetqa_utils.activitynetqa_process_results(_sample_doc(), ["dancing"])
    failed = activitynetqa_utils.activitynetqa_process_results(_sample_doc(), ["dancing"])

    for metric_key in ("gpt_eval_score", "gpt_eval_accuracy"):
        assert ok[metric_key]["judge_failed"] is False
        assert failed[metric_key]["judge_failed"] is True


def test_process_results_flags_judge_request_error(activitynetqa_utils, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("judge down")

    monkeypatch.setattr(activitynetqa_utils, "get_eval", boom)

    out = activitynetqa_utils.activitynetqa_process_results(_sample_doc(), ["dancing"])

    assert out["gpt_eval_accuracy"]["judge_failed"] is True
    assert out["gpt_eval_accuracy"]["score"] == 0


def test_aggregate_warns_with_number_of_failed_judge_rows(activitynetqa_utils):
    from loguru import logger

    rows = [{"Correctness": "yes", "score": 4, "judge_failed": False}] + [{"Correctness": "no", "score": 0, "judge_failed": True}] * 3
    messages = []
    sink_id = logger.add(lambda m: messages.append(str(m)), level="WARNING")
    try:
        assert activitynetqa_utils.activitynetqa_aggregate_accuracy(rows, SimpleNamespace()) == 25.0
    finally:
        logger.remove(sink_id)

    assert any("3/4" in m for m in messages)


def test_aggregate_is_silent_when_no_judge_row_failed(activitynetqa_utils):
    from loguru import logger

    rows = [{"Correctness": "yes", "score": 4}, {"Correctness": "no", "score": 0, "judge_failed": False}]
    messages = []
    sink_id = logger.add(lambda m: messages.append(str(m)), level="WARNING")
    try:
        activitynetqa_utils.activitynetqa_aggregate_score(rows, SimpleNamespace())
    finally:
        logger.remove(sink_id)

    assert messages == []
