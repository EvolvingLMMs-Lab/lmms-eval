import importlib.util
from unittest.mock import Mock

import pytest

from lmms_eval.tasks.egothink import utils


def _reply(content):
    response = Mock()
    response.json.return_value = {"model": "fake-judge", "choices": [{"message": {"content": content}}]}
    return response


@pytest.fixture
def post(monkeypatch):
    post = Mock(return_value=_reply("Close enough. Rating: [[1]]"))
    monkeypatch.setattr(utils.requests, "post", post)
    monkeypatch.setattr(utils.time, "sleep", lambda _: None)
    return post


def test_judge_request_names_the_model_and_uses_bearer_auth(monkeypatch, post):
    monkeypatch.setitem(utils.headers, "Authorization", "Bearer sk-test")

    rating, _, eval_model = utils.judge_single("What am I doing?", "Washing cups.", "washing cups")

    assert (rating, eval_model) == (1, "fake-judge")
    payload = post.call_args.kwargs["json"]
    assert payload["model"] == utils.GPT_EVAL_MODEL_NAME
    sent_headers = post.call_args.kwargs["headers"]
    assert sent_headers["Authorization"] == "Bearer sk-test"
    assert "api-key" not in sent_headers


def test_failed_judge_call_scores_minus_one(post):
    post.side_effect = utils.requests.exceptions.ConnectionError("judge down")

    rating, judgment, _ = utils.judge_single("What am I doing?", "Washing cups.", "washing cups")

    assert (rating, judgment) == (-1, "")
    assert post.call_count == utils.API_MAX_RETRY


def test_azure_judge_request_keeps_the_api_key_header(monkeypatch):
    monkeypatch.setenv("API_TYPE", "azure")
    monkeypatch.setenv("AZURE_API_KEY", "az-test")
    spec = importlib.util.spec_from_file_location("egothink_utils_azure", utils.__file__)
    azure = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(azure)
    post = Mock(return_value=_reply("Close enough. Rating: [[1]]"))
    monkeypatch.setattr(azure.requests, "post", post)

    rating, _, _ = azure.judge_single("What am I doing?", "Washing cups.", "washing cups")

    assert rating == 1
    sent_headers = post.call_args.kwargs["headers"]
    assert sent_headers["api-key"] == "az-test"
    assert "Authorization" not in sent_headers


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        ([1, 0.5, 0, 1], 0.625),
        ([1, -1, 0.5, -1], 0.75),
    ],
    ids=["all-judged", "some-failed"],
)
def test_aggregate_drops_failed_judgments(scores, expected):
    results = [{"question_id": i, "score": score} for i, score in enumerate(scores)]

    assert utils.egothink_aggregate_results(results) == pytest.approx(expected)


def test_aggregate_without_any_judgment_reports_no_score():
    results = [{"question_id": i, "score": -1} for i in range(3)]

    assert utils.egothink_aggregate_results(results) is None


def test_judge_outage_gives_no_score_instead_of_minus_one(post):
    post.side_effect = utils.requests.exceptions.ConnectionError("judge down")
    doc = {"id": "0_Activity", "question": "What am I doing?", "answer": "Washing cups."}

    result = utils.egothink_process_results(doc, ["Washing cups."])["gpt_eval_score"]

    assert result["score"] == -1
    assert utils.egothink_aggregate_results([result, result]) is None
