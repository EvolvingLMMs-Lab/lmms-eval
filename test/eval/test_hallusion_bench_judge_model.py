import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from lmms_eval.tasks.hallusion_bench import evaluate_hb as hb
from lmms_eval.tasks.hallusion_bench import utils as hb_utils

RETIRED_MODEL = "gpt-4"


def _sample(figure_id="1", prediction="Yes, it is."):
    return {
        "category": "VD",
        "subcategory": "illusion",
        "visual_input": "1",
        "set_id": "0",
        "figure_id": figure_id,
        "question_id": "0",
        "question": "Is the left line longer?",
        "gt_answer": "1",
        "gt_answer_details": "Yes, it is.",
        "model_prediction": prediction,
    }


class _Judge:
    """Records each payload the real judge code posts and answers with a fixed verdict."""

    def __init__(self, verdict="correct"):
        self.verdict = verdict
        self.payloads = []

    def post(self, url, headers=None, json=None, timeout=None):
        self.payloads.append(json)
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"choices": [{"message": {"content": self.verdict}}]})


@pytest.fixture
def openai_judge(monkeypatch):
    monkeypatch.setattr(hb_utils, "API_TYPE", "openai")
    monkeypatch.delenv("MODEL_VERSION", raising=False)
    judge = _Judge()
    monkeypatch.setattr(hb_utils.requests, "post", judge.post)
    return judge


def _evaluate(tmp_path, **kwargs):
    return hb_utils.evaluate_by_chatgpt([_sample()], output_entry="model_prediction", correctness_entry="judged", save_json_path=str(tmp_path / "out.json"), **kwargs)


def test_openai_judge_default_is_not_the_shut_down_gpt_4(openai_judge, tmp_path):
    _evaluate(tmp_path)

    assert [payload["model"] for payload in openai_judge.payloads] == ["gpt-4o-2024-11-20"]


def test_model_version_selects_the_openai_judge(openai_judge, tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_VERSION", "my-judge")

    _evaluate(tmp_path)

    assert [payload["model"] for payload in openai_judge.payloads] == ["my-judge"]


def test_empty_model_version_falls_back_to_the_default(openai_judge, tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_VERSION", "")

    _evaluate(tmp_path)

    assert [payload["model"] for payload in openai_judge.payloads] == ["gpt-4o-2024-11-20"]


def test_explicit_gpt_model_argument_still_wins(openai_judge, tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_VERSION", "my-judge")

    _evaluate(tmp_path, gpt_model="caller-judge")

    assert [payload["model"] for payload in openai_judge.payloads] == ["caller-judge"]


@pytest.mark.parametrize("model_version", [None, "my-judge"])
def test_azure_payload_still_sends_no_model(openai_judge, tmp_path, monkeypatch, model_version):
    monkeypatch.setattr(hb_utils, "API_TYPE", "azure")
    if model_version:
        monkeypatch.setenv("MODEL_VERSION", model_version)

    _evaluate(tmp_path)

    assert len(openai_judge.payloads) == 1
    assert "model" not in openai_judge.payloads[0]


@pytest.mark.parametrize(("model_version", "expected"), [(None, "gpt-4o-2024-11-20"), ("my-judge", "my-judge")])
def test_check_same_by_chatgpt_uses_the_same_judge_model(openai_judge, tmp_path, monkeypatch, model_version, expected):
    if model_version:
        monkeypatch.setenv("MODEL_VERSION", model_version)
    openai_judge.verdict = "same"
    data = [_sample(figure_id="0"), _sample(figure_id="1")]

    hb_utils.check_same_by_chatgpt(data, output_entry="model_prediction", save_json_path=str(tmp_path / "same.json"))

    assert [payload["model"] for payload in openai_judge.payloads] == [expected, expected]


def test_well_formed_answer_keeps_its_score_and_prompt(openai_judge, tmp_path):
    """Only the model name changed: the prompt, max_tokens and verdict parsing stay as they were."""
    args = SimpleNamespace(output_path=str(tmp_path))

    assert hb.hb_aggregation_result_aAcc([_sample()], args) == 100.0

    (payload,) = openai_judge.payloads
    assert sorted(payload) == ["max_tokens", "messages", "model"]
    assert payload["max_tokens"] == 16
    prompt = payload["messages"][0]["content"]
    assert prompt.startswith("Imagine you are an intelligent teacher.")
    assert "Reference answer: Yes, it is.\nPrediction answer:Yes, it is.\nOutput:" in prompt


class _RetiredGpt4Handler(BaseHTTPRequestHandler):
    """Local chat-completions server that, like the OpenAI API after 2026-10-23, rejects gpt-4."""

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        self.server.models.append(payload.get("model"))
        if payload.get("model") == RETIRED_MODEL:
            status, body = 404, {"error": {"code": "model_not_found", "message": "The model `gpt-4` does not exist."}}
        else:
            status, body = 200, {"choices": [{"message": {"content": "correct"}}]}
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        return


def test_right_answer_scores_100_when_the_api_rejects_gpt_4(tmp_path, monkeypatch):
    """The real requests path: on main every call 404s, the judge falls back to 'unclear' and aAcc is 0."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RetiredGpt4Handler)
    server.models = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(hb_utils, "API_TYPE", "openai")
    monkeypatch.setattr(hb_utils, "API_URL", f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions")
    monkeypatch.setattr(hb_utils, "headers", {"Authorization": "Bearer offline-judge", "Content-Type": "application/json"})
    monkeypatch.setattr(hb_utils.time, "sleep", lambda seconds: None)
    monkeypatch.delenv("MODEL_VERSION", raising=False)
    try:
        aacc = hb.hb_aggregation_result_aAcc([_sample()], SimpleNamespace(output_path=str(tmp_path)))
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()

    assert server.models == ["gpt-4o-2024-11-20"]
    assert aacc == 100.0
