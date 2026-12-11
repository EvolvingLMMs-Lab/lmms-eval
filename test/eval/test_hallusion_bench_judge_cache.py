import hashlib
import json
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from lmms_eval.tasks.hallusion_bench import evaluate_hb as hb
from lmms_eval.tasks.hallusion_bench import utils as hb_utils

ANSWERS = ["yes", "no", "yes", "no"]
AZURE_DEPLOYMENT = "https://example.openai.azure.com/openai/deployments/{name}/chat/completions?api-version=2024-10-21"


class _Judge:
    """Stands in for the GPT judge: 'correct' iff the prediction starts with the same Yes/No as the reference."""

    def __init__(self):
        self.calls = 0
        self.models = []

    def post(self, url, headers=None, json=None, timeout=None):
        self.calls += 1
        self.models.append(json.get("model"))
        prompt = json["messages"][0]["content"]
        reference = prompt.split("Reference answer: ")[1].split("\nPrediction answer:")[0]
        prediction = prompt.split("Prediction answer:")[1].split("\nOutput:")[0]
        verdict = "correct" if reference.split()[0].strip(",.").lower() == prediction.split()[0].strip(",.").lower() else "incorrect"
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"choices": [{"message": {"content": verdict}}]})


class _ChatCompletionsHandler(BaseHTTPRequestHandler):
    """Local stand-in that speaks the chat-completions shape the GPT judge posts."""

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        self.server.payloads.append(payload)
        prompt = payload["messages"][0]["content"]
        reference = prompt.split("Reference answer: ")[1].split("\nPrediction answer:")[0]
        prediction = prompt.split("Prediction answer:")[1].split("\nOutput:")[0]
        same_answer = reference.split()[0].strip(",.").lower() == prediction.split()[0].strip(",.").lower()
        verdict = "correct" if same_answer else "incorrect"
        body = json.dumps({"choices": [{"message": {"content": verdict}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        return


@pytest.fixture
def judge(monkeypatch):
    judge = _Judge()
    monkeypatch.setattr(hb_utils.requests, "post", judge.post)
    return judge


@pytest.fixture
def openai_judge(judge, monkeypatch):
    monkeypatch.setattr(hb_utils, "API_TYPE", "openai")
    monkeypatch.delenv("MODEL_VERSION", raising=False)
    return judge


@pytest.fixture
def azure_judge(judge, monkeypatch):
    monkeypatch.setattr(hb_utils, "API_TYPE", "azure")
    monkeypatch.setattr(hb_utils, "API_URL", AZURE_DEPLOYMENT.format(name="judge-a"))
    monkeypatch.delenv("MODEL_VERSION", raising=False)
    return judge


def _results(predictions):
    return [
        {
            "category": "VD",
            "subcategory": "illusion",
            "visual_input": "1",
            "set_id": "0",
            "figure_id": str(i),
            "question_id": "0",
            "question": f"Is it {i}?",
            "gt_answer": "1" if answer == "yes" else "0",
            "gt_answer_details": f"{answer.capitalize()}, it is.",
            "model_prediction": prediction,
        }
        for i, (answer, prediction) in enumerate(zip(ANSWERS, predictions))
    ]


def _right():
    return [answer.capitalize() for answer in ANSWERS]


def _wrong():
    return ["No" if answer == "yes" else "Yes" for answer in ANSWERS]


def test_second_model_does_not_reuse_judgments_of_the_first_in_the_same_output_path(judge, tmp_path):
    args = SimpleNamespace(output_path=str(tmp_path))

    assert hb.hb_aggregation_result_aAcc(_results(_right()), args) == 100.0
    assert hb.hb_aggregation_result_aAcc(_results(_wrong()), args) == 0.0
    assert judge.calls == 2 * len(ANSWERS)


def test_metrics_of_one_run_share_the_judgments(judge, tmp_path):
    args = SimpleNamespace(output_path=str(tmp_path))
    results = _results(_right())

    assert hb.hb_aggregation_result_aAcc(results, args) == 100.0
    assert hb.hb_aggregation_result_qAcc(results, args) == 100.0
    assert hb.hb_aggregation_result_fAcc(results, args) == 100.0
    assert judge.calls == len(ANSWERS)


@pytest.mark.parametrize("empty_response", [False, True])
def test_exhausted_judge_retries_do_not_cache_a_borrowed_verdict(judge, tmp_path, monkeypatch, empty_response):
    args = SimpleNamespace(output_path=str(tmp_path))
    monkeypatch.setattr(hb_utils.time, "sleep", lambda _: None)

    def fail_after_the_first_verdict(*args, **kwargs):
        if judge.calls:
            if empty_response:
                return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"choices": []})
            raise hb_utils.requests.ConnectionError("judge unavailable")
        return judge.post(*args, **kwargs)

    monkeypatch.setattr(hb_utils.requests, "post", fail_after_the_first_verdict)
    with pytest.raises(RuntimeError, match="HallusionBench judge failed"):
        hb.hb_aggregation_result_aAcc(_results(_right()), args)

    cache_file = next((tmp_path / "gpt_response").glob("hallusion_output_vd_*.json"))
    assert len(json.loads(cache_file.read_text())) == 1

    monkeypatch.setattr(hb_utils.requests, "post", judge.post)
    assert hb.hb_aggregation_result_aAcc(_results(_right()), args) == 100.0
    assert judge.calls == len(ANSWERS)


def test_exhausted_judge_retries_make_exactly_the_configured_attempts_and_say_how_to_resume(judge, tmp_path, monkeypatch):
    args = SimpleNamespace(output_path=str(tmp_path))
    monkeypatch.setattr(hb_utils.time, "sleep", lambda _: None)
    attempts = []

    def fail_after_the_first_verdict(*args, **kwargs):
        if judge.calls:
            attempts.append(1)
            raise hb_utils.requests.ConnectionError("judge unavailable")
        return judge.post(*args, **kwargs)

    monkeypatch.setattr(hb_utils.requests, "post", fail_after_the_first_verdict)
    with pytest.raises(RuntimeError, match="same --output_path") as error:
        hb.hb_aggregation_result_aAcc(_results(_right()), args)

    assert len(attempts) == 3
    assert "1 judgments finished so far" in str(error.value)
    assert isinstance(error.value.__cause__, hb_utils.requests.ConnectionError)


def test_unversioned_cache_judgments_are_recomputed(judge, tmp_path):
    args = SimpleNamespace(output_path=str(tmp_path))
    results = _results(_right())
    cache_file = hb._judge_cache_file("vd", results, args)
    with open(cache_file, "w", encoding="utf-8") as cache:
        json.dump([{**sample, hb.correctness_entry: "0"} for sample in results], cache)

    assert hb.hb_aggregation_result_aAcc(results, args) == 100.0
    assert judge.calls == len(ANSWERS)


@pytest.mark.parametrize("args", [SimpleNamespace(output_path=None), None])
def test_aggregation_without_output_path(judge, tmp_path, monkeypatch, args):
    monkeypatch.chdir(tmp_path)

    assert hb.hb_aggregation_result_aAcc(_results(_right()), args) == 100.0
    assert os.listdir(tmp_path / "gpt_response")


def _cache_files(tmp_path, split="vd"):
    return sorted((tmp_path / "gpt_response").glob(f"hallusion_output_{split}_*.json"))


def _write_gpt_4_era_cache(tmp_path, results):
    """What a run before this fix left behind: every gpt-4 call failed, so every row was judged 'unclear' ("2").

    The file name is the content-only digest that the old _judge_cache_file computed.
    """
    keys = ("category", "subcategory", "set_id", "figure_id", "question_id", "question", "gt_answer_details", "model_prediction")
    digest = hashlib.sha256(json.dumps([[sample[key] for key in keys] for sample in results]).encode()).hexdigest()[:16]
    rows = [dict(sample, gpt4v_output_gpt_check="2", gpt_answer="...\nOutput:unclear") for sample in results]
    path = tmp_path / "gpt_response" / f"hallusion_output_vd_{digest}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))
    return path


def test_upgraded_judge_does_not_reuse_the_gpt_4_era_cache(openai_judge, tmp_path):
    args = SimpleNamespace(output_path=str(tmp_path))
    old = _write_gpt_4_era_cache(tmp_path, _results(_right()))

    assert hb.hb_aggregation_result_aAcc(_results(_right()), args) == 100.0
    assert openai_judge.models == ["gpt-4o-2024-11-20"] * len(ANSWERS)
    assert json.loads(old.read_text())[0]["gpt4v_output_gpt_check"] == "2"


def test_changing_model_version_uses_a_new_cache_file(openai_judge, tmp_path, monkeypatch):
    args = SimpleNamespace(output_path=str(tmp_path))

    monkeypatch.setenv("MODEL_VERSION", "judge-a")
    assert hb.hb_aggregation_result_aAcc(_results(_right()), args) == 100.0
    monkeypatch.setenv("MODEL_VERSION", "judge-b")
    assert hb.hb_aggregation_result_aAcc(_results(_right()), args) == 100.0

    assert openai_judge.models == ["judge-a"] * len(ANSWERS) + ["judge-b"] * len(ANSWERS)
    assert len(_cache_files(tmp_path)) == 2


def test_same_judge_and_predictions_reuse_one_cache_file_across_metrics_and_runs(openai_judge, tmp_path, monkeypatch):
    args = SimpleNamespace(output_path=str(tmp_path))
    monkeypatch.setenv("MODEL_VERSION", "judge-a")

    for _ in range(2):
        assert hb.hb_aggregation_result_aAcc(_results(_right()), args) == 100.0
        assert hb.hb_aggregation_result_qAcc(_results(_right()), args) == 100.0
        assert hb.hb_aggregation_result_fAcc(_results(_right()), args) == 100.0

    assert openai_judge.calls == len(ANSWERS)
    assert len(_cache_files(tmp_path)) == 1


def test_switching_openai_compatible_endpoint_uses_a_new_cache_file(tmp_path, monkeypatch):
    """Two local judges serve the same MODEL_VERSION; the second must be asked, not the first one's cache read."""
    first, second = "http://127.0.0.1:9001/v1/chat/completions", "http://127.0.0.1:9002/v1/chat/completions"
    verdicts = {first: "incorrect", second: "correct"}
    urls = []

    def post(url, headers=None, json=None, timeout=None):
        urls.append(url)
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"choices": [{"message": {"content": verdicts[url]}}]})

    monkeypatch.setattr(hb_utils.requests, "post", post)
    monkeypatch.setattr(hb_utils, "API_TYPE", "openai")
    monkeypatch.setenv("MODEL_VERSION", "judge-a")
    args = SimpleNamespace(output_path=str(tmp_path))

    monkeypatch.setattr(hb_utils, "API_URL", first)
    assert hb.hb_aggregation_result_aAcc(_results(_right()), args) == 0.0
    monkeypatch.setattr(hb_utils, "API_URL", second)
    assert hb.hb_aggregation_result_aAcc(_results(_right()), args) == 100.0

    assert urls == [first] * len(ANSWERS) + [second] * len(ANSWERS)
    files = _cache_files(tmp_path)
    assert len(files) == 2
    assert all(re.fullmatch(r"hallusion_output_vd_[0-9a-f]{16}\.json", path.name) for path in files)

    # Same model, same endpoint again: the cache is reused and nothing is sent.
    assert hb.hb_aggregation_result_aAcc(_results(_right()), args) == 100.0
    assert len(urls) == 2 * len(ANSWERS)
    assert len(_cache_files(tmp_path)) == 2


def test_azure_cache_is_keyed_on_the_deployment_not_model_version(azure_judge, tmp_path, monkeypatch):
    args = SimpleNamespace(output_path=str(tmp_path))

    assert hb.hb_aggregation_result_aAcc(_results(_right()), args) == 100.0
    monkeypatch.setenv("MODEL_VERSION", "ignored-on-azure")
    assert hb.hb_aggregation_result_aAcc(_results(_right()), args) == 100.0
    assert azure_judge.calls == len(ANSWERS)
    assert azure_judge.models == [None] * len(ANSWERS)

    monkeypatch.setattr(hb_utils, "API_URL", AZURE_DEPLOYMENT.format(name="judge-b"))
    assert hb.hb_aggregation_result_aAcc(_results(_right()), args) == 100.0
    assert azure_judge.calls == 2 * len(ANSWERS)
    assert len(_cache_files(tmp_path)) == 2


def test_offline_chat_completions_judge_is_keyed_per_prediction(tmp_path):
    """The real requests path, against a local chat-completions server, not GPT-4."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ChatCompletionsHandler)
    server.payloads = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    previous_url = hb_utils.API_URL
    previous_headers = hb_utils.headers
    try:
        port = server.server_address[1]
        hb_utils.API_URL = f"http://127.0.0.1:{port}/v1/chat/completions"
        hb_utils.headers = {"Authorization": "Bearer offline-judge", "Content-Type": "application/json"}
        args = SimpleNamespace(output_path=str(tmp_path))

        assert hb.hb_aggregation_result_aAcc(_results(_right()), args) == 100.0
        assert hb.hb_aggregation_result_aAcc(_results(_wrong()), args) == 0.0
    finally:
        hb_utils.API_URL = previous_url
        hb_utils.headers = previous_headers
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()

    assert len(server.payloads) == 2 * len(ANSWERS)
    first = server.payloads[0]
    assert first["model"] == hb_utils._judge_model()
    assert first["max_tokens"] == 16
    assert first["messages"] == [{"role": "user", "content": first["messages"][0]["content"]}]
    assert "Prediction answer:Yes" in first["messages"][0]["content"]
    second_model = server.payloads[len(ANSWERS)]
    assert "Prediction answer:No" in second_model["messages"][0]["content"]

    cache_files = sorted((tmp_path / "gpt_response").glob("hallusion_output_vd_*.json"))
    assert len(cache_files) == 2
    assert all(path.name != "hallusion_output_vd_model.json" for path in cache_files)
    stored = [json.loads(path.read_text()) for path in cache_files]
    sequences = [[row["model_prediction"] for row in rows] for rows in stored]
    assert sorted(sequences) == sorted([_right(), _wrong()])
