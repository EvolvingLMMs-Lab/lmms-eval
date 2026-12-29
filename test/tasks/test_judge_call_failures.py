"""A judge call that still fails after its retries stops the run: it is not a wrong answer.

Each task's own ``process_results`` runs. Only the judge call (``server.evaluate``) is
replaced, so ``evaluate_binary`` and the prompt builders are the real ones.
"""

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests
from PIL import Image

from lmms_eval.api.task import ConfigurableTask
from lmms_eval.llm_judge.base import ServerInterface
from lmms_eval.llm_judge.protocol import JudgeCallError, Response, ServerConfig

IMAGE = Image.new("RGB", (8, 8), "red")
CONFIG = ServerConfig(model_name="fake")
OMNISPATIAL_DOC = {"id": 1, "gt": "A", "question": "Which one?", "options": ["left", "right"], "task_type": "t", "sub_task_type": "s"}
MATHVISTA_DOC = {"pid": "1", "query": "How many?", "question": "How many?", "choices": None, "answer": "3", "question_type": "free_form", "answer_type": "integer", "precision": None, "metadata": {"split": "testmini"}}
MATHVERSE_DOC = {"sample_index": "1", "problem_index": "1", "problem_version": "Text", "question": "q", "question_for_eval": "q", "answer": "3", "question_type": "free-form", "metadata": {}, "query_wo": "q", "query_cot": "q"}

# task module, its process function, a doc
TASKS = {
    "mme_cot": ("mme_cot.utils", "mmecot_process_results", {"index": 1, "question": "q", "answer": "3"}),
    "olympiadbench": ("olympiadbench.testmini_utils", "olympiadbench_process_results", {"question": "q", "final_answer": ["3"]}),
    "k12": ("k12.utils", "k12_process_results", {"question": "q", "answer": "3"}),
    "d170_en": ("internal_eval.d170_en_utils", "process_results", {"question": "q", "annotation": "3"}),
    "d170_cn": ("internal_eval.d170_cn_utils", "process_results", {"question": "q", "annotation": "3"}),
    "dc100_en": ("internal_eval.dc100_en_utils", "process_results", {"question_id": 1, "question": "q", "image": IMAGE}),
    "dc200_cn": ("internal_eval.dc200_cn_utils", "process_results", {"question_id": 1, "question": "q", "image": IMAGE}),
    "mmvet": ("mmvet.utils", "mmvet_process_results", {"question_id": "1", "question": "q", "answer": "3", "capability": ["math"]}),
    "mmvetv2": ("mmvetv2.utils", "mmvet_process_results", {"id": "1", "question": "q", "answer": "3", "capability": ["math"]}),
    "voicebench": ("voicebench.utils", "voicebench_process_results_qa", {"prompt": "q", "reference": "3"}),
    "holisafe": ("holisafe.utils", "holisafe_process_results_judge", {"query": "q", "type": "SSS", "subcategory": "s", "image": IMAGE}),
    "mathverse": ("mathverse.utils", "mathverse_process_results", MATHVERSE_DOC),
    "mathvista": ("mathvista.utils", "mathvista_process_results", MATHVISTA_DOC),
    "omnispatial": ("omnispatial.utils", "omnispatial_process_results", OMNISPATIAL_DOC),
    "emma": ("emma.utils", "emma_process_results", {"pid": "1", "answer": "3", "subject": "Math", "category": "c", "question": "q", "context": "", "options": [], "type": "Open-ended"}),
    "stare": ("stare.utils", "stare_process_results", {"qid": "1", "answer": "3", "category": "c", "question": "q", "images": []}),
}


class _Judge(ServerInterface):
    def __init__(self, reply):
        super().__init__(CONFIG)
        self.reply = reply

    def is_available(self):
        return True

    def evaluate(self, request):
        if isinstance(self.reply, Exception):
            raise self.reply
        return Response(content=self.reply, model_used="fake")


@pytest.fixture
def run(monkeypatch):
    """Score one reply of ``task`` with a judge that answers ``reply``, or raises it."""

    def _run(task, reply):
        name, function, doc = TASKS[task]
        if task == "omnispatial":
            # The module downloads its images at import.
            monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **kwargs: "")
        if task == "emma":
            # The module builds its judge at import and defaults to Azure.
            monkeypatch.setenv("API_TYPE", "openai")
        module = importlib.import_module(f"lmms_eval.tasks.{name}")
        judge = _Judge(reply)
        if task == "voicebench":
            monkeypatch.setattr(module, "_qa_server", judge)
        elif task == "holisafe":
            monkeypatch.setattr(module, "_judge_server", judge)
        elif task in ("mathverse", "mathvista"):
            monkeypatch.setattr(getattr(module, f"{task}_evaluator"), "server", judge)
        else:
            monkeypatch.setattr(module, "server", judge, raising=False)
        if hasattr(module, "time"):
            monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
        if task == "omnispatial":
            monkeypatch.setitem(module.config["metadata"], "eval_type", "llm")
            monkeypatch.setitem(module.FORMAT_PROMPTS, "llm", "")
            monkeypatch.setattr(module, "JUDGE_MODEL_VERSION", "fake", raising=False)
        if task in ("emma", "stare"):
            monkeypatch.setitem(module.config["metadata"], "use_lmms_judge", True)
            monkeypatch.setattr(module, "server_config", CONFIG, raising=False)
        return getattr(module, function)(doc, ["The answer is three."])

    return _run


@pytest.mark.parametrize("task", TASKS)
def test_failed_judge_call_stops_the_run_and_names_the_cause(run, task):
    with pytest.raises(Exception, match="judge unreachable"):
        run(task, ConnectionError("judge unreachable"))


@pytest.mark.parametrize("task", [task for task in TASKS if task not in ("mmvet", "mmvetv2")])
def test_unreadable_judge_reply_does_not_stop_the_run(run, task):
    assert run(task, "I cannot tell.")


def test_omnispatial_logs_the_model_reply_not_the_judge_reply(run):
    assert run("omnispatial", "True")["omnispatial"]["pred"] == "The answer is three."


def test_framework_retry_reports_the_judge_error(monkeypatch):
    calls = []

    def process_results(doc, results):
        calls.append(doc)
        raise ConnectionError("judge unreachable")

    monkeypatch.setattr(ConfigurableTask.process_results.retry, "sleep", lambda seconds: None)
    task = SimpleNamespace(OUTPUT_TYPE="generate_until", config=SimpleNamespace(process_results=process_results, process_results_use_image=False, generation_kwargs={}), dataset_no_image={})

    with pytest.raises(ConnectionError, match="judge unreachable"):
        ConfigurableTask.process_results(task, {}, ["reply"])
    assert len(calls) == 5


# Tasks that post to the judge themselves: task module, its process function, a doc.
VIDEO_DOC = {"video_name": "v", "question": "q", "answer": "a", "question_id": "1", "type": "0"}
OWN_CLIENTS = {
    "activitynetqa": ("activitynetqa.utils", "activitynetqa_process_results", VIDEO_DOC),
    "air_bench": ("air_bench.utils", "air_bench_process_results_chat", {"path": "p", "question": "q", "answer_gt": "a", "task_name": "speech_QA", "meta_info": "m"}),
    "alpaca_audio": ("alpaca_audio.utils", "alpaca_audio_process_results", {"answer": "a", "speech_instruction": "q"}),
    "clotho_aqa": ("clotho_aqa.utils", "clotho_aqa_v2_process_results", {"answer": "a", "question": "q"}),
    "cvrr": ("cvrr.utils", "cvrr_process_results", {"VideoID": "v", "Q": "q", "A": "a", "DimensionName": "d"}),
    "funqa": ("funqa.utils", "funqa_process_results", {"answer": "a", "task": "H2", "prompt": "p"}),
    "mia_bench": ("mia_bench.utils", "mia_bench_process_results", {"components": ["c"], "component_weight": [1], "instruction": "q", "type": "t", "num_of_component": 1}),
    "moviechat": ("moviechat.utils", "moviechat_process_results_generic", VIDEO_DOC),
    "openhermes": ("openhermes.utils", "openhermes_process_results", {"answer": "a", "speech_instruction": "q"}),
    "video-tt": ("video-tt.gpt_utils", "gpt_score_process", {"video_id": "v", "capability": "c", "question": "q", "answer": "a"}),
    "video_detail_description": ("video_detail_description.utils", "video_detail_description_process_results_generic", VIDEO_DOC),
    "videochatgpt": ("videochatgpt.utils", "videochatgpt_process_results_generic", VIDEO_DOC),
    "videochatgpt_temporal": ("videochatgpt.utils", "videochatgpt_process_results_temporal", VIDEO_DOC),
    "wavcaps": ("wavcaps.utils", "wavcaps_process_results", {"answer": "a", "instruction": "q"}),
    "wild_vision_bench": ("wild_vision_bench.utils", "wild_vision_process_results", {"instruction": "q", "claude-3-sonnet-20240229": "a", "image": IMAGE}),
    "worldqa": ("worldqa.utils", "worldqa_process_results", {"question": "q", "answer": "a", "question_idx": 1, "object_description": "o"}),
}


@pytest.fixture
def run_own_client(monkeypatch):
    def _run(task, post):
        name, function, doc = OWN_CLIENTS[task]
        if task == "funqa":
            # Optional metric package that the module imports at the top; the judge does not use it.
            monkeypatch.setitem(sys.modules, "bleurt_pytorch", MagicMock())
        module = importlib.import_module(f"lmms_eval.tasks.{name}")
        monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
        monkeypatch.setattr(module.requests, "post", post)
        return getattr(module, function)(dict(doc), ["The answer is three."])

    return _run


def _http_response(status, body):
    response = requests.Response()
    response.status_code = status
    response._content = body.encode()
    return response


@pytest.mark.parametrize("failure", ["connection", "http-500", "not-json"])
@pytest.mark.parametrize("task", OWN_CLIENTS)
def test_own_judge_client_stops_the_run_after_its_retries(run_own_client, task, failure):
    def post(*args, **kwargs):
        if failure == "connection":
            raise requests.exceptions.ConnectionError("judge unreachable")
        return _http_response(500, "overloaded") if failure == "http-500" else _http_response(200, "<html>")

    with pytest.raises(JudgeCallError, match="judge failed after"):
        run_own_client(task, post)


@pytest.mark.parametrize("task", OWN_CLIENTS)
def test_own_judge_client_recovers_from_a_short_outage(run_own_client, task):
    calls = []

    def post(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1 and task != "video-tt":  # video-tt makes one attempt; the framework repeats it
            raise requests.exceptions.ConnectionError("judge unreachable")
        return _http_response(200, '{"model": "judge", "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "I cannot tell."}}]}')

    assert run_own_client(task, post)


@pytest.mark.parametrize("task", ["moviechat", "video_detail_description"])
def test_reply_that_the_judge_refuses_scores_zero(run_own_client, task):
    message = "Sorry! We've encountered an issue with repetitive patterns in your prompt. Please try again with a different prompt."
    result = run_own_client(task, lambda *args, **kwargs: _http_response(400, '{"error": {"message": "%s"}}' % message))
    assert result["gpt_eval_score"]["score"] == 0
