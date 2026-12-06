import importlib.util
import json
from functools import partial

import httpx
import openai
import pytest
import requests

TEMPCOMPASS_DOC = {"video_id": "clip", "dim": "action", "question": "How is the person traveling?", "answer": "A. Cycling"}
VITATECS_DOC = {"caption": "A person cycles.", "counterfactual": "A person walks.", "aspect": "type", "src_dataset": "test", "video_name": "clip"}


@pytest.fixture(params=[None, "some-judge"], ids=["default", "override"])
def judge_model(request, monkeypatch):
    if request.param is None:
        monkeypatch.delenv("MODEL_VERSION", raising=False)
        return "gpt-4o-2024-11-20"
    monkeypatch.setenv("MODEL_VERSION", request.param)
    return request.param


@pytest.fixture
def load_task(monkeypatch, tmp_path):
    monkeypatch.setenv("API_TYPE", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("HF_HOME", str(tmp_path))

    def load(name):
        # Read the test environment on import without changing the cached task module.
        spec = importlib.util.find_spec(f"lmms_eval.tasks.{name}.utils")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return load


def _chat_reply(content):
    return {"choices": [{"message": {"content": content}}], "usage": {}}


@pytest.fixture
def stub_judge_post(monkeypatch):
    def stub(reply):
        models = []

        def post(url, **kwargs):
            payload = kwargs["json"] if "json" in kwargs else json.loads(kwargs["data"])
            models.append(payload["model"])
            response = requests.Response()
            response.status_code = 200
            response._content = json.dumps(_chat_reply(reply)).encode("utf-8")
            return response

        monkeypatch.setattr(requests, "post", post)
        return models

    return stub


def _worldqa_mc_score(task, prediction):
    doc = {
        "question_idx": 1,
        "object_description": "A cyclist",
        "question": "How is the person traveling?",
        "option": ["A. Cycling", "B. Walking", "C. Running", "D. Driving"],
        "answer": "A. Cycling",
    }
    result = task.worldqa_process_results_mc(doc, [prediction])
    return task.worldqa_aggregate_mc_eval([result["gpt_eval"]])


def test_worldqa_mc_judge_model(judge_model, load_task, stub_judge_post):
    models = stub_judge_post("A")
    assert _worldqa_mc_score(load_task("worldqa"), "On a bicycle.") == 1
    assert models == [judge_model]


def test_tempcompass_captioning_judge_model(judge_model, load_task, stub_judge_post):
    models = stub_judge_post("Answer: A. Cycling\nReasoning: The video shows a cyclist.")
    doc = dict(TEMPCOMPASS_DOC, question="Describe the video.", mc_question="How is the person traveling?\nA. Cycling\nB. Walking", mc_answer="A. Cycling")
    result = load_task("tempcompass").tempcompass_process_results_captioning(doc, ["A person rides a bicycle."])
    assert result["avg_accuracy"]["rating"] == 1
    assert models == [judge_model]


@pytest.mark.parametrize(
    ("task_type", "question", "answer"),
    [
        ("multi_choice", TEMPCOMPASS_DOC["question"], TEMPCOMPASS_DOC["answer"]),
        ("yes_no", "Is the person cycling?", "yes"),
        ("caption_matching", "Choose a caption.\nCaption A: Cycling\nCaption B: Walking", "Caption A: Cycling"),
    ],
    ids=["multi_choice", "yes_no", "caption_matching"],
)
def test_tempcompass_fallback_judge_model(judge_model, load_task, stub_judge_post, task_type, question, answer):
    models = stub_judge_post("Correct")
    process_results = getattr(load_task("tempcompass"), f"tempcompass_process_results_{task_type}")
    result = process_results(dict(TEMPCOMPASS_DOC, question=question, answer=answer), ["On a bicycle."])["avg_accuracy"]
    assert result["rating"] == 1
    assert result["match_success"] is False
    assert models == [judge_model]


def test_vitatecs_fallback_judge_model(judge_model, load_task, stub_judge_post):
    models = stub_judge_post("Correct")
    result = load_task("vitatecs").vitatecs_process_results(VITATECS_DOC, ["On a bicycle."])["accuracy"]
    assert result["rating"] == 1
    assert result["match_success"] is False
    assert models == [judge_model]


def test_step2_audio_semantic_judge_model(judge_model, load_task, monkeypatch):
    models = []

    def post(request):
        models.append(json.loads(request.content)["model"])
        return httpx.Response(200, json=_chat_reply("yes"))

    with httpx.Client(transport=httpx.MockTransport(post)) as client:
        monkeypatch.setattr(openai, "OpenAI", partial(openai.OpenAI, http_client=client))
        task = load_task("step2_audio_paralinguistic")
        doc = {"task_answer": "adult", "subset": "age", "audio": {"path": "clip.wav"}}
        result = task.process_results(doc, ["An adult."])
        assert task.semantic_match_aggregate([result["semantic_match"]]) == 1

    assert models == [judge_model]


def test_worldqa_rule_match_skips_judge(load_task, stub_judge_post):
    models = stub_judge_post("A")
    assert _worldqa_mc_score(load_task("worldqa"), "A") == 1
    assert models == []


def test_tempcompass_rule_match_skips_judge(load_task, stub_judge_post):
    models = stub_judge_post("Correct")
    result = load_task("tempcompass").tempcompass_process_results_multi_choice(TEMPCOMPASS_DOC, ["A"])["avg_accuracy"]
    assert result["rating"] == 1
    assert result["match_success"] is True
    assert models == []


def test_vitatecs_rule_match_skips_judge(load_task, stub_judge_post):
    models = stub_judge_post("Correct")
    result = load_task("vitatecs").vitatecs_process_results(VITATECS_DOC, ["A person cycles."])["accuracy"]
    assert result["rating"] == 1
    assert result["match_success"] is True
    assert models == []
