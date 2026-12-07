"""MixEval image2text / video2text multiple-choice judge filter.

The filter runs a real ``openai.OpenAI`` client; only the HTTP transport is
stubbed, so SDK errors (e.g. 404 for a shut-down model) reach the filter the
same way they do against the live API.
"""

import importlib
import json
import sys

import httpx
import openai
import pytest

from lmms_eval.api.metrics import exact_match_hf_evaluate
from lmms_eval.filters import build_filter_ensemble

MODULES = [
    "lmms_eval.tasks.mix_evals.image2text.utils",
    "lmms_eval.tasks.mix_evals.video2text.utils",
]
GOLDS = ["0", "1", "2", "3"]
DOC = {"query": "Which one?", "options": ["red", "green", "blue", "yellow"]}


@pytest.fixture
def load_utils(monkeypatch, tmp_path):
    """Import a MixEval utils module from a clean default environment."""
    loaded = []

    def load(module_name, **env):
        for name in ("API_TYPE", "MODEL_VERSION", "OPENAI_BASE_URL"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        monkeypatch.setenv("HF_HOME", str(tmp_path))
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        module = importlib.reload(importlib.import_module(module_name))
        monkeypatch.setattr(module, "NUM_SECONDS_TO_SLEEP", 0)
        loaded.append(module)
        return module

    yield load
    for module in loaded:
        sys.modules.pop(module.__name__, None)


def judge(monkeypatch, module, reply=None, status=200):
    """Point the module's judge client at a stub transport; return the request log."""
    requests = []

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        if status != 200:
            return httpx.Response(status, json={"error": {"message": "The model does not exist", "code": "model_not_found"}})
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": reply}}],
            },
        )

    client = openai.OpenAI(api_key="test-key", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(module, "client", client)
    return requests


def build_filter(module):
    # Same shape the task yaml produces: `- function: !function utils.GPTMultiChoiceFilter` with no kwargs.
    return build_filter_ensemble("flexible-extract", [[module.GPTMultiChoiceFilter, None]]).filters[0]


def scores(filtered):
    # Same scoring as the mc yaml: exact_match with ignore_case and ignore_punctuation, after process_results strips.
    return [exact_match_hf_evaluate(predictions=[filtered.strip()], references=[gold], ignore_case=True, ignore_punctuation=True)["exact_match"] for gold in GOLDS]


@pytest.mark.parametrize("module_name", MODULES)
def test_filter_builds_with_default_openai_config(load_utils, module_name):
    module = load_utils(module_name)
    mc_filter = build_filter(module)
    assert mc_filter.client is module.client


@pytest.mark.parametrize("module_name", MODULES)
def test_failed_judge_call_is_scored_wrong_for_every_gold(load_utils, monkeypatch, module_name):
    module = load_utils(module_name)
    requests = judge(monkeypatch, module, status=404)
    mc_filter = build_filter(module)

    (filtered,) = mc_filter.apply([["B"]], [DOC])

    assert len(requests) == mc_filter.retries
    assert scores(filtered) == [0, 0, 0, 0]


@pytest.mark.parametrize("module_name", MODULES)
@pytest.mark.parametrize("reply", ["I cannot tell which option the model chose.", "   "])
def test_unparsable_or_blank_judge_reply_is_scored_wrong_for_every_gold(load_utils, monkeypatch, module_name, reply):
    module = load_utils(module_name)
    judge(monkeypatch, module, reply=reply)

    (filtered,) = build_filter(module).apply([["B"]], [DOC])

    assert scores(filtered) == [0, 0, 0, 0]


@pytest.mark.parametrize("module_name", MODULES)
@pytest.mark.parametrize(("reply", "expected"), [("The option chosen by the model: [[A]].", "0"), ("The option chosen by the model: [[B]].", "1"), ("[[D]]", "3")])
def test_bracketed_letter_keeps_its_index(load_utils, monkeypatch, module_name, reply, expected):
    module = load_utils(module_name)
    requests = judge(monkeypatch, module, reply=reply)

    (filtered,) = build_filter(module).apply([["B"]], [DOC])

    assert filtered == expected
    assert len(requests) == 1
    assert scores(filtered) == [int(gold == expected) for gold in GOLDS]


@pytest.mark.parametrize("module_name", MODULES)
@pytest.mark.parametrize(("env", "expected"), [({}, "gpt-4o-2024-11-20"), ({"MODEL_VERSION": "smolvlm"}, "smolvlm")])
def test_judge_model_follows_model_version(load_utils, monkeypatch, module_name, env, expected):
    module = load_utils(module_name, **env)
    requests = judge(monkeypatch, module, reply="[[0.5]] [[C]]")

    build_filter(module).apply([["C"]], [DOC])
    module.get_eval("Which one?", "blue", '["blue"]', max_tokens=16)

    assert [request["model"] for request in requests] == [expected, expected]


@pytest.mark.parametrize("module_name", MODULES)
def test_freeform_judge_failure_still_scores_zero(load_utils, monkeypatch, module_name):
    module = load_utils(module_name)
    judge(monkeypatch, module, status=404)

    assert module.get_eval("Which one?", "blue", '["blue"]', max_tokens=16, retries=2) == "[[0.0]]"
