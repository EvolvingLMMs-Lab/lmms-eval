"""MixEval image2text / video2text multiple-choice judge filter.

The filter runs a real ``openai.OpenAI`` client; only the HTTP transport is
stubbed, so SDK errors (e.g. 404 for a shut-down model) reach the filter the
same way they do against the live API.
"""

import importlib
import importlib.util
import json
import sys
from pathlib import Path

import datasets
import httpx
import openai
import pytest

from lmms_eval.api.instance import Instance
from lmms_eval.api.metrics import exact_match_hf_evaluate
from lmms_eval.api.task import ConfigurableTask
from lmms_eval.filters import build_filter_ensemble
from lmms_eval.tasks import TaskManager

MODULES = [
    "lmms_eval.tasks.mix_evals.image2text.utils",
    "lmms_eval.tasks.mix_evals.video2text.utils",
]
IMAGE2TEXT_DIR = Path(__file__).resolve().parents[2] / "lmms_eval" / "tasks" / "mix_evals" / "image2text"
VIDEO2TEXT_DIR = IMAGE2TEXT_DIR.with_name("video2text")
PROXY_VARS = ("ALL_PROXY", "HTTPS_PROXY", "HTTP_PROXY", "all_proxy", "https_proxy", "http_proxy")
AZURE_VARS = ("AZURE_ENDPOINT", "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_API_KEY")
AZURE_ENV = {"API_TYPE": "azure", "AZURE_ENDPOINT": "https://judge.example.azure.com", "AZURE_API_KEY": "test-key", "OPENAI_API_VERSION": "2024-06-01"}
GOLDS = ["0", "1", "2", "3"]
DOC = {"query": "Which one?", "options": ["red", "green", "blue", "yellow"]}


def set_judge_env(monkeypatch, tmp_path, **env):
    """Default judge environment: openai API type, no proxies, no model override."""
    for name in ("API_TYPE", "MODEL_VERSION", "OPENAI_BASE_URL", "OPENAI_API_URL", "OPENAI_API_BASE", "OPENAI_API_VERSION", *AZURE_VARS, *PROXY_VARS):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    for name, value in env.items():
        monkeypatch.setenv(name, value)


def load_isolated(monkeypatch, tmp_path, module_name, **env):
    """Execute a fresh copy of the module once, as a normal import would register it.

    An already-imported copy is left untouched; ``monkeypatch`` puts back the
    previous ``sys.modules`` entry and parent package attribute at teardown.
    """
    set_judge_env(monkeypatch, tmp_path, **env)
    spec = importlib.util.find_spec(module_name)
    module = importlib.util.module_from_spec(spec)
    parent_name, _, child = module_name.rpartition(".")
    monkeypatch.setitem(sys.modules, module_name, module)
    monkeypatch.setattr(importlib.import_module(parent_name), child, module, raising=False)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "NUM_SECONDS_TO_SLEEP", 0)
    return module


@pytest.fixture
def load_utils(monkeypatch, tmp_path):
    def load(module_name, **env):
        return load_isolated(monkeypatch, tmp_path, module_name, **env)

    return load


def stub_client(reply=None, status=200, azure=False):
    """Real OpenAI (or Azure OpenAI) client over a stub transport; returns the client and its request log."""
    requests = []

    def handler(request):
        body = json.loads(request.content)
        requests.append({"model": body["model"], "path": request.url.path})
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

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    if azure:
        client = openai.AzureOpenAI(api_key="test-key", azure_endpoint=AZURE_ENV["AZURE_ENDPOINT"], api_version=AZURE_ENV["OPENAI_API_VERSION"], max_retries=0, http_client=http_client)
    else:
        client = openai.OpenAI(api_key="test-key", max_retries=0, http_client=http_client)
    return client, requests


def judge(monkeypatch, module, reply=None, status=200):
    """Point the module's judge client at a stub transport; return the request log."""
    client, requests = stub_client(reply, status)
    monkeypatch.setattr(module, "client", client)
    return requests


def build_filter(module):
    # Same shape the task yaml produces: `- function: !function utils.GPTMultiChoiceFilter` with no kwargs.
    return build_filter_ensemble("flexible-extract", [[module.GPTMultiChoiceFilter, None]]).filters[0]


def scores(filtered):
    # Same scoring as the mc yaml: exact_match with ignore_case and ignore_punctuation, after process_results strips.
    return [exact_match_hf_evaluate(predictions=[filtered.strip()], references=[gold], ignore_case=True, ignore_punctuation=True)["exact_match"] for gold in GOLDS]


def test_isolated_load_ignores_proxies_and_restores_import_state(monkeypatch, tmp_path):
    module_name = MODULES[0]
    parent = importlib.import_module(module_name.rpartition(".")[0])
    missing = object()
    before = (sys.modules.get(module_name, missing), getattr(parent, "utils", missing))
    # httpx would need the optional `socksio` package to build a client behind this proxy.
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:9")

    with pytest.MonkeyPatch.context() as mp:
        module = load_isolated(mp, tmp_path, module_name)
        assert sys.modules[module_name] is module
        assert parent.utils is module
        assert before[0] is missing or before[0] is not module

    assert (sys.modules.get(module_name, missing), getattr(parent, "utils", missing)) == before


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
@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, "https://api.openai.com/v1/"),
        ({"OPENAI_API_URL": "http://127.0.0.1:9/v1/chat/completions"}, "http://127.0.0.1:9/v1/"),
        ({"OPENAI_API_BASE": "http://127.0.0.1:9/v1"}, "http://127.0.0.1:9/v1/"),
    ],
)
def test_judge_client_follows_documented_judge_url(load_utils, module_name, env, expected):
    module = load_utils(module_name, **env)
    assert str(module.client.base_url) == expected


@pytest.mark.parametrize("module_name", MODULES)
@pytest.mark.parametrize(("env", "deployment"), [({}, "gpt-3.5-turbo-0125"), ({"MODEL_VERSION": "my-judge-deployment"}, "my-judge-deployment")])
def test_azure_judge_deployment_follows_model_version(load_utils, monkeypatch, module_name, env, deployment):
    # On Azure, `model` is the deployment name, so the existing default must not change.
    module = load_utils(module_name, **AZURE_ENV, **env)
    assert isinstance(module.client, openai.AzureOpenAI)
    client, requests = stub_client(reply="[[0.5]] [[C]]", azure=True)
    monkeypatch.setattr(module, "client", client)

    build_filter(module).apply([["C"]], [DOC])
    module.get_eval("Which one?", "blue", '["blue"]', max_tokens=16)

    assert [request["path"] for request in requests] == [f"/openai/deployments/{deployment}/chat/completions"] * 2


@pytest.mark.parametrize("module_name", MODULES)
def test_freeform_judge_failure_still_scores_zero(load_utils, monkeypatch, module_name):
    module = load_utils(module_name)
    judge(monkeypatch, module, status=404)

    assert module.get_eval("Which one?", "blue", '["blue"]', max_tokens=16, retries=2) == "[[0.0]]"


@pytest.mark.parametrize(
    ("gold", "reply", "status", "expected"),
    [("1", "The option chosen by the model: [[B]].", 200, 1.0), ("0", "[[A]]", 200, 1.0), ("0", None, 404, 0.0)],
)
def test_yaml_task_scores_judged_answer(monkeypatch, tmp_path, gold, reply, status, expected):
    """mix_evals_image2text_mc.yaml through TaskManager and ConfigurableTask; only the dataset download is replaced."""
    set_judge_env(monkeypatch, tmp_path)
    row = {"id": "0", "input_file": ["unused.jpg"], "query": DOC["query"], "options": DOC["options"], "reference_answer": [gold]}

    def one_row_download(self, dataset_kwargs=None):
        self.dataset = datasets.DatasetDict({self.config.test_split: datasets.Dataset.from_list([row])})

    monkeypatch.setattr(ConfigurableTask, "download", one_row_download)
    task = TaskManager(include_path=str(IMAGE2TEXT_DIR), include_defaults=False).load_task_or_group("mix_evals_image2text_mc")["mix_evals_image2text_mc"]
    (ensemble,) = task._filters
    (mc_filter,) = ensemble.filters
    assert type(mc_filter).__name__ == "GPTMultiChoiceFilter"
    mc_filter.client, requests = stub_client(reply, status)
    monkeypatch.setitem(type(mc_filter).apply.__globals__, "NUM_SECONDS_TO_SLEEP", 0)

    instance = Instance("generate_until", (), 0, metadata={"task": "mix_evals_image2text_mc", "doc_id": 0, "repeats": 1}, resps=["B"])
    task._instances = [instance]
    task.apply_filters()
    result = task.process_results(task.test_docs()[0], [instance.filtered_resps[ensemble.name]])

    assert requests and requests[0]["model"] == "gpt-4o-2024-11-20"
    assert result == {"exact_match": expected}


def test_openended_video_task_uses_first_turn_inputs_and_row_id(monkeypatch, tmp_path):
    set_judge_env(monkeypatch, tmp_path)
    row = {
        "id": "1",
        "first_turn_inputs": ["inputs/first.mp4", "inputs/second.mp4"],
        "second_turn_inputs": ["inputs/followup.mp4"],
        "first_turn_placeholders": ["<video_1>", "<video_2>"],
        "second_turn_placeholders": ["<video_3>"],
        "first_turn_user_prompt": "<video_1> Compare this clip with <video_2>.",
        "second_turn_user_prompt": "<video_3> What happens next?",
    }
    cache_dir = tmp_path / "mix_evals_video2text"
    (cache_dir / "inputs").mkdir(parents=True)
    for path in row["first_turn_inputs"]:
        (cache_dir / path).touch()

    data = tmp_path / "open_ended.jsonl"
    data.write_text(json.dumps(row) + "\n", encoding="utf-8")

    def one_row_download(self, dataset_kwargs=None):
        self.dataset = datasets.load_dataset("json", data_files={self.config.test_split: str(data)})

    monkeypatch.setattr(ConfigurableTask, "download", one_row_download)
    name = "mix_evals_video2text_openended"
    task = TaskManager(include_path=str(VIDEO2TEXT_DIR), include_defaults=False).load_task_or_group(name)[name]
    doc = task.test_docs()[0]

    assert task.doc_to_visual(doc) == [str(cache_dir / path) for path in row["first_turn_inputs"]]
    assert task.process_results(doc, ["Two clips"]) == {"submission": {"pred": "Two clips", "question_idx": "1", "target": ""}}
