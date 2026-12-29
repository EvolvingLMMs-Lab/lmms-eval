import importlib.util
import inspect
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from PIL import Image

for _mod_name in ("yaml", "numpy", "pytz", "evaluate"):
    if importlib.util.find_spec(_mod_name) is None:
        sys.modules[_mod_name] = ModuleType(_mod_name)

if importlib.util.find_spec("transformers") is None:
    _transformers_stub = ModuleType("transformers")
    _transformers_stub.StoppingCriteria = object
    sys.modules["transformers"] = _transformers_stub

if importlib.util.find_spec("jinja2") is None:
    _jinja2_stub = ModuleType("jinja2")
    _jinja2_stub.BaseLoader = object
    _jinja2_stub.Environment = MagicMock
    _jinja2_stub.StrictUndefined = object
    sys.modules["jinja2"] = _jinja2_stub

if importlib.util.find_spec("torch") is None:
    _torch_stub = ModuleType("torch")
    _torch_stub.Tensor = object
    _torch_stub.cuda = SimpleNamespace(is_available=lambda: False)
    _torch_nn_stub = ModuleType("torch.nn")
    _torch_stub.nn = _torch_nn_stub
    sys.modules["torch"] = _torch_stub
    sys.modules["torch.nn"] = _torch_nn_stub

if importlib.util.find_spec("accelerate") is None:
    _accelerate_stub = ModuleType("accelerate")
    _accelerate_stub.Accelerator = MagicMock
    _accelerate_stub.DistributedType = SimpleNamespace(FSDP="FSDP", MULTI_GPU="MULTI_GPU", DEEPSPEED="DEEPSPEED")
    sys.modules["accelerate"] = _accelerate_stub

if importlib.util.find_spec("tqdm") is None:
    _tqdm_stub = ModuleType("tqdm")

    class _DummyTqdm:
        def __init__(self, *args, **kwargs):
            pass

        def update(self, n: int = 1) -> None:
            pass

        def close(self) -> None:
            pass

    _tqdm_stub.tqdm = _DummyTqdm
    sys.modules["tqdm"] = _tqdm_stub

from lmms_eval.api.instance import REQUEST_FAILED_PREFIX  # noqa: E402
from lmms_eval.models.simple import claude as claude_module  # noqa: E402
from lmms_eval.models.simple import qwen_vl_api as qwen_module  # noqa: E402


def _make_request(prompt: str, doc_id: int) -> SimpleNamespace:
    return SimpleNamespace(
        args=(prompt, {}, lambda doc: [], doc_id, "dummy_task", "test"),
    )


def test_claude_retry_exhausted_does_not_duplicate_previous_response():
    model = claude_module.Claude.__new__(claude_module.Claude)
    model.model_version = "claude-test"
    model.image_token = "<image>"
    model.system_prompt = ""
    model._rank = 0
    model._world_size = 1
    model.task_dict = {"dummy_task": {"test": {0: {}, 1: {}}}}

    first_message = SimpleNamespace(
        content=[SimpleNamespace(text="first answer")],
        usage=None,
    )
    fake_client = MagicMock()
    fake_client.messages.create.side_effect = [
        first_message,
        RuntimeError("boom"),
        RuntimeError("boom"),
        RuntimeError("boom"),
        RuntimeError("boom"),
        RuntimeError("boom"),
    ]
    fake_anthropic = SimpleNamespace(Anthropic=MagicMock(return_value=fake_client))

    requests = [_make_request("q1", 0), _make_request("q2", 1)]

    with (
        patch.object(claude_module, "anthropic", fake_anthropic, create=True),
        patch.object(claude_module, "is_budget_exceeded", return_value=False),
        patch.object(claude_module.time, "sleep"),
    ):
        results = model.generate_until(requests)

    assert len(results) == 2
    assert results[0].text == "first answer"
    assert results[1].text == f"{REQUEST_FAILED_PREFIX} after 5 retries]"
    assert results[1].token_counts is None


def test_claude_retry_exhausted_on_first_request():
    model = claude_module.Claude.__new__(claude_module.Claude)
    model.model_version = "claude-test"
    model.image_token = "<image>"
    model.system_prompt = ""
    model._rank = 0
    model._world_size = 1
    model.task_dict = {"dummy_task": {"test": {0: {}}}}

    fake_client = MagicMock()
    fake_client.messages.create.side_effect = RuntimeError("boom")
    fake_anthropic = SimpleNamespace(Anthropic=MagicMock(return_value=fake_client))

    with (
        patch.object(claude_module, "anthropic", fake_anthropic, create=True),
        patch.object(claude_module, "is_budget_exceeded", return_value=False),
        patch.object(claude_module.time, "sleep"),
    ):
        results = model.generate_until([_make_request("q1", 0)])

    assert len(results) == 1
    assert results[0].text == f"{REQUEST_FAILED_PREFIX} after 5 retries]"
    assert results[0].token_counts is None


def test_qwen_vl_api_retry_exhausted_does_not_duplicate_previous_response():
    model = qwen_module.Qwen_VL_API.__new__(qwen_module.Qwen_VL_API)
    model.model_version = "qwen-vl-max"
    model.image_token = "<image>"
    model.system_prompt = ""
    model._rank = 0
    model._world_size = 1
    model.task_dict = {"dummy_task": {"test": {0: {}, 1: {}}}}

    first_response = {"output": {"choices": [{"message": {"content": [{"text": "first answer"}]}}]}}
    fake_call = MagicMock(
        side_effect=[
            first_response,
            RuntimeError("boom"),
            RuntimeError("boom"),
            RuntimeError("boom"),
            RuntimeError("boom"),
            RuntimeError("boom"),
        ]
    )
    fake_dashscope = SimpleNamespace(MultiModalConversation=SimpleNamespace(call=fake_call))

    requests = [_make_request("q1", 0), _make_request("q2", 1)]

    with (
        patch.object(qwen_module, "dashscope", fake_dashscope, create=True),
        patch.object(qwen_module.time, "sleep"),
    ):
        results = model.generate_until(requests)

    assert results == ["first answer", f"{REQUEST_FAILED_PREFIX} after 5 retries]"]


def test_qwen_vl_api_retry_exhausted_on_first_request():
    model = qwen_module.Qwen_VL_API.__new__(qwen_module.Qwen_VL_API)
    model.model_version = "qwen-vl-max"
    model.image_token = "<image>"
    model.system_prompt = ""
    model._rank = 0
    model._world_size = 1
    model.task_dict = {"dummy_task": {"test": {0: {}}}}

    fake_call = MagicMock(side_effect=RuntimeError("boom"))
    fake_dashscope = SimpleNamespace(MultiModalConversation=SimpleNamespace(call=fake_call))

    with (
        patch.object(qwen_module, "dashscope", fake_dashscope, create=True),
        patch.object(qwen_module.time, "sleep"),
    ):
        results = model.generate_until([_make_request("q1", 0)])

    assert results == [f"{REQUEST_FAILED_PREFIX} after 5 retries]"]
    assert fake_call.call_count == 5


def test_claude_succeeds_after_transient_failures():
    model = claude_module.Claude.__new__(claude_module.Claude)
    model.model_version = "claude-test"
    model.image_token = "<image>"
    model.system_prompt = ""
    model._rank = 0
    model._world_size = 1
    model.task_dict = {"dummy_task": {"test": {0: {}, 1: {}}}}

    fake_client = MagicMock()
    fake_client.messages.create.side_effect = [
        RuntimeError("boom"),
        RuntimeError("boom"),
        SimpleNamespace(content=[SimpleNamespace(text="late answer")], usage=None),
        SimpleNamespace(content=[SimpleNamespace(text="next answer")], usage=None),
    ]
    fake_anthropic = SimpleNamespace(Anthropic=MagicMock(return_value=fake_client))

    with (
        patch.object(claude_module, "anthropic", fake_anthropic, create=True),
        patch.object(claude_module, "is_budget_exceeded", return_value=False),
        patch.object(claude_module.time, "sleep"),
    ):
        results = model.generate_until([_make_request("q1", 0), _make_request("q2", 1)])

    assert [r.text for r in results] == ["late answer", "next answer"]
    assert fake_client.messages.create.call_count == 4


def test_claude_default_model_is_not_retired():
    default = inspect.signature(claude_module.Claude.__init__).parameters["model_version"].default
    assert default == "claude-opus-4-8"


def test_claude_does_not_forward_sampling_params_and_reads_text_block():
    # Task configs commonly set temperature/top_p; current Claude models
    # reject both, so they must not reach messages.create. The response may
    # also lead with a thinking block, so text is not always content[0].
    model = claude_module.Claude.__new__(claude_module.Claude)
    model.model_version = "claude-opus-4-8"
    model.image_token = "<image>"
    model.system_prompt = ""
    model._rank = 0
    model._world_size = 1
    model.task_dict = {"dummy_task": {"test": {0: {}}}}

    message = SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking="..."),
            SimpleNamespace(type="text", text="answer"),
        ],
        usage=None,
    )
    fake_client = MagicMock()
    fake_client.messages.create.return_value = message
    fake_anthropic = SimpleNamespace(Anthropic=MagicMock(return_value=fake_client))
    request = SimpleNamespace(
        args=("q1", {"temperature": 0, "top_p": 1.0}, lambda doc: [], 0, "dummy_task", "test"),
    )

    with (
        patch.object(claude_module, "anthropic", fake_anthropic, create=True),
        patch.object(claude_module, "is_budget_exceeded", return_value=False),
    ):
        results = model.generate_until([request])

    assert results[0].text == "answer"
    _, kwargs = fake_client.messages.create.call_args
    assert "temperature" not in kwargs
    assert "top_p" not in kwargs


def test_qwen_vl_api_succeeds_after_transient_failures():
    model = qwen_module.Qwen_VL_API.__new__(qwen_module.Qwen_VL_API)
    model.model_version = "qwen-vl-max"
    model.image_token = "<image>"
    model.system_prompt = ""
    model._rank = 0
    model._world_size = 1
    model.task_dict = {"dummy_task": {"test": {0: {}, 1: {}, 2: {}}}}

    fake_call = MagicMock(
        side_effect=[
            RuntimeError("boom"),
            RuntimeError("boom"),
            {"output": {"choices": [{"message": {"content": [{"text": "late answer"}]}}]}},
            {"output": {"choices": [{"message": {"content": [{"text": "next answer"}]}}]}},
            {"output": {"choices": [{"message": {"content": [{"text": ""}]}}]}},
        ]
    )
    fake_dashscope = SimpleNamespace(MultiModalConversation=SimpleNamespace(call=fake_call))

    with (
        patch.object(qwen_module, "dashscope", fake_dashscope, create=True),
        patch.object(qwen_module.time, "sleep"),
    ):
        results = model.generate_until([_make_request("q1", 0), _make_request("q2", 1), _make_request("q3", 2)])

    assert results == ["late answer", "next answer", ""]
    assert fake_call.call_count == 5


def _openai_backend(monkeypatch, name, class_name, call):
    if name == "srt_api" and importlib.util.find_spec("sglang") is None:
        # The backend uses sglang only to start and stop its server.
        for stub in ("sglang", "sglang.srt", "sglang.srt.utils", "sglang.test", "sglang.test.test_utils"):
            monkeypatch.setitem(sys.modules, stub, MagicMock())
    module = pytest.importorskip(f"lmms_eval.models.simple.{name}")
    backend = getattr(module, class_name)
    model = backend.__new__(backend)
    model.model_version = "test"
    model.modality = "image"
    model._rank = 0
    model._world_size = 1
    model.task_dict = {"dummy_task": {"test": {0: {}}}}
    model.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=call)))
    return module, model


@pytest.mark.parametrize("failures, expected", [(5, f"{REQUEST_FAILED_PREFIX} after 5 retries]"), (4, "late answer")])
@pytest.mark.parametrize("name, class_name", [("gpt4v", "GPT4V"), ("gpt4o_audio", "GPT4OAudio"), ("srt_api", "SRT_API"), ("srt_api_video", "SRT_API"), ("reka", "Reka")])
def test_other_api_backends_report_exhausted_retries(monkeypatch, name, class_name, failures, expected):
    message = SimpleNamespace(content="late answer")
    reply = SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], responses=[SimpleNamespace(message=message)], usage=None)
    outcomes = [RuntimeError("boom")] * failures + [reply]
    call = AsyncMock(side_effect=outcomes) if name == "srt_api" else MagicMock(side_effect=outcomes)
    module, model = _openai_backend(monkeypatch, name.removesuffix("_video"), class_name, call)
    visuals = []
    if class_name == "SRT_API":
        model.modality = "video" if name.endswith("_video") else "image"
        model.add_time_instruction = False
        model.num_processes = 1
        model.timeout = 1
        model.process = SimpleNamespace(pid=0)
    elif class_name == "Reka":
        model.reka = SimpleNamespace(chat=SimpleNamespace(create=call))
        visuals = [Image.new("RGB", (4, 4))]
    request = SimpleNamespace(args=("q", {}, lambda doc: visuals, 0, "dummy_task", "test"))

    with (
        patch.object(module.time, "sleep"),
        patch.object(module, "NUM_SECONDS_TO_SLEEP", 0),
        patch.object(module, "ChatMessage", MagicMock(), create=True),
        patch.object(module, "kill_process_tree", MagicMock(), create=True),
    ):
        result = model.generate_until([request])[0]

    assert getattr(result, "text", result) == expected
    assert call.call_count == min(failures + 1, 5)
