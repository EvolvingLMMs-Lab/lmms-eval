import importlib.util
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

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
    assert results[1].text == ""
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
    assert results[0].text == ""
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
