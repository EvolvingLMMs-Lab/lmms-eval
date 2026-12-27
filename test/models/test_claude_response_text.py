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

from lmms_eval.models.simple import claude as claude_module  # noqa: E402


def _make_model() -> claude_module.Claude:
    model = claude_module.Claude.__new__(claude_module.Claude)
    model.model_version = "claude-test"
    model.image_token = "<image>"
    model.system_prompt = ""
    model._rank = 0
    model._world_size = 1
    model.task_dict = {"dummy_task": {"test": {0: {}}}}
    return model


def _make_request(prompt: str = "hello", doc_id: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        args=(prompt, {}, lambda doc: [], doc_id, "dummy_task", "test"),
    )


def _run_generate(message: SimpleNamespace):
    model = _make_model()
    fake_client = MagicMock()
    fake_client.messages.create.return_value = message
    fake_anthropic = SimpleNamespace(Anthropic=MagicMock(return_value=fake_client))
    with (
        patch.object(claude_module, "anthropic", fake_anthropic, create=True),
        patch.object(claude_module, "is_budget_exceeded", return_value=False),
    ):
        return model.generate_until([_make_request()])


def test_claude_empty_content_returns_empty_string():
    results = _run_generate(SimpleNamespace(content=[], usage=None))
    assert len(results) == 1
    assert results[0].text == ""


def test_claude_none_content_returns_empty_string():
    results = _run_generate(SimpleNamespace(content=None, usage=None))
    assert len(results) == 1
    assert results[0].text == ""


def test_claude_thinking_block_before_text_block():
    message = SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking="internal reasoning"),
            SimpleNamespace(type="text", text="final answer"),
        ],
        usage=None,
    )
    results = _run_generate(message)
    assert len(results) == 1
    assert results[0].text == "final answer"


def test_claude_only_non_text_blocks_returns_empty_string():
    message = SimpleNamespace(
        content=[SimpleNamespace(type="tool_use", id="tool_1", name="lookup", input={})],
        usage=None,
    )
    results = _run_generate(message)
    assert len(results) == 1
    assert results[0].text == ""


def test_claude_multiple_text_blocks_concatenated():
    message = SimpleNamespace(
        content=[
            SimpleNamespace(type="text", text="part 1 "),
            SimpleNamespace(type="text", text="part 2"),
        ],
        usage=None,
    )
    results = _run_generate(message)
    assert len(results) == 1
    assert results[0].text == "part 1 part 2"
