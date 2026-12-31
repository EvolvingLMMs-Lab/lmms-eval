from types import SimpleNamespace

from PIL import Image

from lmms_eval.api.instance import Instance
from lmms_eval.models.simple import claude as claude_module
from lmms_eval.models.simple.claude import Claude


class _FakeMessages:
    def __init__(self, captured_calls):
        self._captured_calls = captured_calls

    def create(self, **kwargs):
        self._captured_calls.append(kwargs)
        return SimpleNamespace(
            content=[SimpleNamespace(text="ok")],
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )


class _FakeAnthropicClient:
    def __init__(self, captured_calls):
        self.messages = _FakeMessages(captured_calls)


def _make_model(docs):
    model = Claude.__new__(Claude)
    model.model_version = "claude-test"
    model.image_token = "<image>"
    model.system_prompt = ""
    model.modality = "image"
    model.max_frames_num = 10
    model._rank = 0
    model._world_size = 1
    model.task_dict = {"dummy_task": {"test": docs}}
    return model


def _make_request(context, doc_id=0):
    return Instance(
        request_type="generate_until",
        arguments=(context, {}, lambda doc: doc["images"], doc_id, "dummy_task", "test"),
        idx=doc_id,
        metadata={"task": "dummy_task", "doc_id": doc_id, "repeats": None},
    )


def test_generate_until_interleaved_single_image_token(monkeypatch):
    captured = []
    monkeypatch.setattr(
        claude_module,
        "anthropic",
        SimpleNamespace(Anthropic=lambda: _FakeAnthropicClient(captured)),
        raising=False,
    )

    img = Image.new("RGB", (8, 8), color="red")
    model = _make_model({0: {"images": [img]}})
    results = model.generate_until([_make_request("Before <image> after.")])

    assert len(results) == 1
    assert results[0].text == "ok"
    assert len(captured) == 1
    content = captured[0]["messages"][0]["content"]
    assert [block["type"] for block in content] == ["text", "image", "text"]
    assert content[0]["text"] == "Before "
    assert content[2]["text"] == " after."
    assert isinstance(content[1]["source"]["data"], str)


def test_generate_until_interleaved_multiple_image_tokens(monkeypatch):
    captured = []
    monkeypatch.setattr(
        claude_module,
        "anthropic",
        SimpleNamespace(Anthropic=lambda: _FakeAnthropicClient(captured)),
        raising=False,
    )

    img1 = Image.new("RGB", (8, 8), color="red")
    img2 = Image.new("RGB", (8, 8), color="blue")
    model = _make_model({0: {"images": [img1, img2]}})
    results = model.generate_until([_make_request("Compare <image> and <image> now.")])

    assert len(results) == 1
    assert results[0].text == "ok"
    content = captured[0]["messages"][0]["content"]
    assert [block["type"] for block in content] == ["text", "image", "text", "image", "text"]
    assert content[0]["text"] == "Compare "
    assert content[2]["text"] == " and "
    assert content[4]["text"] == " now."


def test_generate_until_without_image_token(monkeypatch):
    captured = []
    monkeypatch.setattr(
        claude_module,
        "anthropic",
        SimpleNamespace(Anthropic=lambda: _FakeAnthropicClient(captured)),
        raising=False,
    )

    img = Image.new("RGB", (8, 8), color="green")
    model = _make_model({0: {"images": [img]}})
    results = model.generate_until([_make_request("Describe this image.")])

    assert len(results) == 1
    assert results[0].text == "ok"
    content = captured[0]["messages"][0]["content"]
    assert [block["type"] for block in content] == ["image", "text"]
    assert content[1]["text"] == "Describe this image."
