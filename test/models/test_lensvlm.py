"""CPU coverage for the LensVLM document protocol, without model downloads."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from PIL import Image

from lmms_eval.api.instance import GenerationResult, Instance, TokenCounts
from lmms_eval.models import get_model
from lmms_eval.models.chat import lensvlm

_READ_SECOND = '<tool_call>{"name":"read_page","arguments":{"page":2}}</tool_call>'


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> lensvlm.LensVLM:
    prompts = SimpleNamespace(SYSTEM_PROMPT_IMAGE_ZOOM="Image zoom", build_user_prompt=lambda question, n: "<image>" * n + f"Question: {question}")
    processor = MagicMock()
    processor.tokenizer.convert_tokens_to_ids.return_value = 99
    processor.apply_chat_template.return_value.to.return_value = {"input_ids": torch.tensor([[1, 2, 3]])}
    model_cls = MagicMock()
    backend = model_cls.from_pretrained.return_value.eval.return_value
    backend.generation_config.eos_token_id = [50, 51]
    backend.device = torch.device("cpu")
    backend.generate.return_value = torch.tensor([[1, 2, 3, 4, 5]])

    monkeypatch.setattr(lensvlm, "_load_prompts", lambda: prompts)
    monkeypatch.setattr(lensvlm, "optional_import", lambda name, attr: (model_cls, True))
    monkeypatch.setattr(lensvlm, "AutoProcessor", MagicMock())
    lensvlm.AutoProcessor.from_pretrained.return_value = processor
    monkeypatch.setattr(lensvlm, "Accelerator", lambda: SimpleNamespace(process_index=0, num_processes=1))
    adapter = get_model("lensvlm")(device="cpu", compression=4, max_turns=2)
    adapter.task_dict = {"docs": {"val": [{"pages": [Image.new("RGB", (400, 600), "red"), Image.new("RGB", (800, 400), "blue")]}]}}
    return adapter


def _request(**kwargs: object) -> Instance:
    def messages(doc: dict) -> list[dict]:
        parts = [{"type": "image", "url": page} for page in doc["pages"]]
        return [{"role": "user", "content": [*parts, {"type": "text", "text": "Which color?"}]}]

    return Instance("generate_until", ("ctx", messages, kwargs, 0, "docs", "val"), idx=0, metadata={"task": "docs", "doc_id": 0, "repeats": 1})


def test_lensvlm_registered() -> None:
    assert get_model("lensvlm").is_simple is False


def test_expand_selected_page_and_stop_at_answer(model: lensvlm.LensVLM) -> None:
    model.processor.decode.side_effect = [f"scan</think>\n{_READ_SECOND}", "confirmed</think>\n<answer>blue END extra</answer>"]
    model.cache_hook = MagicMock()
    request = _request(max_new_tokens=100, temperature=0, until="END")
    results = model.generate_until([request])
    assert results == [GenerationResult("blue", TokenCounts(input_tokens=6, output_tokens=4))]
    model.cache_hook.add_partial.assert_called_once_with("generate_until", ("ctx", request.args[2]), "blue")
    assert model.processor.decode.call_args.args[0].tolist() == [4, 5]
    assert model.model.generate.call_count == 2
    for call in model.model.generate.call_args_list:
        assert call.kwargs["eos_token_id"] == [50, 51, 99]
        assert call.kwargs["max_new_tokens"] == 100
        assert call.kwargs["do_sample"] is False

    system, first, assistant, zoom = model.processor.apply_chat_template.call_args.args[0]
    assert system == {"role": "system", "content": "Image zoom"}
    assert [part["image"].size for part in first["content"][:-1]] == [(200, 300), (400, 200)]
    assert first["content"][-1]["text"] == "Question: Which color?"
    assert assistant == {"role": "assistant", "content": f"scan</think>\n{_READ_SECOND}"}
    assert zoom["role"] == "user"
    assert "Page 2" in zoom["content"][0]["text"]
    original = model.task_dict["docs"]["val"][0]["pages"][1]
    assert zoom["content"][1]["image"] is original
    assert original.size == (800, 400)
    assert zoom["content"][2]["text"].strip() == "</tool_response>"


def test_direct_answers_preserve_order_and_ignore_tools_inside_reasoning(model: lensvlm.LensVLM) -> None:
    model.processor.decode.side_effect = [f"<think>{_READ_SECOND}</think>\nA\nignored", "done</think> B"]
    answers = model.generate_until([_request(until=["\n"]), _request(temperature=0.4, top_p=0.8)])
    assert [result.text for result in answers] == ["A", "B"]
    assert model.model.generate.call_count == 2
    assert model.model.generate.call_args.kwargs["temperature"] == 0.4
    assert model.model.generate.call_args.kwargs["top_p"] == 0.8


def test_unclosed_reasoning_is_not_scored_or_executed(model: lensvlm.LensVLM) -> None:
    model.processor.decode.side_effect = ["<think>unfinished", f"scan</think>blue<think>{_READ_SECOND}"]
    results = model.generate_until([_request(), _request()])
    assert [result.text for result in results] == ["", "blue"]
    assert model.model.generate.call_count == 2


@pytest.mark.parametrize("bad", ["0", "-1", "3", "true", "1.5", '"2"', "null", "garbage"])
def test_invalid_page_does_not_expose_an_image(model: lensvlm.LensVLM, bad: str) -> None:
    model.processor.decode.return_value = _READ_SECOND.replace('"page":2', f'"page":{bad}')
    assert model.generate_until([_request()])[0].text == ""
    model.model.generate.assert_called_once()


def test_reject_unknown_tool_and_unfinished_calls(model: lensvlm.LensVLM) -> None:
    model.processor.decode.side_effect = [_READ_SECOND.replace("read_page", "other"), _READ_SECOND.removesuffix("</tool_call>"), "unfinished"]
    results = model.generate_until([_request(), _request(), _request(max_new_tokens=2)])
    assert [result.text for result in results] == ["", "", ""]
    assert model.model.generate.call_count == 3


def test_turn_budget_and_failed_requests(model: lensvlm.LensVLM) -> None:
    model.processor.decode.return_value = _READ_SECOND
    assert model.generate_until([_request()])[0].text == ""
    assert model.model.generate.call_count == 2
    model.model.generate.side_effect = RuntimeError("inference failed")
    with pytest.raises(RuntimeError, match="inference failed"):
        model.generate_until([_request()])


def test_unsupported_input_or_configuration(model: lensvlm.LensVLM) -> None:
    model.task_dict["docs"]["val"][0]["pages"] = []
    with pytest.raises(ValueError, match="PIL page images"):
        model.generate_until([_request()])
    with pytest.raises(ValueError, match="compression"):
        lensvlm.LensVLM(compression=0)
    with pytest.raises(ValueError, match="max_turns"):
        lensvlm.LensVLM(max_turns=0)


def test_load_prompts_skips_package_initializer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    package = tmp_path / "lensvlm"
    package.mkdir()
    (package / "__init__.py").write_text("raise AssertionError('Unexpected package import')")
    (package / "prompts.py").write_text("SYSTEM_PROMPT_IMAGE_ZOOM = 'Image zoom'")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert lensvlm._load_prompts().SYSTEM_PROMPT_IMAGE_ZOOM == "Image zoom"


def test_missing_prompts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "path", [])
    with pytest.raises(ImportError, match="ml-lensvlm"):
        lensvlm.LensVLM()
