"""Behavioral contract for task-level vLLM sampling parameters."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from lmms_eval.models.chat.vllm import VLLM


def _model():
    model = VLLM.__new__(VLLM)
    model.task_dict = {"task": {"test": [{"question": "What is shown?"}]}}
    model.max_new_tokens = 16
    model.max_pixels = 1605632
    model.min_image_pixels = 28
    model.max_frame_num = 32
    model.fps = None
    model.nframes = 32
    model.is_qwen3_vl = False
    return model


def _request(generation_kwargs):
    def doc_to_messages(doc):
        return [
            {
                "role": "user",
                "content": [{"type": "text", "text": doc["question"]}],
            }
        ]

    return SimpleNamespace(
        arguments=(
            "context",
            doc_to_messages,
            generation_kwargs,
            0,
            "task",
            "test",
        )
    )


def test_vllm_forwards_task_sampling_parameters_without_mutating_input():
    model = _model()
    generation_kwargs = {
        "max_new_tokens": 64,
        "temperature": 0.7,
        "top_p": 0.8,
        "seed": 0,
        "top_k": 20,
        "min_p": 0.1,
        "repetition_penalty": 1.1,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
    }
    original_generation_kwargs = deepcopy(generation_kwargs)

    _, sampling_params = model.make_one_request(_request(generation_kwargs))

    assert sampling_params == {
        "max_tokens": 64,
        "temperature": 0.7,
        "top_p": 0.8,
        "seed": 0,
        "top_k": 20,
        "min_p": 0.1,
        "repetition_penalty": 1.1,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
    }
    assert generation_kwargs == original_generation_kwargs


def test_vllm_preserves_explicit_single_choice():
    model = _model()
    generation_kwargs = {
        "max_new_tokens": 64,
        "temperature": 0.0,
        "top_p": 1.0,
        "n": 1,
    }

    _, sampling_params = model.make_one_request(_request(generation_kwargs))

    assert sampling_params["n"] == 1


@pytest.mark.parametrize("n", [0, 2, -1, 1.0, True, "1"])
def test_vllm_rejects_unsupported_choice_counts(n):
    model = _model()
    generation_kwargs = {
        "max_new_tokens": 64,
        "temperature": 0.0,
        "top_p": 1.0,
        "n": n,
    }

    with pytest.raises(ValueError, match="n.*integer 1"):
        model.make_one_request(_request(generation_kwargs))


def test_vllm_chat_multi_round_passes_stopped_output_to_next_round(monkeypatch):
    from lmms_eval.models.chat import vllm

    model = _model()
    model._rank = 1
    replies = iter(["<think>END</think>AENDtail", "BENDtail"])
    monkeypatch.setattr(model, "_chat_once", lambda *_: next(replies))
    seen = []
    request = _request({"until": ["END"]})
    context, doc_to_messages, *rest = request.arguments

    def messages_for_round(doc, round_idx=0, previous_output=None, previous_round_info=None):
        if round_idx:
            seen.append(previous_output)
            return doc_to_messages(doc), round_idx == 2, None, previous_round_info
        return doc_to_messages(doc)

    request.arguments = (context, messages_for_round, *rest)
    assert vllm.VLLM.generate_until_multi_round(model, [request]) == [["<think>END</think>A", "B"]]
    assert seen == [["<think>END</think>A"], ["<think>END</think>A", "B"]]


def test_vllm_simple_keeps_per_request_stops(monkeypatch):
    from lmms_eval.models.simple import vllm

    model = vllm.VLLM.__new__(vllm.VLLM)
    model._rank = 1
    model.batch_size_per_gpu = 2
    model.max_new_tokens = 8
    model.image_first = False
    model.chat_template = None
    model._tp_world_size = 1
    model._tp_group_cpu = None
    model.task_dict = {"task": {"test": [{}]}}
    outputs = [SimpleNamespace(outputs=[SimpleNamespace(text=text)]) for text in ("AENDtail", "BENDtail")]
    model.client = SimpleNamespace(chat=lambda **_: outputs)
    monkeypatch.setattr(vllm, "SamplingParams", lambda **params: params)
    monkeypatch.setattr(model, "_write_watchdog_heartbeat", lambda *args, **kwargs: None)
    requests = [SimpleNamespace(arguments=("prompt", {"until": until}, lambda _: [], 0, "task", "test")) for until in ("END", [])]

    assert model.generate_until(requests) == ["A", "BENDtail"]


def test_longvila_applies_stops_to_generated_text(monkeypatch):
    from lmms_eval.models.chat import longvila

    model = longvila.LongVila.__new__(longvila.LongVila)
    model._rank = 1
    model.batch_size_per_gpu = 1
    embeds = SimpleNamespace(squeeze=lambda _: None)
    model.make_one_request = lambda _: (embeds, {})
    outputs = [SimpleNamespace(outputs=[SimpleNamespace(text="AENDtail")])]
    model.client = SimpleNamespace(generate=lambda **_: outputs)
    monkeypatch.setattr(longvila, "SamplingParams", lambda **params: params)

    assert model.generate_until([_request({"until": "END"})]) == ["A"]
