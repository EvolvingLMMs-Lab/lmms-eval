"""Llava_OneVision.loglikelihood reads per-request metadata.

The method used to read ``self.metadata``, which no code ever sets, so every
loglikelihood request with visuals crashed with AttributeError. It must read
the Instance's own metadata, the same source generate_until uses.

The LLaVA package is not installed in CI, so its prompt helpers are replaced
with small stand-ins. The loss comes from a real cross-entropy over a fixed
transition table, with prompt tokens masked by the same labels the method
builds, so the returned score follows the model's own loss semantics.
"""

from __future__ import annotations

import math
import sys
import types
from importlib.machinery import ModuleSpec
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import PIL.Image
import pytest
import torch

_decord_stub = types.ModuleType("decord")
_decord_stub.__spec__ = ModuleSpec("decord", loader=None)
_decord_stub.VideoReader = MagicMock()
_decord_stub.cpu = MagicMock()
sys.modules.setdefault("decord", _decord_stub)

import lmms_eval.models.simple.llava_onevision as llava_onevision_module  # noqa: E402
from lmms_eval.api.instance import Instance  # noqa: E402
from lmms_eval.models.simple.llava_onevision import Llava_OneVision  # noqa: E402

IMAGE_TOKEN = "<image>"
IMAGE_TOKEN_INDEX = -200
VOCAB = 8


def _token_id(char: str) -> int:
    return {"Y": 1, "N": 2}.get(char, 0)


def _tokenizer_image_token(prompt, tokenizer, image_token_index, return_tensors=None):
    ids = []
    for i, chunk in enumerate(prompt.split(IMAGE_TOKEN)):
        if i:
            ids.append(image_token_index)
        ids.extend(_token_id(char) for char in chunk)
    return torch.tensor(ids, dtype=torch.long)


class _Conversation:
    roles = ("U", "A")

    def __init__(self) -> None:
        self.messages: list[list] = []

    def append_message(self, role, message) -> None:
        self.messages.append([role, message])

    def get_prompt(self) -> str:
        return "".join(f"{role}:{message or ''}" for role, message in self.messages)

    def copy(self) -> "_Conversation":
        return _Conversation()


class _TableModel(torch.nn.Module):
    """Causal LM with fixed next-token logits and the HF labels loss."""

    def __init__(self) -> None:
        super().__init__()
        table = torch.zeros(VOCAB, VOCAB)
        table[0, 1] = 2.0  # after any prompt char, "Y" is the greedy answer
        table[1, 2] = 1.0
        self.register_buffer("table", table)
        self.calls: list[dict] = []

    def forward(self, input_ids, labels, images, use_cache, **kwargs):
        self.calls.append({"input_ids": input_ids.clone(), "images": images, **kwargs})
        logits = self.table[input_ids.clamp(min=0)]
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), labels[:, 1:].reshape(-1), ignore_index=-100)
        return {"loss": loss, "logits": logits}


def _expected_loss(continuation_tokens: list[int]) -> float:
    """Mean negative log-probability of the continuation under the table."""
    model = _TableModel()
    previous = [0] + continuation_tokens[:-1]
    nll = [-torch.log_softmax(model.table[p], dim=-1)[t].item() for p, t in zip(previous, continuation_tokens)]
    return sum(nll) / len(nll)


@pytest.fixture
def processed_visuals(monkeypatch):
    seen: list[list] = []

    def _process_images(visuals, image_processor, config):
        seen.append(list(visuals))
        return torch.zeros(len(visuals), 3, 2, 2)

    monkeypatch.setattr(llava_onevision_module, "process_images", _process_images, raising=False)
    monkeypatch.setattr(llava_onevision_module, "tokenizer_image_token", _tokenizer_image_token, raising=False)
    monkeypatch.setattr(llava_onevision_module, "conv_templates", {"qwen_1_5": _Conversation()}, raising=False)
    monkeypatch.setattr(llava_onevision_module, "DEFAULT_IMAGE_TOKEN", IMAGE_TOKEN, raising=False)
    monkeypatch.setattr(llava_onevision_module, "IMAGE_TOKEN_INDEX", IMAGE_TOKEN_INDEX, raising=False)
    return seen


def _make_model(docs: dict) -> Llava_OneVision:
    model = Llava_OneVision.__new__(Llava_OneVision)
    model._model = _TableModel()
    model._tokenizer = MagicMock()
    model._image_processor = MagicMock()
    model._config = SimpleNamespace(image_aspect_ratio="anyres_max_9")
    model._device = torch.device("cpu")
    model._rank = 0
    model.conv_template = "qwen_1_5"
    model.token_strategy = "single"
    model.mm_spatial_pool_stride = 2
    model.mm_spatial_pool_mode = "bilinear"
    model.task_dict = docs
    return model


def _request(task: str, doc_id: int, doc_to_visual, continuation: str = " Y", **extra_metadata) -> Instance:
    metadata = {"task": task, "doc_id": doc_id, "repeats": 1, "split": "test", **extra_metadata}
    return Instance(
        request_type="loglikelihood",
        arguments=("Q", continuation, doc_to_visual, doc_id, task, "test"),
        idx=0,
        metadata=metadata,
    )


def _frames(count: int) -> list:
    return [PIL.Image.new("RGB", (4 + i, 4)) for i in range(count)]


def test_image_request_without_video_metadata_is_scored(processed_visuals):
    """An image request with only the standard metadata is scored as an image."""
    image = PIL.Image.new("RGB", (5, 7))
    model = _make_model({"seedbench_ppl": {"test": [{"id": 0}]}})

    [(loss, _)] = model.loglikelihood([_request("seedbench_ppl", 0, lambda doc: [image])])

    assert loss == pytest.approx(_expected_loss([0, 1]))
    assert processed_visuals == [[image]]
    call = model._model.calls[0]
    assert call["image_sizes"] == [[5, 7]]
    assert "modalities" not in call
    assert IMAGE_TOKEN_INDEX in call["input_ids"][0].tolist()


def test_well_formed_answer_keeps_lowest_loss(processed_visuals):
    """The likelier choice keeps the lowest loss, so argmin scoring still picks it."""
    image = PIL.Image.new("RGB", (5, 7))
    model = _make_model({"seedbench_ppl": {"test": [{"id": 0}]}})
    requests = [_request("seedbench_ppl", 0, lambda doc: [image], continuation=choice) for choice in ("Y", "N")]

    losses = [loss for loss, _ in model.loglikelihood(requests)]

    assert losses == pytest.approx([_expected_loss([1]), _expected_loss([2])])
    assert int(np.argmin(losses)) == 0


def test_text_only_request_is_scored_without_images(processed_visuals):
    model = _make_model({"arc_easy": {"test": [{"id": 0}]}})

    [(loss, _)] = model.loglikelihood([_request("arc_easy", 0, lambda doc: None, continuation="Y")])

    assert loss == pytest.approx(_expected_loss([1]))
    assert math.isfinite(loss)
    assert processed_visuals == []
    assert model._model.calls[0]["images"] is None


def test_video_metadata_subsamples_frames_per_request(processed_visuals):
    """task_type=video with sample_frames subsamples that request's frames only."""
    frames = _frames(10)
    image = PIL.Image.new("RGB", (5, 7))
    model = _make_model({"frames_task": {"test": [{"id": 0}]}, "image_task": {"test": [{"id": 0}]}})
    requests = [
        _request("frames_task", 0, lambda doc: frames, task_type="video", sample_frames=4),
        _request("image_task", 0, lambda doc: [image]),
    ]

    result = model.loglikelihood(requests)

    assert len(result) == 2
    assert processed_visuals[0] == [frames[i] for i in (0, 3, 6, 9)]
    assert model._model.calls[0]["modalities"] == ["video"]
    assert "image_sizes" not in model._model.calls[0]
    # The second request carries no video metadata, so it is handled as an image.
    assert processed_visuals[1] == [image]
    assert model._model.calls[1]["image_sizes"] == [[5, 7]]


def test_video_metadata_does_not_leak_from_first_request(processed_visuals):
    """A multi-frame request without metadata is not subsampled by an earlier request's metadata."""
    frames = _frames(6)
    model = _make_model({"image_task": {"test": [{"id": 0}]}, "frames_task": {"test": [{"id": 0}]}})
    requests = [
        _request("image_task", 0, lambda doc: [PIL.Image.new("RGB", (5, 7))]),
        _request("frames_task", 0, lambda doc: frames, task_type="video", sample_frames=2),
        _request("image_task", 0, lambda doc: frames),
    ]

    model.loglikelihood(requests)

    assert processed_visuals[1] == [frames[0], frames[5]]
    assert processed_visuals[2] == frames
    assert "image_sizes" in model._model.calls[2]


def test_video_metadata_with_multiple_token_strategy_uses_one_image_token_per_frame(processed_visuals):
    """token_strategy="multiple" with sampled-frame metadata puts one <image> token per sampled frame."""
    frames = _frames(10)
    model = _make_model({"frames_task": {"test": [{"id": 0}]}})
    model.token_strategy = "multiple"

    [(loss, _)] = model.loglikelihood([_request("frames_task", 0, lambda doc: frames, task_type="video", sample_frames=4)])

    assert math.isfinite(loss)
    assert model._model.calls[0]["input_ids"][0].tolist().count(IMAGE_TOKEN_INDEX) == 4
