"""Whisper model placement without a checkpoint download or GPU."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from accelerate import DistributedType

pytest.importorskip("librosa")

from lmms_eval.models.simple import whisper  # noqa: E402


@pytest.mark.parametrize(
    ("kwargs", "expected_map", "loaded_on"),
    [
        ({}, "cuda", "cuda:0"),
        ({"device": "cpu"}, "cpu", "cpu"),
        ({"device": "cuda:2"}, "cuda:2", "cuda:2"),
        ({"device_map": "cpu"}, "cpu", "cpu"),
        ({"device_map": "auto"}, "auto", "cpu"),
    ],
)
def test_whisper_single_process_device(kwargs, expected_map, loaded_on):
    model = MagicMock(device=torch.device(loaded_on))
    model.generation_config.is_multilingual = False
    model.eval.return_value = model
    with (
        patch.object(whisper, "Accelerator", return_value=SimpleNamespace(num_processes=1, local_process_index=0)),
        patch.object(whisper.WhisperForConditionalGeneration, "from_pretrained", return_value=model) as load,
        patch.object(whisper.AutoProcessor, "from_pretrained"),
    ):
        backend = whisper.Whisper(**kwargs)

    assert load.call_args.kwargs["device_map"] == expected_map
    assert backend.device == model.device
    model.to.assert_not_called()

    # Even automatic dispatch can place the model on CPU.
    backend.task_dict = {"asr": {"test": [{"array": [0.0], "sampling_rate": 16000}]}}
    request = SimpleNamespace(args=("transcribe", {}, lambda doc: [doc], 0, "asr", "test"))
    backend.processor.batch_decode.return_value = ["hello"]
    backend.tokenizer.normalize.return_value = "hello"
    backend.tokenizer.decode.return_value = ""
    with patch.object(whisper, "downsample_audio", return_value=[0.0]):
        assert backend.generate_until([request]) == ["hello"]
    backend.processor.return_value.to.assert_called_once_with(model.device, dtype=model.dtype)


def test_whisper_multi_process_keeps_rank_device():
    """With several processes each rank keeps its own GPU, whatever device or device_map says."""
    model = MagicMock()
    model.eval.return_value = model
    accelerator = MagicMock(num_processes=2, local_process_index=1, distributed_type=DistributedType.MULTI_GPU, is_local_main_process=False)
    accelerator.prepare_model.return_value = model
    accelerator.unwrap_model.return_value = model
    with (
        patch.object(whisper, "Accelerator", return_value=accelerator),
        patch.object(whisper.WhisperForConditionalGeneration, "from_pretrained", return_value=model) as load,
        patch.object(whisper.AutoProcessor, "from_pretrained"),
    ):
        backend = whisper.Whisper(device="cpu", device_map="cpu")

    assert load.call_args.kwargs["device_map"] == "cuda:1"
    assert backend.device == torch.device("cuda:1")
    assert (backend.rank, backend.world_size) == (1, 2)
    accelerator.prepare_model.assert_called_once_with(model, evaluation_mode=True)
