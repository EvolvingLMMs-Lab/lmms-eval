"""Whisper output must keep accents and vowel signs outside English, without a checkpoint download."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

pytest.importorskip("librosa")

from transformers.models.whisper.english_normalizer import EnglishTextNormalizer  # noqa: E402

from lmms_eval.models.simple import whisper  # noqa: E402


def transcribe(text, detected="<|en|>", multilingual=True, **kwargs):
    """Run one clip through the wrapper. Returns the answer and the arguments given to generate()."""
    model = MagicMock(device=torch.device("cpu"), dtype=torch.float32)
    model.eval.return_value = model
    model.generation_config.is_multilingual = multilingual
    with (
        patch.object(whisper, "Accelerator", return_value=SimpleNamespace(num_processes=1, local_process_index=0)),
        patch.object(whisper.WhisperForConditionalGeneration, "from_pretrained", return_value=model),
        patch.object(whisper.AutoProcessor, "from_pretrained"),
    ):
        backend = whisper.Whisper(device="cpu", **kwargs)
    backend.task_dict = {"asr": {"test": [{"array": [0.0], "sampling_rate": 16000}]}}
    backend.processor.return_value.to.return_value = {"input_features": torch.zeros(1, 80, 3000)}
    backend.processor.batch_decode.return_value = [text]
    backend.tokenizer.normalize.side_effect = EnglishTextNormalizer({})
    backend.tokenizer.decode.return_value = "<|endoftext|>"
    backend.tokenizer.convert_ids_to_tokens.return_value = [detected]
    request = SimpleNamespace(args=("transcribe", {}, lambda doc: [doc], 0, "asr", "test"))
    with patch.object(whisper, "downsample_audio", return_value=[0.0]):
        answer = backend.generate_until([request])[0]
    return answer, model.generate.call_args.kwargs


@pytest.mark.parametrize(("token", "text"), [("<|fr|>", "déjà vu, élève"), ("<|hi|>", "किताब मेज पर है")])
def test_non_english_text_is_unchanged(token, text):
    assert transcribe(f" {text}", detected=token)[0] == text


@pytest.mark.parametrize("multilingual", [True, False])
def test_english_is_still_normalized(multilingual):
    assert transcribe(" Mr. Smith isn't here.", multilingual=multilingual)[0] == "mister smith is not here"


@pytest.mark.parametrize("language", ["hi", "Hindi"])
def test_requested_language_reaches_generate(language):
    text, kwargs = transcribe("किताब", detected="<|ur|>", language=language)
    assert (text, kwargs["language"], kwargs["task"]) == ("किताब", ["<|hi|>"], "transcribe")


def test_english_only_checkpoint_gets_no_language():
    assert "language" not in transcribe("hello", multilingual=False, language="en")[1]
