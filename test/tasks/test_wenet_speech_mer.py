"""Regression tests for WenetSpeech MER tokenization (#1636), loading the task without a judge key, and the decoded audio shape."""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from lmms_eval.tasks.wenet_speech.utils import (
    compute_mer,
    tokenize,
    wenet_speech_doc_to_audio,
)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("hello世界", ["hello", "世", "界"]),
        ("hello 世界", ["hello", "世", "界"]),
        ("HELLO世界", ["HELLO", "世", "界"]),
        ("don't", ["don't"]),
        ("hello123", ["hello123"]),
        ("hello_world", ["hello_world"]),
        ("你好世界", ["你", "好", "世", "界"]),
        ("hello", ["hello"]),
        ("", []),
        ("...", []),
    ],
)
def test_tokenize_english_word_chinese_char_boundary(text, expected):
    assert tokenize(text) == expected


def test_mer_whitespace_only_english_chinese_boundary_is_zero():
    assert compute_mer("hello世界", "hello 世界") == pytest.approx(0.0)


def test_mer_single_chinese_char_substitution():
    # hello / 世 / 界 vs hello / 世 / 介 -> 1/3
    assert compute_mer("hello世界", "hello世介") == pytest.approx(1 / 3)


def test_mer_identical_mixed_text_is_zero():
    assert compute_mer("hello世界", "hello世界") == pytest.approx(0.0)


def test_wenet_speech_utils_import_without_openai_api_key():
    # WenetSpeech is scored with MER only, so its utils must not need a judge key.
    env = {key: value for key, value in os.environ.items() if key not in {"OPENAI_API_KEY", "AZURE_OPENAI_API_KEY", "API_TYPE"}}
    script = "from lmms_eval.tasks.wenet_speech.utils import compute_mer\nassert compute_mer('hello世界', 'hello 世界') == 0.0\n"
    completed = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr


def _decoder(data, sample_rate=16000):
    # Stands in for torchcodec's AudioDecoder, whose samples are shaped (channels, samples).
    return SimpleNamespace(get_all_samples=lambda: SimpleNamespace(data=data, sample_rate=sample_rate))


def test_wenet_speech_doc_to_audio_returns_1d_mono_array():
    torch = pytest.importorskip("torch")
    mono = torch.linspace(-1.0, 1.0, 1600).unsqueeze(0)

    (audio,) = wenet_speech_doc_to_audio({"audio": _decoder(mono)})
    assert audio["array"].shape == (1600,)
    assert audio["array"].tolist() == pytest.approx(mono[0].tolist())
    assert audio["sampling_rate"] == 16000

    stereo = torch.stack([mono[0], torch.zeros(1600)])
    (audio,) = wenet_speech_doc_to_audio({"audio": _decoder(stereo)})
    assert audio["array"].shape == (1600,)
    assert audio["array"].tolist() == pytest.approx((mono[0] / 2).tolist())
