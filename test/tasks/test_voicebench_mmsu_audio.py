"""Regression tests: VoiceBench and MMSU return 1-D audio for torchcodec's (channels, samples) samples."""

from types import SimpleNamespace

import pytest

from lmms_eval.tasks.mmsu.utils import mmsu_doc_to_audio
from lmms_eval.tasks.voicebench.utils import voicebench_doc_to_audio


class AudioDecoder:
    # Both tasks check this type name; torchcodec's samples are shaped (channels, samples).
    def __init__(self, data, sample_rate=16000):
        self._samples = SimpleNamespace(data=data, sample_rate=sample_rate)

    def get_all_samples(self):
        return self._samples


@pytest.mark.parametrize("doc_to_audio", [voicebench_doc_to_audio, mmsu_doc_to_audio])
def test_doc_to_audio_returns_1d_mono_array(doc_to_audio):
    torch = pytest.importorskip("torch")
    mono = torch.linspace(-1.0, 1.0, 1600).unsqueeze(0)

    (audio,) = doc_to_audio({"audio": AudioDecoder(mono)})
    assert audio["array"].shape == (1600,)
    assert audio["array"].tolist() == pytest.approx(mono[0].tolist())
    assert audio["sampling_rate"] == 16000

    stereo = torch.stack([mono[0], torch.zeros(1600)])
    (audio,) = doc_to_audio({"audio": AudioDecoder(stereo)})
    assert audio["array"].shape == (1600,)
    assert audio["array"].tolist() == pytest.approx((mono[0] / 2).tolist())
