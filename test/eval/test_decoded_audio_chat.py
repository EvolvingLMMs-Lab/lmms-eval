"""Tests for decoded audio handling across ConfigurableMessagesTask, protocol, and chat adapters."""

from __future__ import annotations

import ast
import base64
import io
import json
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image as PIL_Image

from lmms_eval.api.task import ConfigurableMessagesTask
from lmms_eval.protocol import (
    ChatMessages,
    decode_audio_waveform,
    encode_waveform_to_wav_base64,
    is_decoded_audio,
)

ROOT = Path(__file__).resolve().parents[2]


class AudioSamples:
    """Minimal stand-in for torchcodec.decoders.AudioSamples."""

    def __init__(self, data, sample_rate: int):
        self.data = data
        self.sample_rate = sample_rate


class AudioDecoder:
    """Minimal stand-in for torchcodec.decoders.AudioDecoder."""

    def __init__(self, data, sample_rate: int):
        self._samples = AudioSamples(data=data, sample_rate=sample_rate)
        self.metadata = SimpleNamespace(sample_rate=sample_rate)

    def get_all_samples(self):
        return self._samples


def _decode_wav_b64(encoded: str) -> tuple[np.ndarray, int, int, int]:
    raw = base64.b64decode(encoded)
    with wave.open(io.BytesIO(raw), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sampwidth = wav_file.getsampwidth()
        framerate = wav_file.getframerate()
        pcm = np.frombuffer(wav_file.readframes(wav_file.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / 32767.0, framerate, channels, sampwidth


def _extract_method(rel_path: str, method_name: str, namespace: dict):
    source = (ROOT / rel_path).read_text()
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    seg = ast.get_source_segment(source, item)
                    # Strip leading class-body indentation before exec
                    lines = seg.splitlines()
                    indent = len(lines[0]) - len(lines[0].lstrip())
                    dedented = "\n".join(line[indent:] if len(line) >= indent else line for line in lines)
                    exec(dedented, namespace)
                    return namespace[method_name]
    raise LookupError(f"{method_name} not found in {rel_path}")


class TestVisualToContentDecodedAudio:
    """Verify ConfigurableMessagesTask._visual_to_content preserves decoded audio inputs."""

    def test_audio_decoder_classified_as_audio(self):
        decoder = AudioDecoder(torch.zeros((1, 800), dtype=torch.float32), sample_rate=16000)
        item = ConfigurableMessagesTask._visual_to_content(decoder)
        assert item["type"] == "audio"
        assert item["url"] is decoder

    def test_audio_samples_classified_as_audio(self):
        samples = AudioSamples(data=np.zeros((1, 800), dtype=np.float32), sample_rate=16000)
        item = ConfigurableMessagesTask._visual_to_content(samples)
        assert item["type"] == "audio"
        assert item["url"] is samples

    def test_hf_waveform_dict_classified_as_audio_and_preserves_array(self):
        waveform_dict = {
            "path": "7902-96591-0000.flac",
            "array": np.linspace(-0.5, 0.5, 1600, dtype=np.float32),
            "sampling_rate": 16000,
        }
        item = ConfigurableMessagesTask._visual_to_content(waveform_dict)
        assert item["type"] == "audio"
        assert item["url"] is waveform_dict
        assert "array" in item["url"]
        assert item["url"]["sampling_rate"] == 16000

    def test_video_interval_dict_stays_video(self):
        video_dict = {"path": "clip.webm", "video_start": 1.5, "video_end": 4.0}
        item = ConfigurableMessagesTask._visual_to_content(video_dict)
        assert item == {"type": "video", "url": "clip.webm", "start_time": 1.5, "end_time": 4.0}

    def test_explicit_audio_dict_with_audio_key(self):
        decoder = AudioDecoder(torch.zeros((1, 400), dtype=torch.float32), sample_rate=16000)
        item = ConfigurableMessagesTask._visual_to_content({"type": "audio", "audio": decoder})
        assert item == {"type": "audio", "url": decoder}

    def test_visual_to_content_is_self_contained_for_ast_exec(self):
        """Ensure _visual_to_content only relies on os and PIL_Image (matching test_video_interval.py)."""
        ns = {"os": __import__("os"), "PIL_Image": PIL_Image}
        fn = _extract_method("lmms_eval/api/task.py", "_visual_to_content", ns)

        class _TaskStub:
            _IMAGE_EXTS = {".png"}
            _AUDIO_EXTS = {".wav", ".flac"}

        decoder = AudioDecoder(np.zeros((1, 160), dtype=np.float32), sample_rate=16000)
        assert fn(_TaskStub, decoder) == {"type": "audio", "url": decoder}
        waveform_dict = {"path": "sample.flac", "array": np.zeros(160, dtype=np.float32), "sampling_rate": 16000}
        assert fn(_TaskStub, waveform_dict) == {"type": "audio", "url": waveform_dict}


class TestProtocolDecodedAudioSerialization:
    """Verify waveform decoding and OpenAI/vLLM message serialization."""

    def test_decode_audio_waveform_handles_decoder_dict_channels_and_int16(self):
        t = np.linspace(0.0, 0.05, 800, endpoint=False, dtype=np.float32)
        sine = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)

        # Torch tensor (1, N) inside AudioDecoder
        decoder = AudioDecoder(torch.from_numpy(sine).unsqueeze(0), sample_rate=16000)
        assert is_decoded_audio(decoder)
        arr, sr = decode_audio_waveform(decoder)
        assert sr == 16000
        assert arr.dtype == np.float32
        assert arr.shape == (800,)
        np.testing.assert_allclose(arr, sine, atol=1e-6)

        # Stereo (2, N) downmix in waveform dict
        stereo = np.stack([sine, np.zeros_like(sine)], axis=0)
        wf_dict = {"path": "stereo.flac", "array": stereo, "sampling_rate": 24000}
        assert is_decoded_audio(wf_dict)
        arr2, sr2 = decode_audio_waveform(wf_dict)
        assert sr2 == 24000
        assert arr2.shape == (800,)
        np.testing.assert_allclose(arr2, sine * 0.5, atol=1e-6)

        # int16 PCM input
        pcm_dict = {"array": np.array([0, 16384, -16384], dtype=np.int16), "sampling_rate": 8000}
        arr3, sr3 = decode_audio_waveform(pcm_dict)
        assert sr3 == 8000
        np.testing.assert_allclose(arr3, np.array([0.0, 0.5, -0.5], dtype=np.float32), atol=1e-4)

        # Plain path strings are not treated as decoded audio
        assert not is_decoded_audio("/tmp/sample.wav")
        assert not is_decoded_audio("https://example.com/audio.mp3")

    def test_wav_round_trip_fidelity(self):
        t = np.linspace(0.0, 0.02, 320, endpoint=False, dtype=np.float32)
        sine = 0.6 * np.sin(2.0 * np.pi * 500.0 * t)
        b64 = encode_waveform_to_wav_base64(sine, 16000)
        decoded, rate, channels, sampwidth = _decode_wav_b64(b64)
        assert (rate, channels, sampwidth) == (16000, 1, 2)
        assert decoded.shape == sine.shape
        np.testing.assert_allclose(decoded, sine, atol=1e-4)

    @pytest.mark.parametrize("audio_kind", ["decoder", "dict"])
    def test_to_openai_messages_audio_url_and_input_audio(self, audio_kind: str):
        t = np.linspace(0.0, 0.01, 160, endpoint=False, dtype=np.float32)
        sine = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
        audio_obj = AudioDecoder(torch.from_numpy(sine).unsqueeze(0), sample_rate=16000) if audio_kind == "decoder" else {"path": "sample.flac", "array": sine, "sampling_rate": 16000}

        raw_messages = ConfigurableMessagesTask._build_user_turn([audio_obj], "Transcribe this speech.")
        chat_messages = ChatMessages(messages=raw_messages)

        # 1. Default audio_format="audio_url" (used by openai default and vllm)
        url_msgs = chat_messages.to_openai_messages(audio_format="audio_url")
        json.dumps(url_msgs)  # Must be JSON-serializable for OpenAI / vLLM payloads
        audio_part = url_msgs[0]["content"][0]
        assert audio_part["type"] == "audio_url"
        data_uri = audio_part["audio_url"]["url"]
        assert data_uri.startswith("data:audio/wav;base64,")
        decoded, rate, channels, sampwidth = _decode_wav_b64(data_uri.split(",", 1)[1])
        assert (rate, channels, sampwidth) == (16000, 1, 2)
        np.testing.assert_allclose(decoded, sine, atol=1e-4)

        # 2. audio_format="input_audio" with base64 encoding
        input_b64_msgs = chat_messages.to_openai_messages(audio_format="input_audio", audio_encoding="base64")
        json.dumps(input_b64_msgs)
        part_b64 = input_b64_msgs[0]["content"][0]
        assert part_b64["type"] == "input_audio"
        assert part_b64["input_audio"]["format"] == "wav"
        decoded_b64, rate_b64, _, _ = _decode_wav_b64(part_b64["input_audio"]["data"])
        assert rate_b64 == 16000
        np.testing.assert_allclose(decoded_b64, sine, atol=1e-4)

        # 3. audio_format="input_audio" with data-uri encoding
        input_uri_msgs = chat_messages.to_openai_messages(audio_format="input_audio", audio_encoding="data-uri")
        json.dumps(input_uri_msgs)
        part_uri = input_uri_msgs[0]["content"][0]
        assert part_uri["input_audio"]["format"] == "wav"
        assert part_uri["input_audio"]["data"].startswith("data:audio/wav;base64,")

        # 4. to_qwen3_vl_openai_messages also serializes decoded audio
        qwen3_msgs = chat_messages.to_qwen3_vl_openai_messages()
        json.dumps(qwen3_msgs)
        assert qwen3_msgs[0]["content"][0]["type"] == "audio_url"
        assert qwen3_msgs[0]["content"][0]["audio_url"]["url"].startswith("data:audio/wav;base64,")

    def test_local_wav_path_still_works_unchanged(self, tmp_path: Path):
        wav_path = tmp_path / "clip.wav"
        raw = base64.b64decode(encode_waveform_to_wav_base64(np.zeros(160, dtype=np.float32), 16000))
        wav_path.write_bytes(raw)

        chat_messages = ChatMessages(messages=[{"role": "user", "content": [{"type": "audio", "url": str(wav_path)}]}])
        url_msgs = chat_messages.to_openai_messages(audio_format="audio_url")
        assert url_msgs[0]["content"][0] == {"type": "audio_url", "audio_url": {"url": str(wav_path)}}

        input_msgs = chat_messages.to_openai_messages(audio_format="input_audio", audio_encoding="base64")
        assert input_msgs[0]["content"][0]["input_audio"]["format"] == "wav"
        assert base64.b64decode(input_msgs[0]["content"][0]["input_audio"]["data"]) == raw


class TestQwenOmniChatAudioNormalization:
    """Verify Qwen2.5-Omni and Qwen3-Omni chat adapters normalize decoded audio before process_mm_info."""

    @pytest.mark.parametrize(
        "rel_path",
        [
            "lmms_eval/models/chat/qwen2_5_omni.py",
            "lmms_eval/models/chat/qwen3_omni.py",
        ],
    )
    def test_prepare_hf_messages_normalizes_and_resamples_decoded_audio(self, rel_path: str):
        ns = {
            "decode_audio_waveform": decode_audio_waveform,
            "is_decoded_audio": is_decoded_audio,
        }
        prepare_hf_messages = _extract_method(rel_path, "_prepare_hf_messages", ns)

        resample_calls = []

        class _StubAdapter:
            def resample_audio(self, audio: np.ndarray, current_sample_rate: int) -> np.ndarray:
                resample_calls.append((audio.shape, audio.dtype, current_sample_rate))
                if current_sample_rate != 16000:
                    # Deterministic stub downsampling to verify resampling is invoked
                    target_len = max(1, int(round(len(audio) * 16000 / current_sample_rate)))
                    return np.zeros(target_len, dtype=np.float32)
                return audio

        stub = _StubAdapter()
        decoder_48k = AudioDecoder(torch.ones((1, 4800), dtype=torch.float32) * 0.25, sample_rate=48000)
        wf_dict_16k = {"path": "utt.flac", "array": np.ones(1600, dtype=np.float32) * 0.5, "sampling_rate": 16000}

        chat_messages = ChatMessages(
            messages=ConfigurableMessagesTask._build_user_turn(
                [decoder_48k, wf_dict_16k, "already_a_path.wav"],
                "Transcribe both clips.",
            )
        )
        hf_messages = chat_messages.to_hf_messages()
        prepared = prepare_hf_messages(stub, hf_messages)

        blocks = prepared[0]["content"]
        assert isinstance(blocks[0]["audio"], np.ndarray)
        assert blocks[0]["audio"].dtype == np.float32
        assert blocks[0]["audio"].shape == (1600,)  # 4800 @ 48kHz -> 1600 @ 16kHz

        assert isinstance(blocks[1]["audio"], np.ndarray)
        assert blocks[1]["audio"].dtype == np.float32
        assert blocks[1]["audio"].shape == (1600,)
        np.testing.assert_allclose(blocks[1]["audio"], 0.5)

        # String paths pass through untouched for process_mm_info
        assert blocks[2]["audio"] == "already_a_path.wav"
        assert blocks[3] == {"type": "text", "text": "Transcribe both clips."}

        # Original hf_messages are not mutated in place
        assert hf_messages[0]["content"][0]["audio"] is decoder_48k
        assert hf_messages[0]["content"][1]["audio"] is wf_dict_16k
        assert resample_calls == [((4800,), np.float32, 48000), ((1600,), np.float32, 16000)]
