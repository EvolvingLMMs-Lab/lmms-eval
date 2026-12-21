import base64
import io
import os
import wave
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
from PIL import Image
from pydantic import BaseModel

from lmms_eval.imports import optional_import
from lmms_eval.models.model_utils.media_encoder import encode_image_to_base64

# Optional video processing dependency. qwen-vl-utils selects and imports its
# decoder lazily when a video is actually processed.
fetch_video, _has_qwen_vl = optional_import("qwen_vl_utils", "fetch_video")


def is_decoded_audio(value: Any) -> bool:
    """Return True if ``value`` is an in-memory decoded audio object or waveform dict."""
    if isinstance(value, dict):
        return "array" in value and "sampling_rate" in value
    if type(value).__name__ in ("AudioDecoder", "AudioSamples"):
        return True
    if hasattr(value, "get_all_samples") and callable(value.get_all_samples):
        return True
    if hasattr(value, "sample_rate") and (hasattr(value, "data") or hasattr(value, "samples") or hasattr(value, "array")):
        return True
    return False


def _to_mono_float32(samples: Any) -> np.ndarray:
    """Normalize an array-like or tensor waveform into a 1-D mono float32 array in [-1, 1]."""
    if hasattr(samples, "detach") and hasattr(samples, "cpu") and hasattr(samples, "numpy"):
        arr = samples.detach().cpu().numpy()
    elif hasattr(samples, "cpu") and hasattr(samples, "numpy"):
        arr = samples.cpu().numpy()
    else:
        arr = np.asarray(samples)

    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        if info.min < 0:
            arr = arr.astype(np.float32) / float(max(abs(info.min), info.max))
        else:
            midpoint = (info.max + 1) / 2.0
            arr = (arr.astype(np.float32) - midpoint) / midpoint
    else:
        arr = arr.astype(np.float32, copy=False)

    if arr.ndim == 0:
        arr = arr.reshape(1)
    elif arr.ndim == 2:
        if arr.shape[0] == 1:
            arr = arr[0]
        elif arr.shape[1] == 1:
            arr = arr[:, 0]
        else:
            channel_axis = 0 if arr.shape[0] <= arr.shape[1] else 1
            arr = arr.mean(axis=channel_axis, dtype=np.float32)
    elif arr.ndim > 2:
        arr = arr.mean(axis=tuple(range(arr.ndim - 1)), dtype=np.float32)

    return np.ascontiguousarray(arr, dtype=np.float32)


def _extract_sample_rate(decoded: Any, audio: Any) -> Optional[int]:
    """Extract an integer sample rate from a decoded audio payload or its source decoder."""
    for obj in (decoded, audio):
        if isinstance(obj, dict):
            rate = obj.get("sampling_rate")
            if rate is None:
                rate = obj.get("sample_rate")
            if rate is not None:
                return int(round(float(rate)))
        for attr in ("sample_rate", "sampling_rate"):
            rate = getattr(obj, attr, None)
            if rate is not None:
                return int(round(float(rate)))
        metadata = getattr(obj, "metadata", None)
        if metadata is not None:
            if isinstance(metadata, dict) and metadata.get("sample_rate") is not None:
                return int(round(float(metadata["sample_rate"])))
            meta_rate = getattr(metadata, "sample_rate", None)
            if meta_rate is not None:
                return int(round(float(meta_rate)))
        desired_rate = getattr(obj, "_desired_sample_rate", None)
        if desired_rate is not None:
            return int(round(float(desired_rate)))
    return None


def decode_audio_waveform(audio: Any) -> Tuple[np.ndarray, int]:
    """Extract a 1-D mono float32 waveform and sample rate from a decoded audio payload."""
    decoded = audio
    if hasattr(audio, "get_all_samples") and callable(audio.get_all_samples):
        decoded = audio.get_all_samples()
    elif not isinstance(audio, dict) and hasattr(audio, "decode") and callable(audio.decode):
        decoded = audio.decode()
    elif not isinstance(audio, dict) and callable(audio) and type(audio).__name__ == "AudioDecoder":
        decoded = audio()

    samples: Any = None
    if isinstance(decoded, dict) and "array" in decoded:
        samples = decoded["array"]
    elif hasattr(decoded, "samples"):
        samples = decoded.samples
    elif hasattr(decoded, "data"):
        samples = decoded.data
    elif hasattr(decoded, "array"):
        samples = decoded.array
    else:
        raise TypeError(f"Unsupported decoded audio object: {type(audio)}")

    sample_rate = _extract_sample_rate(decoded, audio)
    if sample_rate is None or sample_rate <= 0:
        raise ValueError(f"Invalid or missing sample rate for decoded audio object: {sample_rate}")

    return _to_mono_float32(samples), sample_rate


def encode_waveform_to_wav_base64(waveform: np.ndarray, sampling_rate: int) -> str:
    """Encode a waveform into a base64-encoded 16-bit PCM mono WAV string."""
    rate = int(round(float(sampling_rate)))
    if rate <= 0:
        raise ValueError(f"sampling_rate must be positive, got {sampling_rate}")
    mono = _to_mono_float32(waveform)
    pcm = np.round(np.clip(mono, -1.0, 1.0) * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(rate)
        wav_file.writeframes(pcm.tobytes())
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class ChatTextContent(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ChatImageContent(BaseModel):
    type: Literal["image"] = "image"
    url: Any


class VideoSubtitles(BaseModel):
    prefix: str
    cues: List[Tuple[float, float, str]]


class ChatVideoContent(BaseModel):
    type: Literal["video"] = "video"
    url: Any
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    subtitles: Optional[VideoSubtitles] = None


class ChatAudioContent(BaseModel):
    type: Literal["audio"] = "audio"
    url: Any


ChatContent = Union[ChatTextContent, ChatImageContent, ChatVideoContent, ChatAudioContent]


class ChatMessage(BaseModel):
    role: Literal["user", "system", "assistant"]
    content: List[ChatContent]


class ChatMessages(BaseModel):
    messages: List[ChatMessage]

    def extract_media(self):
        images = []
        videos = []
        audios = []

        for message in self.messages:
            for content in message.content:
                if content.type == "image":
                    images.append(content.url)
                elif content.type == "video":
                    videos.append(content.url)
                elif content.type == "audio":
                    audios.append(content.url)

        return images, videos, audios

    def to_hf_messages(
        self,
        video_kwargs: Optional[Dict[str, str]] = None,
        image_kwargs: Optional[Dict[str, str]] = None,
    ):
        if video_kwargs is None:
            video_kwargs = {}
        if image_kwargs is None:
            image_kwargs = {}
        _num_frames = video_kwargs.get("nframes", 32)  # noqa: F841
        hf_messages = []
        for message in self.messages:
            hf_message = {"role": message.role, "content": []}
            for content in message.content:
                if content.type == "text":
                    hf_message["content"].append({"type": "text", "text": content.text})
                elif content.type == "image":
                    hf_message["content"].append({"type": "image", "image": content.url, **image_kwargs})
                elif content.type == "video":
                    video_item = {"type": "video", "video": content.url, **video_kwargs}
                    if content.start_time is not None:
                        video_item["video_start"] = content.start_time
                    if content.end_time is not None:
                        video_item["video_end"] = content.end_time
                    if content.subtitles is not None:
                        video_item["subtitles"] = content.subtitles.model_dump()
                    hf_message["content"].append(video_item)
                elif content.type == "audio":
                    hf_message["content"].append({"type": "audio", "audio": content.url})
            hf_messages.append(hf_message)
        return hf_messages

    def to_openai_messages(self, video_kwargs: Optional[Dict[str, str]] = None, pass_video_url: bool = False, audio_format: str = "audio_url", audio_encoding: str = "base64"):
        if audio_format not in ("audio_url", "input_audio"):
            raise ValueError("audio_format must be audio_url or input_audio")
        if audio_encoding not in ("base64", "data-uri"):
            raise ValueError("audio_encoding must be base64 or data-uri")
        if video_kwargs is None:
            video_kwargs = {}
        openai_messages = []
        encode_cache: Dict[Tuple[object, ...], str] = {}
        image_format = os.getenv("LMMS_IMAGE_ENCODE_FORMAT", "PNG").upper()
        mime_type = f"image/{'jpeg' if image_format == 'JPG' else image_format.lower()}"
        quality = int(os.getenv("LMMS_IMAGE_JPEG_QUALITY", "85")) if image_format in {"JPEG", "JPG", "WEBP"} else None
        for message in self.messages:
            openai_message = {"role": message.role, "content": []}
            for content in message.content:
                if content.type == "text":
                    openai_message["content"].append({"type": "text", "text": content.text})
                elif content.type == "image":
                    openai_message["content"].append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime_type};base64,{self.encode_image(content.url, encode_cache, image_format, quality)}"},
                        }
                    )
                elif content.type == "video":
                    if pass_video_url:
                        if content.start_time not in (None, 0.0) or content.end_time is not None:
                            raise ValueError(f"pass_video_url=True cannot send a video interval (start_time={content.start_time}, end_time={content.end_time}). Use a pre-trimmed clip or set pass_video_url=False to sample frames locally.")
                        # Forward the video as a URL so the server can decode it (e.g., vLLM's
                        # media_io_kwargs). Local paths are normalized to file:// so absolute-time
                        # frame indexing is preserved instead of being lost in client-side decoding.
                        url = content.url
                        if not url.startswith(("http://", "https://", "file://", "data:")):
                            url = f"file://{os.path.abspath(url)}"
                        openai_message["content"].append({"type": "video_url", "video_url": {"url": url}})
                        continue
                    if fetch_video is None:
                        raise ImportError("qwen_vl_utils is required for video processing. Please install it with: pip install qwen-vl-utils")
                    video_arg = {"type": "video", "video": content.url, **video_kwargs}
                    if content.start_time is not None:
                        video_arg["video_start"] = content.start_time
                    if content.end_time is not None:
                        video_arg["video_end"] = content.end_time
                    video_input = fetch_video(video_arg)
                    for frame in video_input:
                        image = Image.fromarray(frame.permute(1, 2, 0).numpy().astype(np.uint8))
                        openai_message["content"].append(
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime_type};base64,{self.encode_image(image, encode_cache, image_format, quality)}"},
                            }
                        )
                elif content.type == "audio":
                    if is_decoded_audio(content.url):
                        waveform, sampling_rate = decode_audio_waveform(content.url)
                        encoded = encode_waveform_to_wav_base64(waveform, sampling_rate)
                        if audio_format == "input_audio":
                            if audio_encoding == "data-uri":
                                encoded = "data:audio/wav;base64," + encoded
                            openai_message["content"].append(
                                {
                                    "type": "input_audio",
                                    "input_audio": {
                                        "data": encoded,
                                        "format": "wav",
                                    },
                                }
                            )
                        else:
                            openai_message["content"].append(
                                {
                                    "type": "audio_url",
                                    "audio_url": {"url": f"data:audio/wav;base64,{encoded}"},
                                }
                            )
                    elif audio_format == "input_audio":
                        path = Path(content.url)
                        extension = path.suffix.lower().lstrip(".")
                        if extension not in ("mp3", "wav"):
                            raise ValueError("input_audio requires a local MP3 or WAV file")
                        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
                        if audio_encoding == "data-uri":
                            audio_mime = "audio/mpeg" if extension == "mp3" else "audio/wav"
                            encoded = f"data:{audio_mime};base64," + encoded
                        openai_message["content"].append(
                            {
                                "type": "input_audio",
                                "input_audio": {
                                    "data": encoded,
                                    "format": extension,
                                },
                            }
                        )
                    else:
                        openai_message["content"].append({"type": "audio_url", "audio_url": {"url": content.url}})
            openai_messages.append(openai_message)
        return openai_messages

    def to_qwen3_vl_openai_messages(self, video_kwargs: Optional[Dict[str, str]] = None):
        if video_kwargs is None:
            video_kwargs = {}
        openai_messages = []
        encode_cache: Dict[Tuple[object, ...], str] = {}
        image_format = os.getenv("LMMS_IMAGE_ENCODE_FORMAT", "PNG").upper()
        mime_type = f"image/{'jpeg' if image_format == 'JPG' else image_format.lower()}"
        quality = int(os.getenv("LMMS_IMAGE_JPEG_QUALITY", "85")) if image_format in {"JPEG", "JPG", "WEBP"} else None
        for message in self.messages:
            openai_message = {"role": message.role, "content": []}
            for content in message.content:
                if content.type == "text":
                    openai_message["content"].append({"type": "text", "text": content.text})
                elif content.type == "image":
                    openai_message["content"].append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime_type};base64,{self.encode_image(content.url, encode_cache, image_format, quality)}"},
                        }
                    )
                elif content.type == "video":
                    if fetch_video is None:
                        raise ImportError("qwen_vl_utils is required for video processing. Please install it with: pip install qwen-vl-utils")
                    video_arg = {"type": "video", "video": content.url, **video_kwargs}
                    if content.start_time is not None:
                        video_arg["video_start"] = content.start_time
                    if content.end_time is not None:
                        video_arg["video_end"] = content.end_time
                    video_input, fps = fetch_video(
                        video_arg,
                        return_video_metadata=True,
                        return_video_sample_fps=True,
                    )
                    frames, video_metadata = video_input
                    timestamps = self._calculate_timestamps(video_metadata)
                    for frame, timestamp in zip(frames, timestamps):
                        image = Image.fromarray(frame.permute(1, 2, 0).numpy().astype(np.uint8))
                        openai_message["content"].append({"type": "text", "text": f"<{timestamp:.1f} seconds>"})
                        openai_message["content"].append(
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime_type};base64,{self.encode_image(image, encode_cache, image_format, quality)}"},
                            }
                        )
                elif content.type == "audio":
                    if is_decoded_audio(content.url):
                        waveform, sampling_rate = decode_audio_waveform(content.url)
                        encoded = encode_waveform_to_wav_base64(waveform, sampling_rate)
                        audio_url = f"data:audio/wav;base64,{encoded}"
                    else:
                        audio_url = content.url
                    openai_message["content"].append({"type": "audio_url", "audio_url": {"url": audio_url}})
            openai_messages.append(openai_message)
        return openai_messages

    def _calculate_timestamps(self, video_metadata: Dict[str, Any]):
        indices = video_metadata["frames_indices"]
        if not isinstance(indices, list):
            indices = indices.tolist()
        fps = video_metadata["fps"]
        # Note this is a hardcode value for Qwen3-VL, should only be used for Qwen3-VL
        merge_size = 2
        if len(indices) % merge_size != 0:
            indices.extend(indices[-1] for _ in range(merge_size - len(indices) % merge_size))
        timestamps = [idx / fps for idx in indices]
        # timestamps = [(timestamps[i] + timestamps[i + merge_size - 1]) / 2 for i in range(0, len(timestamps), merge_size)]
        return timestamps

    def encode_image(
        self,
        image: Union[Image.Image, str],
        cache: Optional[Dict[Tuple[object, ...], str]] = None,
        image_format: str = "PNG",
        quality: Optional[int] = None,
    ):
        normalized_image_format = image_format.upper()
        return encode_image_to_base64(
            image,
            image_format=normalized_image_format,
            convert_rgb=normalized_image_format in {"JPEG", "JPG", "WEBP"},
            quality=quality,
            copy_if_pil=False,
            cache=cache,
            use_path_cache=True,
        )
