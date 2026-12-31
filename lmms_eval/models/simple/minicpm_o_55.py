"""MiniCPM-o 5.5 model for lmms-eval (half-duplex offline multimodal chat).

MiniCPM-o 5.5 is OpenBMB's omni-modal checkpoint (vision, audio, speech and
text) released as ``openbmb/MiniCPM-o-5_5`` with custom ``trust_remote_code``
modeling code.  This wrapper drives the official half-duplex ``model.chat``
path across all input modalities:

* single-image and multi-image chat (PIL images / ``image_url``);
* multi-turn conversations (ordered user/assistant/system messages);
* audio understanding (16 kHz mono float32 or ``audio_url``);
* video understanding (frames + optional audio track through
  ``minicpmo.utils.get_video_frame_audio_segments`` / ``video_url``);
* joint audio-video / image-audio omni-mode chat (``omni_mode=True``);
* OpenAI-style function calling through the model's ``tools`` argument;
* both ``generate_until`` and ``generate_until_multi_round`` requests.

The companion chat wrapper ``minicpm_o_55`` (see
``lmms_eval.models.chat.minicpm_o_55``) consumes lmms-eval's
``doc_to_messages`` output so media and text keep their interleaved order and
multi-turn histories retain their roles.

Environment:
    pip install "transformers>=5.27.0" "minicpmo-utils>=2.0.3" accelerate torch torchaudio
    # plus lmms-eval dependencies: librosa soundfile decord Pillow numpy

Example:
    python -m lmms_eval \\
        --model minicpm_o_55 \\
        --model_args pretrained=openbmb/MiniCPM-o-5_5,device_map=cuda \\
        --tasks mmstar \\
        --batch_size 1
"""

from __future__ import annotations

import os
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from urllib.parse import urlparse

import numpy as np
import torch
from loguru import logger as eval_logger
from PIL import Image
from tqdm import tqdm

from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
from lmms_eval.models.model_utils.minicpm_o_55 import patch_transformers_minicpmo, resolve_torch_dtype

MODEL_REPO = "openbmb/MiniCPM-o-5_5"
AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".wma", ".opus")
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".ts", ".m4v")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff")


def _load_minicpmo_utils():
    """Return ``get_video_frame_audio_segments`` from ``minicpmo-utils``."""

    try:
        from minicpmo.utils import get_video_frame_audio_segments
    except ImportError as e:
        raise ImportError(
            "MiniCPM-o 5.5 video/audio-video evaluation requires the `minicpmo-utils` package. "
            'Install it with `pip install "minicpmo-utils>=2.0.3"`.'
        ) from e
    return get_video_frame_audio_segments


def _is_url(value: Any) -> bool:
    return isinstance(value, str) and value.startswith(("http://", "https://"))


def _url_extension(value: str) -> str:
    return os.path.splitext(urlparse(value).path)[1].lower()


@register_model("minicpm_o_55")
class MiniCPM_O_55(lmms):
    """MiniCPM-o 5.5 half-duplex multimodal evaluation wrapper."""

    def __init__(
        self,
        pretrained: str = MODEL_REPO,
        device: Optional[str] = "cuda",
        device_map: Optional[str] = "cuda",
        batch_size: Optional[Union[int, str]] = 1,
        attn_implementation: str = "sdpa",
        dtype: Optional[Union[str, torch.dtype]] = "bfloat16",
        init_vision: bool = True,
        init_audio: bool = True,
        init_tts: bool = False,
        generate_audio: bool = False,
        enable_thinking: bool = False,
        use_tts_template: bool = False,
        max_slice_nums: Optional[int] = None,
        max_inp_length: Optional[int] = 32768,
        stack_frames: int = 1,
        use_ffmpeg: bool = False,
        use_audio_in_video: bool = True,
        system_prompt: Optional[str] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        assert kwargs == {}, f"Unexpected kwargs: {kwargs}"
        patch_transformers_minicpmo()

        self.system_prompt = system_prompt
        self.init_vision = init_vision
        self.init_audio = init_audio
        self.init_tts = init_tts
        self.generate_audio = generate_audio
        self.enable_thinking = enable_thinking
        self.use_tts_template = use_tts_template
        self.max_slice_nums = max_slice_nums
        self.max_inp_length = max_inp_length
        self.stack_frames = stack_frames
        self.use_ffmpeg = use_ffmpeg
        self.use_audio_in_video = use_audio_in_video

        # Rank/device come from the launcher environment, like the other
        # omni wrappers; requesting a shard-specific device_map also keeps
        # transformers' tp-plan warmup away from an uninitialized plan.
        self._rank = int(os.environ.get("RANK", 0))
        self._world_size = int(os.environ.get("WORLD_SIZE", 1))
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if self._world_size > 1:
            self._device = torch.device(f"cuda:{local_rank}")
            self.device_map = f"cuda:{local_rank}"
        else:
            self._device = torch.device(device or "cuda")
            self.device_map = device_map

        os.environ.setdefault("USE_HUB_KERNELS", "0")
        try:
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:
            raise ImportError("MiniCPM-o 5.5 requires `transformers`; install lmms-eval dependencies with `uv sync` or `pip install -e .`.") from exc

        torch_dtype = resolve_torch_dtype(dtype)
        load_kwargs: Dict[str, Any] = {
            "trust_remote_code": True,
            "attn_implementation": attn_implementation,
            "init_vision": init_vision,
            "init_audio": init_audio,
            "init_tts": init_tts,
        }
        if self.device_map:
            load_kwargs["device_map"] = self.device_map
        try:
            self._model = AutoModel.from_pretrained(pretrained, dtype=torch_dtype, **load_kwargs)
        except TypeError:
            # transformers < 4.56 uses torch_dtype instead of dtype.
            self._model = AutoModel.from_pretrained(pretrained, torch_dtype=torch_dtype, **load_kwargs)
        if not self.device_map:
            self._model = self._model.to(self._device)
        self._model.eval()
        if init_tts and hasattr(self._model, "init_tts"):
            self._model.init_tts()

        processor = AutoProcessor.from_pretrained(pretrained, trust_remote_code=True)
        if hasattr(self._model, "prepare_processor"):
            self._model.prepare_processor(processor=processor)

        self._processor = processor
        self._tokenizer = getattr(processor, "tokenizer", None)
        self._config = getattr(self._model, "config", None)
        self._max_length = int(getattr(self._config, "max_position_embeddings", 32768) or 32768)
        self.batch_size_per_gpu = int(batch_size or 1)
        if self.batch_size_per_gpu > 1:
            eval_logger.warning(f"MiniCPM_O_55 runs one request at a time; batch_size={self.batch_size_per_gpu} only groups requests.")
        eval_logger.info(f"MiniCPM-o 5.5 simplex chat ready: pretrained={pretrained} device_map={self.device_map} init_audio={init_audio}")

    # ------------------------------------------------------------------
    # lmms-eval model interface
    # ------------------------------------------------------------------

    @property
    def config(self):
        return self._config

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model(self):
        return self._model

    @property
    def eot_token_id(self):
        return getattr(self._tokenizer, "eos_token_id", None)

    @property
    def max_length(self):
        return self._max_length

    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    @property
    def device(self):
        return self._device

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        raise NotImplementedError("Loglikelihood is not implemented for MiniCPM_O_55")

    # ------------------------------------------------------------------
    # Media conversion helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_video(value: Any) -> bool:
        if isinstance(value, Path):
            value = str(value)
        if not isinstance(value, str):
            return False
        ext = _url_extension(value) if _is_url(value) else os.path.splitext(value)[1].lower()
        return ext in VIDEO_EXTENSIONS

    @staticmethod
    def _is_audio(value: Any) -> bool:
        if isinstance(value, Path):
            value = str(value)
        if not isinstance(value, str):
            return False
        ext = _url_extension(value) if _is_url(value) else os.path.splitext(value)[1].lower()
        return ext in AUDIO_EXTENSIONS

    @staticmethod
    def _is_image_path(value: Any) -> bool:
        if isinstance(value, Path):
            value = str(value)
        if not isinstance(value, str):
            return False
        ext = _url_extension(value) if _is_url(value) else os.path.splitext(value)[1].lower()
        return ext in IMAGE_EXTENSIONS

    def _load_audio(self, path: str) -> np.ndarray:
        """Load an audio file as 16 kHz mono float32 (official input format)."""

        import librosa

        wav, _ = librosa.load(str(path), sr=16000, mono=True)
        return np.asarray(wav, dtype=np.float32)

    def _load_audio_bytes(self, data: bytes, path_hint: str = "") -> np.ndarray:
        suffix = os.path.splitext(str(path_hint or ""))[1] or ".wav"
        handle = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        try:
            handle.write(data)
            handle.close()
            return self._load_audio(handle.name)
        finally:
            try:
                os.unlink(handle.name)
            except OSError:
                pass

    @staticmethod
    def _load_image(path: Any) -> Image.Image:
        with Image.open(str(path)) as image:
            return image.convert("RGB")

    @staticmethod
    def _image_from_bytes(data: bytes) -> Image.Image:
        with Image.open(BytesIO(bytes(data))) as image:
            return image.convert("RGB")

    def _audio_from_visual(self, visual: Any) -> np.ndarray:
        """Extract a 16 kHz mono float32 array from datasets audio features."""

        if isinstance(visual, np.ndarray):
            return self._resample_audio(visual, 16000)
        if isinstance(visual, torch.Tensor):
            return self._resample_audio(visual.detach().cpu().numpy(), 16000)
        if isinstance(visual, dict) and "array" in visual:
            array = visual["array"]
            if hasattr(array, "detach"):
                array = array.detach().cpu().numpy()
            sr = int(visual.get("sampling_rate", visual.get("sample_rate", 16000)) or 16000)
            return self._resample_audio(np.asarray(array, dtype=np.float32), sr)
        if type(visual).__name__ in ("AudioDecoder", "AudioSamples"):
            if hasattr(visual, "get_all_samples"):
                decoded = visual.get_all_samples()
            else:
                decoded = visual
            audio = getattr(decoded, "samples", None)
            if audio is None:
                audio = getattr(decoded, "array", None)
            if audio is None:
                audio = getattr(decoded, "data", None)
            if audio is None:
                audio = decoded
            if hasattr(audio, "detach"):
                audio = audio.detach().cpu().numpy()
            elif hasattr(audio, "cpu") and hasattr(audio, "numpy"):
                audio = audio.cpu().numpy()
            sr = getattr(decoded, "sample_rate", None) or getattr(decoded, "sampling_rate", None)
            if sr is None:
                sr = getattr(visual, "sampling_rate", 16000)
            return self._resample_audio(np.asarray(audio, dtype=np.float32), int(sr))
        raise ValueError(f"Unsupported audio visual: {type(visual)}")

    @staticmethod
    def _resample_audio(audio: np.ndarray, current_sample_rate: int) -> np.ndarray:
        if not isinstance(audio, np.ndarray):
            audio = np.asarray(audio)
        if audio.ndim == 2:
            # datasets' torchcodec/stereo arrays are usually (channels, samples);
            # handle both channel layouts conservatively.
            axis = 0 if audio.shape[0] <= audio.shape[1] else 1
            audio = np.mean(audio, axis=axis)
        audio = audio.astype(np.float32)
        if int(current_sample_rate) != 16000:
            import librosa

            audio = librosa.resample(audio, orig_sr=int(current_sample_rate), target_sr=16000)
            audio = audio.astype(np.float32)
        return audio

    def _video_content(self, video_path: str) -> Tuple[List[Any], bool]:
        """Extract interleaved per-second [frame, audio] chunks for a video."""

        video_audio = bool(self.init_audio and getattr(self, "use_audio_in_video", True))
        if _is_url(video_path):
            # Let the official content normalizer download/extract URLs.
            item = {
                "type": "video_url",
                "video_url": {
                    "url": video_path,
                    "stack_frames": self.stack_frames,
                    "use_ffmpeg": self.use_ffmpeg,
                    "use_audio": video_audio,
                },
            }
            return [item], video_audio

        get_video_frame_audio_segments = _load_minicpmo_utils()
        video_frames, audio_segments, stacked_frames = get_video_frame_audio_segments(
            video_path,
            stack_frames=self.stack_frames,
            use_ffmpeg=self.use_ffmpeg,
            adjust_audio_length=True,
            use_audio=video_audio,
        )
        frames = list(video_frames or [])
        audios = list(audio_segments) if audio_segments is not None else []
        has_audio = video_audio and any(seg is not None and np.asarray(seg).size > 0 for seg in audios)

        content: List[Any] = []
        if not has_audio:
            content.extend(frames)
            return content, False

        num_frames = len(frames)
        num_audio = len(audios)
        # The omni processor requires strictly paired frame/audio chunks; the
        # extractor can be off by one for odd-duration clips, so pair the
        # shorter side and drop any trailing unpaired item.
        num_chunks = min(num_frames, num_audio) if num_frames and num_audio else max(num_frames, num_audio)
        for i in range(num_chunks):
            if i < num_frames:
                content.append(frames[i])
            if i < num_audio:
                segment = audios[i]
                content.append(np.asarray(segment if segment is not None else np.zeros(16000, dtype=np.float32), dtype=np.float32))
            if stacked_frames is not None and i < len(stacked_frames) and stacked_frames[i] is not None:
                content.append(stacked_frames[i])
        return content, True

    def _media_bytes_to_video(self, data: bytes, path_hint: Any) -> Tuple[List[Any], bool]:
        suffix = os.path.splitext(str(path_hint or ""))[1] or ".mp4"
        handle = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        try:
            handle.write(bytes(data or b""))
            handle.close()
            return self._video_content(handle.name)
        finally:
            try:
                os.unlink(handle.name)
            except OSError:
                pass

    @staticmethod
    def _iter_visual_items(visual: Any):
        if visual is None:
            return
        if isinstance(visual, (list, tuple)):
            for item in visual:
                yield from MiniCPM_O_55._iter_visual_items(item)
        else:
            yield visual

    def build_media_content(self, visual: Any) -> Tuple[List[Any], bool, bool]:
        """Turn one doc's media into ``(content, has_audio, has_video)``.

        Content items are kept in the exact order returned by ``doc_to_visual``
        (or ``doc_to_messages``), because omni tasks like AV-Odyssey place
        audio/image/video tokens at specific positions in the question.
        """

        content: List[Any] = []
        has_audio = False
        has_video = False

        for item in self._iter_visual_items(visual):
            if item is None:
                continue
            if isinstance(item, Image.Image):
                content.append(item.convert("RGB"))
                continue
            if isinstance(item, np.ndarray):
                if self.init_audio:
                    content.append(self._resample_audio(item, 16000))
                    has_audio = True
                continue
            if isinstance(item, torch.Tensor) and item.ndim <= 2 and item.is_floating_point():
                if self.init_audio:
                    content.append(self._audio_from_visual(item))
                    has_audio = True
                continue
            if isinstance(item, Path):
                item = str(item)
            if isinstance(item, str):
                if _is_url(item):
                    ext = _url_extension(item)
                    if ext in VIDEO_EXTENSIONS:
                        has_video = True
                        video_audio = bool(self.init_audio and getattr(self, "use_audio_in_video", True))
                        if video_audio:
                            has_audio = True
                        content.append(
                            {
                                "type": "video_url",
                                "video_url": {
                                    "url": item,
                                    "stack_frames": self.stack_frames,
                                    "use_ffmpeg": self.use_ffmpeg,
                                    "use_audio": video_audio,
                                },
                            }
                        )
                    elif ext in AUDIO_EXTENSIONS:
                        if self.init_audio:
                            content.append({"type": "audio_url", "audio_url": {"url": item}})
                            has_audio = True
                    elif ext in IMAGE_EXTENSIONS:
                        content.append({"type": "image_url", "image_url": {"url": item}})
                    else:
                        # Unknown URL type: try image by default, like the official helper.
                        content.append({"type": "image_url", "image_url": {"url": item}})
                    continue
                if self._is_video(item):
                    has_video = True
                    video_items, video_has_audio = self._video_content(item)
                    content.extend(video_items)
                    has_audio = has_audio or video_has_audio
                    continue
                if self._is_audio(item):
                    if self.init_audio:
                        content.append(self._load_audio(item))
                        has_audio = True
                    else:
                        eval_logger.warning(f"MiniCPM_O_55: skipping audio item {item} because init_audio=False")
                    continue
                content.append(self._load_image(item))
                continue
            if isinstance(item, dict):
                if "array" in item:
                    if self.init_audio:
                        content.append(self._audio_from_visual(item))
                        has_audio = True
                    continue
                item_type = item.get("type")
                if item_type == "image_url" and self.init_vision:
                    content.append(item)
                    continue
                if item_type == "audio_url" and self.init_audio:
                    content.append(item)
                    has_audio = True
                    continue
                if item_type == "video_url":
                    content.append(item)
                    has_video = True
                    url_obj = item.get("video_url")
                    use_audio = True
                    if isinstance(url_obj, dict):
                        use_audio = bool(url_obj.get("use_audio", True))
                    if self.init_audio and getattr(self, "use_audio_in_video", True) and use_audio:
                        has_audio = True
                    continue
                path_hint = item.get("path") or item.get("filename") or ""
                data = item.get("bytes")
                if self._is_video(path_hint):
                    has_video = True
                    if data:
                        video_items, video_has_audio = self._media_bytes_to_video(data, path_hint)
                    else:
                        video_items, video_has_audio = self._video_content(str(path_hint))
                    content.extend(video_items)
                    has_audio = has_audio or video_has_audio
                elif self._is_audio(path_hint):
                    if self.init_audio:
                        if data:
                            content.append(self._load_audio_bytes(bytes(data), path_hint))
                        else:
                            content.append(self._load_audio(str(path_hint)))
                        has_audio = True
                elif data:
                    content.append(self._image_from_bytes(bytes(data)))
                elif path_hint:
                    content.append(self._load_image(path_hint))
                else:
                    eval_logger.warning(f"MiniCPM_O_55: unsupported media dict keys {sorted(item)}")
                continue
            if type(item).__name__ == "AudioDecoder":
                if self.init_audio:
                    content.append(self._audio_from_visual(item))
                    has_audio = True
                continue
            eval_logger.warning(f"MiniCPM_O_55: unsupported visual item {type(item)}")

        return content, has_audio, has_video

    def _convert_media_item(self, item: Any, kind_hint: Optional[str] = None) -> Tuple[List[Any], bool, bool]:
        """Convert one chat content media item to model-native content."""

        # A kind hint from ChatMessages resolves extension-less payloads such
        # as decoded audio dicts or in-memory images.
        if kind_hint == "image" and isinstance(item, Image.Image):
            return [item.convert("RGB")], False, False
        if kind_hint == "audio" and (
            isinstance(item, (dict, np.ndarray, torch.Tensor)) or type(item).__name__ == "AudioDecoder"
        ):
            if not self.init_audio:
                eval_logger.warning("MiniCPM_O_55: skipping chat audio because init_audio=False")
                return [], False, False
            if isinstance(item, dict) and item.get("url") and "array" not in item and not (item.get("bytes") or item.get("path")):
                return [{"type": "audio_url", "audio_url": {"url": item["url"]}}], True, False
            if isinstance(item, str) and _is_url(item):
                return [{"type": "audio_url", "audio_url": {"url": item}}], True, False
            if isinstance(item, dict) and "array" not in item and ("bytes" in item or item.get("path")):
                path_hint = item.get("path") or ""
                data = item.get("bytes")
                arr = self._load_audio_bytes(bytes(data), path_hint) if data else self._load_audio(str(path_hint))
            elif isinstance(item, (str, Path)):
                arr = self._load_audio(str(item))
            else:
                arr = self._audio_from_visual(item)
            return [arr], True, False
        return self.build_media_content(item)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def _build_chat_kwargs(
        self,
        msgs: List[Dict[str, Any]],
        gen_kwargs: Dict[str, Any],
        *,
        has_audio: bool,
        has_video: bool = False,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        max_new_tokens = int(gen_kwargs.get("max_new_tokens", 512))
        temperature = float(gen_kwargs.get("temperature", 0) or 0)
        do_sample = bool(gen_kwargs["do_sample"]) if "do_sample" in gen_kwargs else temperature > 0

        chat_kwargs: Dict[str, Any] = {
            "msgs": msgs,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "enable_thinking": bool(gen_kwargs.get("enable_thinking", self.enable_thinking)),
            "use_tts_template": bool(has_audio or self.use_tts_template),
            "generate_audio": bool(gen_kwargs.get("generate_audio", self.generate_audio)),
        }
        if do_sample:
            if temperature > 0:
                chat_kwargs["temperature"] = temperature
            if gen_kwargs.get("top_p") is not None:
                chat_kwargs["top_p"] = float(gen_kwargs["top_p"])
            if gen_kwargs.get("top_k") is not None:
                chat_kwargs["top_k"] = int(gen_kwargs["top_k"])
        elif gen_kwargs.get("num_beams") is not None:
            chat_kwargs["num_beams"] = int(gen_kwargs["num_beams"])
        if gen_kwargs.get("repetition_penalty") is not None:
            chat_kwargs["repetition_penalty"] = float(gen_kwargs["repetition_penalty"])
        if gen_kwargs.get("min_new_tokens") is not None:
            chat_kwargs["min_new_tokens"] = int(gen_kwargs["min_new_tokens"])
        max_inp_length = gen_kwargs.get("max_inp_length", getattr(self, "max_inp_length", None))
        if max_inp_length is not None:
            chat_kwargs["max_inp_length"] = int(max_inp_length)

        slice_nums = gen_kwargs.get("max_slice_nums", self.max_slice_nums)
        if slice_nums is None and (has_audio or has_video):
            # Official video examples pin max_slice_nums=1 so image slicing
            # does not desynchronize the interleaved placeholder stream.
            slice_nums = 1
        if slice_nums is not None:
            chat_kwargs["max_slice_nums"] = int(slice_nums)
        if gen_kwargs.get("use_image_id") is not None:
            chat_kwargs["use_image_id"] = bool(gen_kwargs["use_image_id"])
        if has_audio and self.init_audio:
            chat_kwargs["omni_mode"] = True

        if tools is None:
            tools = gen_kwargs.get("tools")
        if tools:
            chat_kwargs["tools"] = tools
        return chat_kwargs

    def _call_chat(
        self,
        msgs: List[Dict[str, Any]],
        gen_kwargs: Dict[str, Any],
        *,
        has_audio: bool,
        has_video: bool = False,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        chat_kwargs = self._build_chat_kwargs(msgs, gen_kwargs, has_audio=has_audio, has_video=has_video, tools=tools)
        response = self.model.chat(**chat_kwargs)
        if isinstance(response, tuple):
            answer = response[0] if response else ""
        elif isinstance(response, dict):
            answer = response.get("text", response.get("response", str(response)))
        elif isinstance(response, list):
            answer = response[0] if response else ""
        else:
            answer = response if response is not None else ""
        return answer if isinstance(answer, str) else str(answer)

    @staticmethod
    def _truncate_until(answer: str, until: List[str]) -> str:
        stop = min((answer.find(item) for item in until if item and item in answer), default=-1)
        return answer[:stop] if stop >= 0 else answer

    @staticmethod
    def _strip_image_markers(text: str) -> str:
        """Remove literal MiniCPM image sentinels from free-form text.

        Media is passed to ``model.chat`` as separate content items, and the
        official chat capability inserts the paired ``(<image>./</image>)``
        placeholder for every image.  A task prompt that still carries
        ``<image>`` markers (for example when the marker count does not match
        the image count) would otherwise be tokenized as unbalanced extra
        image-start tokens and make ``processing_minicpmo`` fail while
        stacking image bounds.
        """

        if "<image>" not in text and "</image>" not in text:
            return text
        return text.replace("(<image>./</image>)", "").replace("<image>", "").replace("</image>", "")

    def _messages_for_simple_request(self, visual: Any, context: str) -> Tuple[List[Dict[str, Any]], bool, bool]:
        content, has_audio, has_video = self.build_media_content(visual)
        user_content = list(content)
        context = self._strip_image_markers(context) if isinstance(context, str) else context
        if context:
            user_content.append(context)
        elif not user_content:
            user_content.append("")
        msgs: List[Dict[str, Any]] = []
        if self.system_prompt:
            msgs.append({"role": "system", "content": self.system_prompt})
        msgs.append({"role": "user", "content": user_content})
        return msgs, has_audio, has_video

    @staticmethod
    def _until_from_gen_kwargs(gen_kwargs: Dict[str, Any], eot_token_id: Any = None, tokenizer: Any = None) -> List[str]:
        until = gen_kwargs.get("until")
        if until is None:
            if tokenizer is not None and eot_token_id is not None:
                decoded = tokenizer.decode(eot_token_id)
                return [decoded] if decoded else []
            return []
        if isinstance(until, str):
            return [until]
        if isinstance(until, list):
            return until
        raise ValueError(f"Expected `gen_kwargs['until']` to be a str or list, got {type(until)}")

    def generate_until(self, requests: List[Instance]) -> List[str]:
        res: List[str] = []

        def _collate(x):
            toks = self.tokenizer.encode(x[0]) if self.tokenizer is not None else []
            return -len(toks), x[0]

        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")
        re_ords = utils.Collator([reg.args for reg in requests], _collate, grouping=True)
        chunks = re_ords.get_batched(n=self.batch_size, batch_fn=None)
        failed = 0

        for chunk in chunks:
            contexts, all_gen_kwargs, doc_to_visual, doc_id, task, split = zip(*chunk)
            task = task[0]
            split = split[0]
            visuals = [doc_to_visual[0](self.task_dict[task][split][ids]) for ids in doc_id]
            gen_kwargs = dict(all_gen_kwargs[0])
            until = self._until_from_gen_kwargs(gen_kwargs, self.eot_token_id, self.tokenizer)
            raise_on_error = bool(gen_kwargs.get("raise_on_error", False))

            for i, context in enumerate(contexts):
                visual = visuals[i] if i < len(visuals) else None
                try:
                    msgs, has_audio, has_video = self._messages_for_simple_request(visual, context)
                    answer = self._call_chat(msgs, gen_kwargs, has_audio=has_audio, has_video=has_video)
                    answer = self._truncate_until(answer, until)
                except Exception as e:
                    if raise_on_error:
                        raise
                    failed += 1
                    eval_logger.error(f"Error in generating: {e}")
                    answer = ""

                res.append(answer)
                self.cache_hook.add_partial("generate_until", (context, gen_kwargs), answer)
                pbar.update(1)

        res = re_ords.get_original(res)
        pbar.close()
        if failed:
            eval_logger.warning(f"MiniCPM_O_55: {failed}/{len(requests)} requests failed and were returned as empty answers; set raise_on_error: true to stop at the first failure.")
        return res

    def generate_until_multi_round(self, requests: List[Instance]) -> List[List[str]]:
        """Run per-document multi-round generation.

        Requests carry ``(context, gen_kwargs, doc_to_visual, doc_to_text,
        doc_id, task, split)``.  ``doc_to_text`` returns either the initial
        prompt (round 0, already in ``context``) or a 5-tuple
        ``(visuals, next_context, terminal, previous_output, previous_round_info)``
        for later rounds (the same protocol as the other lmms-eval wrappers).
        """

        res: List[List[str]] = []
        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")
        failed = 0

        for request in requests:
            if len(request.args) != 7:
                raise ValueError(f"MiniCPM_O_55 generate_until_multi_round expects 7 request arguments, got {len(request.args)}")
            context, all_gen_kwargs, doc_to_visual, doc_to_text, doc_id, task, split = request.args
            gen_kwargs = dict(all_gen_kwargs)
            raise_on_error = bool(gen_kwargs.get("raise_on_error", False))
            max_rounds = int(gen_kwargs.get("max_rounds", 64))
            until = self._until_from_gen_kwargs(gen_kwargs, self.eot_token_id, self.tokenizer)
            doc = self.task_dict[task][split][doc_id]
            visuals = doc_to_visual(doc) if callable(doc_to_visual) else doc_to_visual
            round_outputs: List[str] = []
            previous_round_info = None

            for round_idx in range(max_rounds):
                if round_idx > 0:
                    try:
                        payload = doc_to_text(
                            doc,
                            previous_output=list(round_outputs),
                            round_idx=round_idx,
                            previous_round_info=previous_round_info,
                        )
                    except TypeError:
                        # Some lightweight tasks only accept round_idx/previous_output.
                        payload = doc_to_text(doc, previous_output=list(round_outputs), round_idx=round_idx)
                    if isinstance(payload, tuple) and len(payload) == 5:
                        visuals, context, terminal, updated_outputs, previous_round_info = payload
                        if updated_outputs is not None:
                            round_outputs = list(updated_outputs)
                        if terminal:
                            break
                    elif isinstance(payload, tuple) and len(payload) == 4:
                        visuals, context, terminal, previous_round_info = payload
                        if terminal:
                            break
                    elif isinstance(payload, str):
                        context = payload
                        visuals = []
                    else:
                        break

                try:
                    msgs, has_audio, has_video = self._messages_for_simple_request(visuals, context)
                    answer = self._call_chat(msgs, gen_kwargs, has_audio=has_audio, has_video=has_video)
                    answer = self._truncate_until(answer, until)
                except Exception as e:
                    if raise_on_error:
                        raise
                    failed += 1
                    eval_logger.error(f"Error in generating multi-round request (round {round_idx}): {e}")
                    answer = ""
                round_outputs.append(answer)

            res.append(round_outputs)
            self.cache_hook.add_partial("generate_until_multi_round", (str(context), gen_kwargs), round_outputs)
            pbar.update(1)

        pbar.close()
        if failed:
            eval_logger.warning(f"MiniCPM_O_55: {failed} multi-round generation failure(s) returned as empty answers; set raise_on_error: true to stop at the first failure.")
        return res
