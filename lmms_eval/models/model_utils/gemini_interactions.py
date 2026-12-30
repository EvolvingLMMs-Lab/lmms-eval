"""Helpers for opt-in Google Gemini Interactions API execution in lmms-eval.

Keeps Interactions wire conversion, safety mapping, background polling, usage
extraction, retry handling, and error classification isolated from the default
GenerateContent path and free of private google-genai imports so both v2.x and
v3.x SDKs work.
"""

from __future__ import annotations

import base64
import io
import mimetypes
import os
import re
import time
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple, Optional, Tuple

from loguru import logger as eval_logger
from PIL import Image

from lmms_eval.api.instance import REQUEST_FAILED_PREFIX, TokenCounts
from lmms_eval.models.model_utils.concurrency_control import is_rate_limit_error
from lmms_eval.models.model_utils.usage_metrics import log_usage

# 15 MiB raw bytes (~20 MiB base64) stays safely within the Interactions API's
# 20 MB inline request payload cap.
INLINE_MEDIA_MAX_BYTES = 15 * 1024 * 1024

_INTERACTIONS_SAFETY_CATEGORIES: Tuple[str, ...] = (
    "harassment",
    "hate_speech",
    "sexually_explicit",
    "dangerous_content",
)

_SAFETY_THRESHOLD_MAP: dict[str, str] = {
    "block_none": "off",
    "none": "off",
    "off": "off",
    "block_only_high": "block_only_high",
    "only_high": "block_only_high",
    "high": "block_only_high",
    "block_medium_and_above": "block_medium_and_above",
    "medium_and_above": "block_medium_and_above",
    "medium": "block_medium_and_above",
    "block_low_and_above": "block_low_and_above",
    "low_and_above": "block_low_and_above",
    "low": "block_low_and_above",
}

_VIDEO_MIME_TYPES: dict[str, str] = {
    ".mp4": "video/mp4",
    ".mov": "video/mov",
    ".webm": "video/webm",
    ".avi": "video/avi",
    ".flv": "video/x-flv",
    ".wmv": "video/wmv",
    ".mkv": "video/x-matroska",
}

_NON_TERMINAL_STATUSES: frozenset[str] = frozenset({"in_progress", "queued"})
_POLL_SCHEDULE_SECONDS: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 5.0)
_MAX_CONSECUTIVE_POLL_ERRORS = 6

_SAFETY_ERROR_CODES: frozenset[str] = frozenset(
    {
        "safety",
        "recitation",
        "blocklist",
        "prohibited_content",
        "spii",
        "image_safety",
        "image_prohibited_content",
        "image_recitation",
        "content_filter",
        "jailbreak",
    }
)

# Explicit refusal phrases only — never match bare "safety", which appears in
# HTTP 400 config validation messages like "Invalid value at 'safety_settings[0].threshold'".
_SAFETY_REFUSAL_PHRASES: Tuple[str, ...] = (
    "blocked by safety",
    "blocked due to safety",
    "safety filter",
    "safety filters",
    "flagged for safety",
    "content_filter",
    "content filter",
    "prohibited_content",
    "prohibited content",
    "recitation",
)

_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,(.+)$", re.DOTALL)


class _BackgroundPollTimeoutError(TimeoutError):
    """Raised after cancelling a background interaction whose poll deadline expired."""


class InteractionRunResult(NamedTuple):
    """Outcome of executing a single Interactions request with retry handling."""

    text: str
    success: bool
    rate_limited: bool
    elapsed: float
    token_counts: Optional[TokenCounts]


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _sniff_image_mime(data: bytes) -> str:
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    return "image/png"


def _sniff_audio_mime(data: bytes, path_hint: Optional[str], audio_mime_fn: Callable[[str], str]) -> str:
    if path_hint:
        return audio_mime_fn(path_hint)
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "audio/wav"
    if data.startswith(b"fLaC"):
        return "audio/flac"
    if data.startswith(b"OggS"):
        return "audio/ogg"
    if data.startswith((b"ID3", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")):
        return "audio/mp3"
    return "audio/wav"


def is_remote_uri(value: str) -> bool:
    """Return True if *value* is a remote GCS or HTTP(S) URI."""
    return value.startswith(("gs://", "http://", "https://"))


def ensure_interactions_support(client: Any) -> Any:
    """Verify the installed google-genai client exposes ``client.interactions.create``."""
    interactions = getattr(client, "interactions", None)
    if interactions is None or not callable(getattr(interactions, "create", None)):
        raise ImportError("interactions_api=True requires a google-genai version with Interactions API support (google-genai>=2.24.0 or >=3.0.0). Upgrade with: pip install -U google-genai")
    return interactions


def resolve_interactions_store(interactions_store: Optional[bool], background: bool) -> bool:
    """Resolve effective ``store`` setting for Interactions requests.

    Benchmark calls default to ``store=False`` unless ``background=True``
    (which requires server-side storage) or the caller explicitly sets
    ``interactions_store``.
    """
    if background and interactions_store is False:
        raise ValueError("Interactions API background=True requires store=True (cannot combine background=True with interactions_store=False).")
    if interactions_store is not None:
        return bool(interactions_store)
    return bool(background)


def build_interactions_safety_settings(safety_threshold: str) -> list[dict[str, str]]:
    """Map an lmms-eval ``safety_threshold`` string to Interactions wire format."""
    key = (safety_threshold or "BLOCK_NONE").strip().lower()
    threshold = _SAFETY_THRESHOLD_MAP.get(key, key)
    return [{"type": category, "threshold": threshold} for category in _INTERACTIONS_SAFETY_CATEGORIES]


def build_interactions_generation_config(
    gen_kwargs: Mapping[str, Any],
    *,
    thinking_level: Optional[str] = None,
) -> dict[str, Any]:
    """Build an Interactions ``generation_config`` dict matching Gemini defaults."""
    config: dict[str, Any] = {
        "max_output_tokens": gen_kwargs.get("max_new_tokens", 1024),
        "temperature": gen_kwargs.get("temperature", 0),
    }
    if thinking_level:
        config["thinking_level"] = thinking_level
    return config


def video_mime_type(path: str) -> str:
    """Resolve a canonical Interactions video MIME type (normalizing QuickTime)."""
    clean_path = path.split("?", 1)[0]
    ext = os.path.splitext(clean_path)[1].lower()
    mime = _VIDEO_MIME_TYPES.get(ext) or mimetypes.guess_type(clean_path)[0] or "video/mp4"
    if mime.lower() == "video/quicktime":
        return "video/mov"
    return mime


def image_to_interaction_block(
    img: Any,
    *,
    image_to_bytes_fn: Callable[[Image.Image], bytes],
) -> dict[str, Any]:
    """Convert a PIL image, path, URI, data URI, or HF image dict to an Interactions block."""
    if isinstance(img, Image.Image):
        return {"type": "image", "data": _b64(image_to_bytes_fn(img)), "mime_type": "image/png"}
    if isinstance(img, str):
        match = _DATA_URI_RE.match(img)
        if match:
            return {"type": "image", "data": match.group(2), "mime_type": match.group(1)}
        if is_remote_uri(img):
            mime = mimetypes.guess_type(img.split("?", 1)[0])[0] or "image/png"
            return {"type": "image", "uri": img, "mime_type": mime}
        with Image.open(img) as opened:
            raw = image_to_bytes_fn(opened.convert("RGB"))
        return {"type": "image", "data": _b64(raw), "mime_type": "image/png"}
    if isinstance(img, Mapping):
        raw_bytes = img.get("bytes")
        if raw_bytes is not None:
            return {"type": "image", "data": _b64(raw_bytes), "mime_type": _sniff_image_mime(raw_bytes)}
        path = img.get("path") or img.get("url")
        if isinstance(path, str):
            return image_to_interaction_block(path, image_to_bytes_fn=image_to_bytes_fn)
    raise ValueError(f"Unsupported image input for Gemini Interactions API: {type(img).__name__}")


def audio_to_interaction_block(
    audio: Any,
    *,
    audio_mime_fn: Callable[[str], str],
) -> dict[str, Any]:
    """Convert an audio path, URI, data URI, or HF audio dict to an Interactions block."""
    if isinstance(audio, str):
        match = _DATA_URI_RE.match(audio)
        if match:
            return {"type": "audio", "data": match.group(2), "mime_type": match.group(1)}
        if is_remote_uri(audio):
            return {"type": "audio", "uri": audio, "mime_type": audio_mime_fn(audio)}
        with open(audio, "rb") as f:
            raw = f.read()
        return {"type": "audio", "data": _b64(raw), "mime_type": audio_mime_fn(audio)}
    if isinstance(audio, Mapping):
        if "array" in audio and "sampling_rate" in audio:
            import soundfile as sf

            buf = io.BytesIO()
            sf.write(buf, audio["array"], audio["sampling_rate"], format="WAV")
            return {"type": "audio", "data": _b64(buf.getvalue()), "mime_type": "audio/wav"}
        raw_bytes = audio.get("bytes")
        path_hint = audio.get("path") if isinstance(audio.get("path"), str) else None
        if raw_bytes is not None:
            return {
                "type": "audio",
                "data": _b64(raw_bytes),
                "mime_type": _sniff_audio_mime(raw_bytes, path_hint, audio_mime_fn),
            }
        path = path_hint or (audio.get("url") if isinstance(audio.get("url"), str) else None)
        if isinstance(path, str):
            return audio_to_interaction_block(path, audio_mime_fn=audio_mime_fn)
    raise ValueError(f"Unsupported audio input for Gemini Interactions API: {type(audio).__name__}")


def video_to_interaction_block(
    video: Any,
    *,
    vertexai: bool,
    upload_fn: Callable[[str], Any],
    start_time: Any = None,
    end_time: Any = None,
    inline_max_bytes: int = INLINE_MEDIA_MAX_BYTES,
) -> dict[str, Any]:
    """Convert a video path/URI/dict to an Interactions video block.

    Sends local videos inline when within *inline_max_bytes* (avoiding
    ``client.files.upload()``, which fails on Vertex AI). Larger local videos
    fall back to the Files API on Gemini Developer API and raise an actionable
    error on Vertex AI (which requires ``gs://`` URIs). Clip offsets raise
    explicitly rather than being silently dropped.
    """
    video_path = video
    if isinstance(video, Mapping):
        if start_time is None:
            start_time = video.get("video_start", video.get("start_time"))
        if end_time is None:
            end_time = video.get("video_end", video.get("end_time"))
        video_path = video.get("path") or video.get("url") or video.get("video")

    if not isinstance(video_path, str) or not video_path:
        raise ValueError(f"Unsupported video input for Gemini Interactions API: {type(video).__name__}")

    if start_time is not None or end_time is not None:
        raise ValueError("Gemini Interactions API does not support video clip offsets (start_time/end_time). Use interactions_api=False for tasks that pass clipped video intervals.")

    mime = video_mime_type(video_path)
    if is_remote_uri(video_path):
        return {"type": "video", "uri": video_path, "mime_type": mime}

    file_size = os.path.getsize(video_path)
    if file_size <= inline_max_bytes:
        with open(video_path, "rb") as f:
            raw = f.read()
        return {"type": "video", "data": _b64(raw), "mime_type": mime}

    if vertexai:
        raise ValueError(
            f"Local video '{video_path}' ({file_size} bytes) exceeds the {inline_max_bytes}-byte "
            "inline payload limit for Vertex AI Interactions API, and Vertex AI does not support "
            "client.files.upload(). Stage the video in Cloud Storage as a gs:// URI or use interactions_api=False."
        )

    uploaded = upload_fn(video_path)
    uploaded_mime = getattr(uploaded, "mime_type", None) or mime
    if isinstance(uploaded_mime, str) and uploaded_mime.lower() == "video/quicktime":
        uploaded_mime = "video/mov"
    return {"type": "video", "uri": uploaded.uri, "mime_type": uploaded_mime}


def simple_visual_to_interaction_block(
    visual: Any,
    *,
    vertexai: bool,
    upload_fn: Callable[[str], Any],
    image_to_bytes_fn: Callable[[Image.Image], bytes],
    audio_mime_fn: Callable[[str], str],
    is_video_fn: Callable[[str], bool],
    is_audio_fn: Callable[[str], bool],
    inline_max_bytes: int = INLINE_MEDIA_MAX_BYTES,
) -> dict[str, Any]:
    """Convert one ``simple/gemini.py`` visual item to an Interactions block."""
    if isinstance(visual, Image.Image):
        return image_to_interaction_block(visual, image_to_bytes_fn=image_to_bytes_fn)
    if isinstance(visual, str):
        if is_video_fn(visual):
            return video_to_interaction_block(
                visual,
                vertexai=vertexai,
                upload_fn=upload_fn,
                inline_max_bytes=inline_max_bytes,
            )
        if is_audio_fn(visual):
            return audio_to_interaction_block(visual, audio_mime_fn=audio_mime_fn)
        return image_to_interaction_block(visual, image_to_bytes_fn=image_to_bytes_fn)
    if isinstance(visual, Mapping):
        path = visual.get("path") or visual.get("url") or visual.get("video")
        if isinstance(path, str) and is_video_fn(path):
            return video_to_interaction_block(
                visual,
                vertexai=vertexai,
                upload_fn=upload_fn,
                inline_max_bytes=inline_max_bytes,
            )
        if "sampling_rate" in visual and "array" in visual:
            return audio_to_interaction_block(visual, audio_mime_fn=audio_mime_fn)
        if isinstance(path, str) and is_audio_fn(path):
            return audio_to_interaction_block(visual, audio_mime_fn=audio_mime_fn)
        if "bytes" in visual or isinstance(path, str):
            return image_to_interaction_block(visual, image_to_bytes_fn=image_to_bytes_fn)
    raise ValueError(f"Unsupported visual input for Gemini Interactions API: {type(visual).__name__}")


def simple_inputs_to_interaction_input(
    context: str,
    visuals: list,
    *,
    interleave: bool,
    vertexai: bool,
    upload_fn: Callable[[str], Any],
    image_to_bytes_fn: Callable[[Image.Image], bytes],
    audio_mime_fn: Callable[[str], str],
    is_video_fn: Callable[[str], bool],
    is_audio_fn: Callable[[str], bool],
    inline_max_bytes: int = INLINE_MEDIA_MAX_BYTES,
) -> list[dict[str, Any]]:
    """Build Interactions content blocks from simple ``(context, visuals)``."""
    blocks: list[dict[str, Any]] = []
    if interleave:
        split_parts = re.split(r"<media_(\d+)>", context)
        for idx_pos, part in enumerate(split_parts):
            if idx_pos % 2 == 0:
                if part:
                    blocks.append({"type": "text", "text": part})
            else:
                vis_idx = int(part)
                if vis_idx < len(visuals):
                    blocks.append(
                        simple_visual_to_interaction_block(
                            visuals[vis_idx],
                            vertexai=vertexai,
                            upload_fn=upload_fn,
                            image_to_bytes_fn=image_to_bytes_fn,
                            audio_mime_fn=audio_mime_fn,
                            is_video_fn=is_video_fn,
                            is_audio_fn=is_audio_fn,
                            inline_max_bytes=inline_max_bytes,
                        )
                    )
        return blocks

    if context:
        blocks.append({"type": "text", "text": context})
    for visual in visuals:
        blocks.append(
            simple_visual_to_interaction_block(
                visual,
                vertexai=vertexai,
                upload_fn=upload_fn,
                image_to_bytes_fn=image_to_bytes_fn,
                audio_mime_fn=audio_mime_fn,
                is_video_fn=is_video_fn,
                is_audio_fn=is_audio_fn,
                inline_max_bytes=inline_max_bytes,
            )
        )
    return blocks


def chat_messages_to_interaction_steps(
    chat_messages: Any,
    *,
    vertexai: bool,
    upload_fn: Callable[[str], Any],
    image_to_bytes_fn: Callable[[Image.Image], bytes],
    audio_mime_fn: Callable[[str], str],
    inline_max_bytes: int = INLINE_MEDIA_MAX_BYTES,
) -> Tuple[list[dict[str, Any]], Optional[str]]:
    """Convert ``ChatMessages`` into Interactions ``steps`` plus optional ``system_instruction``."""
    steps: list[dict[str, Any]] = []
    system_texts: list[str] = []

    for message in chat_messages.messages:
        blocks: list[dict[str, Any]] = []
        for content in message.content:
            if content.type == "text":
                blocks.append({"type": "text", "text": content.text})
            elif content.type == "image":
                blocks.append(image_to_interaction_block(content.url, image_to_bytes_fn=image_to_bytes_fn))
            elif content.type == "video":
                blocks.append(
                    video_to_interaction_block(
                        content.url,
                        vertexai=vertexai,
                        upload_fn=upload_fn,
                        start_time=content.start_time,
                        end_time=content.end_time,
                        inline_max_bytes=inline_max_bytes,
                    )
                )
            elif content.type == "audio":
                blocks.append(audio_to_interaction_block(content.url, audio_mime_fn=audio_mime_fn))

        if message.role == "system":
            for blk in blocks:
                if blk.get("type") == "text" and blk.get("text"):
                    system_texts.append(blk["text"])
            continue

        if blocks:
            step_type = "model_output" if message.role == "assistant" else "user_input"
            steps.append({"type": step_type, "content": blocks})

    system_instruction = "\n".join(system_texts) if system_texts else None
    return steps, system_instruction


def _is_timeout_exception(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    name = type(exc).__name__.lower()
    return "timeout" in name


def execute_interaction(
    client: Any,
    *,
    model: str,
    input_payload: Any,
    generation_config: dict[str, Any],
    safety_settings: list[dict[str, str]],
    store: bool,
    background: bool = False,
    service_tier: Optional[str] = None,
    system_instruction: Optional[str] = None,
    timeout: Optional[float] = None,
) -> Any:
    """Call ``client.interactions.create`` and poll if ``background=True``.

    Transient poll failures on ``interactions.get()`` are retried in-place
    against the existing ``interaction_id`` rather than re-submitting a new
    background job. On poll deadline expiry, best-effort cancellation is sent
    before raising ``TimeoutError``.
    """
    interactions = ensure_interactions_support(client)
    kwargs: dict[str, Any] = {
        "model": model,
        "input": input_payload,
        "store": store,
        "generation_config": generation_config,
        "safety_settings": safety_settings,
    }
    if system_instruction:
        kwargs["system_instruction"] = system_instruction
    if service_tier:
        kwargs["service_tier"] = service_tier
    if background:
        kwargs["background"] = True
    if timeout is not None:
        kwargs["timeout"] = float(timeout)

    deadline = (time.monotonic() + float(timeout)) if (background and timeout is not None) else None
    interaction = interactions.create(**kwargs)
    if not background:
        return interaction

    status = str(_get_field(interaction, "status") or "").strip().lower()
    interaction_id = _get_field(interaction, "id")
    poll_idx = 0
    consecutive_poll_errors = 0
    while status in _NON_TERMINAL_STATUSES and isinstance(interaction_id, str) and interaction_id:
        delay = _POLL_SCHEDULE_SECONDS[min(poll_idx, len(_POLL_SCHEDULE_SECONDS) - 1)]
        poll_idx += 1
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _cancel_best_effort(interactions, interaction_id)
                raise _BackgroundPollTimeoutError(f"Background interaction '{interaction_id}' timed out after {timeout}s.")
            delay = min(delay, remaining)
        time.sleep(delay)
        get_kwargs: dict[str, Any] = {}
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _cancel_best_effort(interactions, interaction_id)
                raise _BackgroundPollTimeoutError(f"Background interaction '{interaction_id}' timed out after {timeout}s.")
            get_kwargs["timeout"] = remaining
        try:
            interaction = interactions.get(interaction_id, **get_kwargs)
            consecutive_poll_errors = 0
            status = str(_get_field(interaction, "status") or "").strip().lower()
        except Exception as exc:
            if is_non_retryable_interactions_error(exc):
                raise
            if deadline is not None and (_is_timeout_exception(exc) or time.monotonic() >= deadline):
                _cancel_best_effort(interactions, interaction_id)
                raise _BackgroundPollTimeoutError(f"Background interaction '{interaction_id}' timed out after {timeout}s.") from exc
            consecutive_poll_errors += 1
            if consecutive_poll_errors > _MAX_CONSECUTIVE_POLL_ERRORS:
                raise
            eval_logger.info(f"Background poll error for interaction {interaction_id} ({consecutive_poll_errors}/{_MAX_CONSECUTIVE_POLL_ERRORS}): {exc}")

    return interaction


def _cancel_best_effort(interactions: Any, interaction_id: str) -> None:
    cancel_fn = getattr(interactions, "cancel", None)
    if callable(cancel_fn):
        try:
            cancel_fn(interaction_id)
        except Exception as exc:
            eval_logger.debug(f"Failed to cancel timed-out background interaction {interaction_id}: {exc}")


def extract_interaction_usage(interaction: Any) -> Optional[TokenCounts]:
    """Extract ``TokenCounts`` from ``interaction.usage``."""
    usage = _get_field(interaction, "usage")
    if usage is None:
        return None
    input_tokens = int(_get_field(usage, "total_input_tokens", 0) or 0)
    output_tokens = int(_get_field(usage, "total_output_tokens", 0) or 0)
    reasoning_tokens = int(_get_field(usage, "total_thought_tokens", 0) or 0)
    return TokenCounts(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
    )


def _is_safety_code_or_msg(code: Optional[str], message: Optional[str]) -> bool:
    norm_code = (code or "").strip().lower()
    if norm_code in _SAFETY_ERROR_CODES:
        return True
    lowered = (message or "").lower()
    return any(phrase in lowered for phrase in _SAFETY_REFUSAL_PHRASES)


def _collect_interaction_errors(interaction: Any) -> list[Tuple[Optional[str], Optional[str]]]:
    entries: list[Tuple[Optional[str], Optional[str]]] = []
    raw_errors = _get_field(interaction, "errors")
    if isinstance(raw_errors, list):
        for err in raw_errors:
            code = _get_field(err, "code")
            msg = _get_field(err, "message")
            if code is not None or msg is not None:
                entries.append((str(code) if code is not None else None, str(msg) if msg is not None else None))

    steps = _get_field(interaction, "steps")
    if isinstance(steps, list):
        for step in steps:
            if _get_field(step, "type") == "model_output":
                step_err = _get_field(step, "error")
                if step_err is not None:
                    code = _get_field(step_err, "code")
                    msg = _get_field(step_err, "message")
                    if code is not None or msg is not None:
                        entries.append((str(code) if code is not None else None, str(msg) if msg is not None else None))
    return entries


def extract_interaction_text(interaction: Any) -> str:
    """Extract concatenated assistant text or safety tag from an ``Interaction``.

    Concatenates text chunks across ``model_output`` steps directly without
    inserting spurious newlines across stateless continuation hops. Raises
    ``RuntimeError`` on non-safety ``failed``/``cancelled`` interactions so the
    caller's retry loop can handle transient errors.
    """
    status = str(_get_field(interaction, "status") or "").strip().lower()
    errors = _collect_interaction_errors(interaction)
    safety_details = [c or m for c, m in errors if _is_safety_code_or_msg(c, m) and (c or m)]

    if status in ("failed", "cancelled") and not safety_details:
        detail = "; ".join(f"{c}: {m}" if c and m else (m or c or "") for c, m in errors if c or m) or f"status={status}"
        raise RuntimeError(f"Gemini interaction {status}: {detail}")

    chunks: list[str] = []
    steps = _get_field(interaction, "steps")
    if isinstance(steps, list):
        for step in steps:
            if _get_field(step, "type") == "model_output":
                content_items = _get_field(step, "content")
                if isinstance(content_items, list):
                    for item in content_items:
                        if _get_field(item, "type") == "text":
                            text = _get_field(item, "text")
                            if isinstance(text, str) and text:
                                chunks.append(text)

    if not chunks:
        outputs = _get_field(interaction, "outputs")
        if isinstance(outputs, list):
            for item in outputs:
                if _get_field(item, "type") == "text":
                    text = _get_field(item, "text")
                    if isinstance(text, str) and text:
                        chunks.append(text)

    if chunks:
        return "".join(chunks)

    output_text = _get_field(interaction, "output_text")
    if isinstance(output_text, str) and output_text:
        return output_text

    if safety_details:
        return f"[SAFETY_BLOCKED:{','.join(safety_details)}]"

    return ""


def is_interactions_rate_limit_error(exc: BaseException) -> bool:
    """Return True if *exc* represents an Interactions API 429 / quota error."""
    if getattr(exc, "status_code", None) == 429:
        return True
    return is_rate_limit_error(str(exc))


def extract_interactions_safety_block_from_exception(exc: BaseException) -> Optional[str]:
    """Return a ``[SAFETY_BLOCKED:...]`` tag if *exc* is a safety refusal error."""
    status_code = getattr(exc, "status_code", None)
    body = getattr(exc, "body", None)
    code: Optional[str] = None
    message: Optional[str] = str(exc)
    if isinstance(body, Mapping):
        err_obj = body.get("error") if isinstance(body.get("error"), Mapping) else body
        raw_code = err_obj.get("code")
        raw_msg = err_obj.get("message")
        if raw_code is not None:
            code = str(raw_code)
        if raw_msg is not None:
            message = str(raw_msg)
    if status_code == 400 and _is_safety_code_or_msg(code, message):
        detail = code if (code and code.strip().lower() in _SAFETY_ERROR_CODES) else (message[:100] if message else "safety")
        return f"[SAFETY_BLOCKED:{detail}]"
    return None


def is_non_retryable_interactions_error(exc: BaseException) -> bool:
    """Return True for client/configuration/poll-timeout errors that should not retry."""
    if isinstance(exc, (ValueError, ImportError, _BackgroundPollTimeoutError)):
        return True
    status_code = getattr(exc, "status_code", None)
    return isinstance(status_code, int) and status_code in (400, 401, 403, 404)


def run_interaction_with_retries(
    client: Any,
    *,
    model: str,
    input_payload: Any,
    generation_config: dict[str, Any],
    safety_threshold: str,
    store: bool,
    background: bool,
    service_tier: Optional[str],
    timeout: Optional[float],
    task_name: str,
    max_retries: int,
    retry_backoff_s: float,
    system_instruction: Optional[str] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> InteractionRunResult:
    """Execute one Interactions call with retry, usage logging, and error classification."""
    started_at = time.time()
    rate_limited = False
    last_error_msg = "unknown error"
    non_retryable = False
    attempts = max(1, int(max_retries))
    safety_settings = build_interactions_safety_settings(safety_threshold)

    for attempt in range(attempts):
        try:
            interaction = execute_interaction(
                client,
                model=model,
                input_payload=input_payload,
                generation_config=generation_config,
                safety_settings=safety_settings,
                store=store,
                background=background,
                service_tier=service_tier,
                system_instruction=system_instruction,
                timeout=timeout,
            )
            token_counts = extract_interaction_usage(interaction)
            if token_counts is not None:
                log_usage(
                    model_name=model,
                    task_name=task_name,
                    input_tokens=token_counts.input_tokens,
                    output_tokens=token_counts.output_tokens,
                    reasoning_tokens=token_counts.reasoning_tokens,
                    source="model",
                )
            response_text = extract_interaction_text(interaction)
            return InteractionRunResult(
                text=response_text,
                success=True,
                rate_limited=rate_limited,
                elapsed=time.time() - started_at,
                token_counts=token_counts,
            )
        except Exception as exc:
            error_msg = str(exc)
            last_error_msg = error_msg
            safety_tag = extract_interactions_safety_block_from_exception(exc)
            if safety_tag is not None:
                return InteractionRunResult(
                    text=safety_tag,
                    success=True,
                    rate_limited=False,
                    elapsed=time.time() - started_at,
                    token_counts=None,
                )
            if is_non_retryable_interactions_error(exc):
                non_retryable = True
                eval_logger.error(f"Non-retryable Gemini Interactions error: {error_msg}")
                break
            rate_limited = rate_limited or is_interactions_rate_limit_error(exc)
            eval_logger.info(f"Attempt {attempt + 1}/{attempts} failed: {error_msg}")
            if attempt < attempts - 1:
                sleep_fn(retry_backoff_s * (attempt + 1))
            else:
                eval_logger.error(f"All {attempts} attempts failed. Last error: {error_msg}")

    error_preview = last_error_msg.replace("\n", " ")[:200]
    prefix = f"{REQUEST_FAILED_PREFIX}]" if non_retryable else f"{REQUEST_FAILED_PREFIX} after {attempts} retries]"
    return InteractionRunResult(
        text=f"{prefix} {error_preview}",
        success=False,
        rate_limited=rate_limited,
        elapsed=time.time() - started_at,
        token_counts=None,
    )
