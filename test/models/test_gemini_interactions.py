import base64
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from lmms_eval.api.instance import REQUEST_FAILED_PREFIX
from lmms_eval.models.chat import gemini as chat_gemini_module
from lmms_eval.models.model_utils.gemini_interactions import (
    audio_to_interaction_block,
    build_interactions_generation_config,
    build_interactions_safety_settings,
    chat_messages_to_interaction_steps,
    ensure_interactions_support,
    execute_interaction,
    extract_interaction_text,
    extract_interaction_usage,
    extract_interactions_safety_block_from_exception,
    image_to_interaction_block,
    is_interactions_rate_limit_error,
    resolve_interactions_store,
    run_interaction_with_retries,
    simple_inputs_to_interaction_input,
    video_to_interaction_block,
)
from lmms_eval.models.model_utils.usage_metrics import (
    get_running_totals,
    reset_usage_metrics,
)
from lmms_eval.models.simple import gemini as simple_gemini_module
from lmms_eval.protocol import ChatMessages


class _FakeStatusError(Exception):
    def __init__(self, message: str, *, status_code: int, body=None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


def _make_fake_accelerator():
    return SimpleNamespace(
        num_processes=1,
        local_process_index=0,
        is_local_main_process=True,
        device="cpu",
    )


def _make_interaction(
    *,
    status: str = "completed",
    text: str = "answer",
    steps=None,
    usage=None,
    errors=None,
    interaction_id: str | None = None,
):
    if steps is None and text:
        steps = [{"type": "model_output", "content": [{"type": "text", "text": text}]}]
    return SimpleNamespace(
        id=interaction_id,
        status=status,
        steps=steps,
        output_text=text,
        usage=usage,
        errors=errors,
    )


def _build_model(cls, fake_client, **kwargs):
    fake_genai = SimpleNamespace(Client=MagicMock(return_value=fake_client))
    fake_types = SimpleNamespace(
        SafetySetting=lambda **kw: SimpleNamespace(**kw),
        ThinkingConfig=lambda **kw: SimpleNamespace(**kw),
        GenerateContentConfig=lambda **kw: SimpleNamespace(**kw),
        Content=lambda **kw: SimpleNamespace(**kw),
        Part=SimpleNamespace(
            from_text=lambda **kw: SimpleNamespace(**kw),
            from_bytes=lambda **kw: SimpleNamespace(**kw),
            from_uri=lambda **kw: SimpleNamespace(**kw),
        ),
    )
    with (
        patch.object(simple_gemini_module, "genai", fake_genai),
        patch.object(simple_gemini_module, "types", fake_types),
        patch.object(chat_gemini_module, "types", fake_types),
        patch.object(simple_gemini_module, "Accelerator", return_value=_make_fake_accelerator()),
    ):
        return cls(api_key="test-key", **kwargs)


def test_init_validation_and_store_resolution():
    assert resolve_interactions_store(None, False) is False
    assert resolve_interactions_store(None, True) is True
    assert resolve_interactions_store(True, False) is True
    assert resolve_interactions_store(False, False) is False
    with pytest.raises(ValueError, match="background=True requires store=True"):
        resolve_interactions_store(False, True)

    fake_client_with = SimpleNamespace(interactions=SimpleNamespace(create=MagicMock()), files=SimpleNamespace(delete=MagicMock()))
    fake_client_old = SimpleNamespace(models=SimpleNamespace(generate_content=MagicMock()))

    # Interactions-only args rejected when interactions_api=False.
    with pytest.raises(ValueError, match="requires interactions_api=True"):
        _build_model(simple_gemini_module.Gemini, fake_client_with, service_tier="flex")
    with pytest.raises(ValueError, match="requires interactions_api=True"):
        _build_model(simple_gemini_module.Gemini, fake_client_with, background=True)
    with pytest.raises(ValueError, match="requires interactions_api=True"):
        _build_model(simple_gemini_module.Gemini, fake_client_with, thinking_level="low")

    # thinking_budget rejected with interactions_api=True.
    with pytest.raises(ValueError, match="thinking_budget is not supported with interactions_api=True"):
        _build_model(simple_gemini_module.Gemini, fake_client_with, interactions_api=True, thinking_budget=512)

    # Older google-genai without client.interactions raises actionable ImportError.
    with pytest.raises(ImportError, match="Interactions API support"):
        ensure_interactions_support(fake_client_old)
    with pytest.raises(ImportError, match="Interactions API support"):
        _build_model(simple_gemini_module.Gemini, fake_client_old, interactions_api=True)


def test_safety_and_generation_config_mapping():
    settings = build_interactions_safety_settings("BLOCK_NONE")
    assert len(settings) == 4
    assert all(entry["threshold"] == "off" for entry in settings)
    assert [entry["type"] for entry in settings] == [
        "harassment",
        "hate_speech",
        "sexually_explicit",
        "dangerous_content",
    ]
    assert build_interactions_safety_settings("BLOCK_ONLY_HIGH")[0]["threshold"] == "block_only_high"

    cfg = build_interactions_generation_config({"max_new_tokens": 64, "temperature": 0.2}, thinking_level="minimal")
    assert cfg == {"max_output_tokens": 64, "temperature": 0.2, "thinking_level": "minimal"}


def test_video_routing_inline_upload_vertex_and_clips(tmp_path):
    small_video = tmp_path / "clip.mov"
    small_video.write_bytes(b"0" * 64)
    big_video = tmp_path / "large.mp4"
    big_video.write_bytes(b"1" * 256)

    upload_fn = MagicMock(return_value=SimpleNamespace(uri="https://files/abc", mime_type="video/mp4"))

    # Small local video is sent inline even on Vertex AI (no files.upload()), with QuickTime MIME normalized.
    blk_small = video_to_interaction_block(
        str(small_video),
        vertexai=True,
        upload_fn=upload_fn,
        inline_max_bytes=128,
    )
    assert blk_small["type"] == "video"
    assert blk_small["mime_type"] == "video/mov"
    assert base64.b64decode(blk_small["data"]) == b"0" * 64
    upload_fn.assert_not_called()

    # Large local video on Developer API falls back to Files API upload.
    blk_big_dev = video_to_interaction_block(
        str(big_video),
        vertexai=False,
        upload_fn=upload_fn,
        inline_max_bytes=128,
    )
    assert blk_big_dev == {"type": "video", "uri": "https://files/abc", "mime_type": "video/mp4"}
    upload_fn.assert_called_once_with(str(big_video))

    # Large local video on Vertex AI raises actionable error.
    with pytest.raises(ValueError, match="gs:// URI"):
        video_to_interaction_block(str(big_video), vertexai=True, upload_fn=upload_fn, inline_max_bytes=128)

    # GCS URI passes through directly on Vertex AI.
    blk_gcs = video_to_interaction_block("gs://bucket/video.mp4", vertexai=True, upload_fn=upload_fn)
    assert blk_gcs == {"type": "video", "uri": "gs://bucket/video.mp4", "mime_type": "video/mp4"}

    # Clip offsets fail explicitly instead of silently evaluating the wrong segment.
    with pytest.raises(ValueError, match="clip offsets"):
        video_to_interaction_block(
            {"path": str(small_video), "start_time": 1.0, "end_time": 5.0},
            vertexai=False,
            upload_fn=upload_fn,
        )


def test_simple_and_chat_payload_conversion(tmp_path):
    img = Image.new("RGB", (2, 2), color=(255, 0, 0))
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
    upload_fn = MagicMock()

    interleaved = simple_inputs_to_interaction_input(
        "Look <media_0> and listen <media_1>.",
        [img, str(audio_path)],
        interleave=True,
        vertexai=False,
        upload_fn=upload_fn,
        image_to_bytes_fn=simple_gemini_module._image_to_bytes,
        audio_mime_fn=simple_gemini_module._audio_mime_type,
        is_video_fn=simple_gemini_module._is_video_path,
        is_audio_fn=simple_gemini_module._is_audio_path,
    )
    assert [b["type"] for b in interleaved] == ["text", "image", "text", "audio", "text"]
    assert interleaved[1]["mime_type"] == "image/png"
    assert interleaved[3]["mime_type"] == "audio/wav"

    chat = ChatMessages(
        messages=[
            {"role": "system", "content": [{"type": "text", "text": "Be brief."}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What color?"},
                    {"type": "image", "url": img},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "Red."}]},
            {"role": "user", "content": [{"type": "text", "text": "Confirm."}]},
        ]
    )
    steps, system_instruction = chat_messages_to_interaction_steps(
        chat,
        vertexai=False,
        upload_fn=upload_fn,
        image_to_bytes_fn=simple_gemini_module._image_to_bytes,
        audio_mime_fn=simple_gemini_module._audio_mime_type,
    )
    assert system_instruction == "Be brief."
    assert [s["type"] for s in steps] == ["user_input", "model_output", "user_input"]
    assert [b["type"] for b in steps[0]["content"]] == ["text", "image"]


def test_extract_interaction_text_merges_multi_hop_and_handles_errors():
    # Multi-hop stateless text steps merge cleanly without spurious newlines.
    merged = _make_interaction(
        steps=[
            {"type": "thought", "signature": "sig"},
            {"type": "model_output", "content": [{"type": "text", "text": "1,2,3,1"}]},
            {"type": "model_output", "content": [{"type": "text", "text": "0,11"}]},
        ],
        text="",
    )
    assert extract_interaction_text(merged) == "1,2,3,10,11"

    # Safety-blocked failed interaction returns [SAFETY_BLOCKED:...].
    blocked = _make_interaction(
        status="failed",
        steps=[],
        text="",
        errors=[{"code": "safety", "message": "blocked"}],
    )
    assert extract_interaction_text(blocked) == "[SAFETY_BLOCKED:safety]"

    # Non-safety failed interaction raises so retries run (even if partial steps exist).
    failed = _make_interaction(
        status="failed",
        steps=[{"type": "model_output", "content": [{"type": "text", "text": "partial"}]}],
        text="partial",
        errors=[{"code": "internal", "message": "backend crash"}],
    )
    with pytest.raises(RuntimeError, match="backend crash"):
        extract_interaction_text(failed)

    # Usage extraction maps total_input/output/thought tokens.
    counts = extract_interaction_usage(
        _make_interaction(
            usage=SimpleNamespace(
                total_input_tokens=42,
                total_output_tokens=11,
                total_thought_tokens=7,
            )
        )
    )
    assert counts is not None
    assert (counts.input_tokens, counts.output_tokens, counts.reasoning_tokens) == (42, 11, 7)


def test_background_polling_and_timeout_cancel():
    in_progress = _make_interaction(status="in_progress", text="", interaction_id="int_bg_1")
    completed = _make_interaction(status="completed", text="done", interaction_id="int_bg_1")
    fake_interactions = SimpleNamespace(
        create=MagicMock(return_value=in_progress),
        get=MagicMock(side_effect=[in_progress, completed]),
        cancel=MagicMock(),
    )
    fake_client = SimpleNamespace(interactions=fake_interactions)

    with patch("lmms_eval.models.model_utils.gemini_interactions.time.sleep"):
        result = execute_interaction(
            fake_client,
            model="gemini-3.5-flash",
            input_payload=[{"type": "text", "text": "hi"}],
            generation_config={"max_output_tokens": 32, "temperature": 0},
            safety_settings=build_interactions_safety_settings("BLOCK_NONE"),
            store=True,
            background=True,
            service_tier="flex",
            timeout=30,
        )
    assert result.status == "completed"
    assert fake_interactions.create.call_args.kwargs["background"] is True
    assert fake_interactions.create.call_args.kwargs["store"] is True
    assert fake_interactions.create.call_args.kwargs["service_tier"] == "flex"
    assert fake_interactions.get.call_count == 2
    fake_interactions.cancel.assert_not_called()

    # Timeout triggers best-effort cancel.
    fake_interactions_to = SimpleNamespace(
        create=MagicMock(return_value=in_progress),
        get=MagicMock(return_value=in_progress),
        cancel=MagicMock(),
    )
    with (
        patch("lmms_eval.models.model_utils.gemini_interactions.time.sleep"),
        patch("lmms_eval.models.model_utils.gemini_interactions.time.monotonic", side_effect=[0.0, 2.0]),
        pytest.raises(TimeoutError, match="timed out"),
    ):
        execute_interaction(
            SimpleNamespace(interactions=fake_interactions_to),
            model="gemini-3.5-flash",
            input_payload=[{"type": "text", "text": "hi"}],
            generation_config={"max_output_tokens": 32, "temperature": 0},
            safety_settings=build_interactions_safety_settings("BLOCK_NONE"),
            store=True,
            background=True,
            timeout=1,
        )
    fake_interactions_to.cancel.assert_called_once_with("int_bg_1")


def test_simple_gemini_generate_until_interactions_and_default_non_regression():
    reset_usage_metrics()
    usage = SimpleNamespace(total_input_tokens=50, total_output_tokens=5, total_thought_tokens=3)
    inter_resp = _make_interaction(text="B", usage=usage)
    gc_resp = SimpleNamespace(
        text="A",
        usage_metadata=SimpleNamespace(prompt_token_count=20, candidates_token_count=2, thoughts_token_count=0),
    )

    # 1. Opt-in interactions_api=True routes through client.interactions.create with store=False.
    fake_client = SimpleNamespace(
        interactions=SimpleNamespace(create=MagicMock(return_value=inter_resp)),
        models=SimpleNamespace(generate_content=MagicMock(return_value=gc_resp)),
        files=SimpleNamespace(delete=MagicMock()),
    )
    model = _build_model(
        simple_gemini_module.Gemini,
        fake_client,
        model_version="gemini-4-helium",
        interactions_api=True,
        service_tier="flex",
        thinking_level="minimal",
        num_concurrent=1,
    )
    img = Image.new("RGB", (4, 4), color=(0, 128, 255))
    model.task_dict = {"ai2d": {"test": {0: {"image": img}}}}
    req = SimpleNamespace(args=("Pick the letter.", {"max_new_tokens": 16, "temperature": 0}, lambda d: [d["image"]], 0, "ai2d", "test"))

    results = model.generate_until([req])
    assert len(results) == 1
    assert results[0].text == "B"
    assert results[0].token_counts is not None
    assert (results[0].token_counts.input_tokens, results[0].token_counts.output_tokens, results[0].token_counts.reasoning_tokens) == (50, 5, 3)
    fake_client.models.generate_content.assert_not_called()
    call_kwargs = fake_client.interactions.create.call_args.kwargs
    assert call_kwargs["store"] is False
    assert call_kwargs["service_tier"] == "flex"
    assert call_kwargs["generation_config"] == {"max_output_tokens": 16, "temperature": 0, "thinking_level": "minimal"}
    assert [b["type"] for b in call_kwargs["input"]] == ["text", "image"]
    totals = get_running_totals()
    assert totals["input_tokens"] == 50 and totals["output_tokens"] == 5 and totals["reasoning_tokens"] == 3

    # 2. Default interactions_api=False stays on models.generate_content.
    fake_client_default = SimpleNamespace(
        interactions=SimpleNamespace(create=MagicMock()),
        models=SimpleNamespace(generate_content=MagicMock(return_value=gc_resp)),
        files=SimpleNamespace(delete=MagicMock()),
    )
    default_model = _build_model(simple_gemini_module.Gemini, fake_client_default, num_concurrent=1)
    default_model.task_dict = {"ai2d": {"test": {0: {}}}}
    req_text = SimpleNamespace(args=("Hi", {"max_new_tokens": 16}, lambda d: None, 0, "ai2d", "test"))
    with patch.object(simple_gemini_module, "types", SimpleNamespace(SafetySetting=lambda **kw: kw, GenerateContentConfig=lambda **kw: kw)):
        default_results = default_model.generate_until([req_text])
    assert default_results[0].text == "A"
    fake_client_default.models.generate_content.assert_called_once()
    fake_client_default.interactions.create.assert_not_called()


def test_chat_gemini_interactions_retries_429_and_fails_fast_on_400():
    reset_usage_metrics()
    rate_err = _FakeStatusError("rate limited", status_code=429)
    assert is_interactions_rate_limit_error(rate_err) is True

    safety_err = _FakeStatusError("blocked", status_code=400, body={"error": {"code": "safety", "message": "safety block"}})
    assert extract_interactions_safety_block_from_exception(safety_err) == "[SAFETY_BLOCKED:safety]"

    ok_resp = _make_interaction(
        text="Yes",
        usage=SimpleNamespace(total_input_tokens=30, total_output_tokens=1, total_thought_tokens=2),
    )
    bad_req = _FakeStatusError("bad parameter", status_code=400, body={"error": {"code": "invalid_request", "message": "bad parameter"}})

    fake_client = SimpleNamespace(
        interactions=SimpleNamespace(create=MagicMock(side_effect=[rate_err, ok_resp, bad_req])),
        models=SimpleNamespace(generate_content=MagicMock()),
        files=SimpleNamespace(delete=MagicMock()),
    )
    model = _build_model(
        chat_gemini_module.Gemini,
        fake_client,
        model_version="gemini-4-helium",
        interactions_api=True,
        max_retries=3,
        retry_backoff_s=0.0,
        num_concurrent=1,
    )
    model.task_dict = {"mme": {"test": {0: {}, 1: {}}}}

    def _doc_to_messages(_doc):
        return [
            {"role": "system", "content": [{"type": "text", "text": "Answer Yes or No."}]},
            {"role": "user", "content": [{"type": "text", "text": "Is the sky blue?"}]},
        ]

    req0 = SimpleNamespace(args=("", _doc_to_messages, {"max_new_tokens": 16, "temperature": 0}, 0, "mme", "test"))
    req1 = SimpleNamespace(args=("", _doc_to_messages, {"max_new_tokens": 16, "temperature": 0}, 1, "mme", "test"))

    with patch.object(chat_gemini_module.time, "sleep"):
        results = model.generate_until([req0, req1])

    assert results[0].text == "Yes"
    assert results[0].token_counts is not None
    assert (results[0].token_counts.input_tokens, results[0].token_counts.output_tokens, results[0].token_counts.reasoning_tokens) == (30, 1, 2)
    # 400 non-safety fails fast without consuming all 3 retries (total calls = 2 for req0 + 1 for req1 = 3).
    assert results[1].text.startswith(REQUEST_FAILED_PREFIX)
    assert fake_client.interactions.create.call_count == 3
    first_kwargs = fake_client.interactions.create.call_args_list[0].kwargs
    assert first_kwargs["system_instruction"] == "Answer Yes or No."
    assert first_kwargs["store"] is False
    assert first_kwargs["input"][0]["type"] == "user_input"


def test_safety_settings_400_config_error_is_not_misclassified_as_safety_block():
    cfg_err = _FakeStatusError(
        "Error code: 400 - Invalid value at 'safety_settings[0].threshold'",
        status_code=400,
        body={"error": {"code": "invalid_request", "message": "Invalid value at 'safety_settings[0].threshold'"}},
    )
    assert extract_interactions_safety_block_from_exception(cfg_err) is None

    # Genuine refusal phrasing under 400 is still detected.
    refusal_err = _FakeStatusError(
        "Request blocked by safety filters",
        status_code=400,
        body={"error": {"code": "invalid_request", "message": "Request blocked by safety filters"}},
    )
    assert extract_interactions_safety_block_from_exception(refusal_err) == "[SAFETY_BLOCKED:Request blocked by safety filters]"

    fake_client = SimpleNamespace(interactions=SimpleNamespace(create=MagicMock(side_effect=cfg_err)))
    res = run_interaction_with_retries(
        fake_client,
        model="gemini-3.5-flash",
        input_payload=[{"type": "text", "text": "hi"}],
        generation_config={"max_output_tokens": 16, "temperature": 0},
        safety_threshold="BLOCK_NONE",
        store=False,
        background=False,
        service_tier=None,
        timeout=30,
        task_name="t",
        max_retries=3,
        retry_backoff_s=0.0,
        sleep_fn=lambda _: None,
    )
    assert res.success is False
    assert res.text.startswith(REQUEST_FAILED_PREFIX)
    assert fake_client.interactions.create.call_count == 1


def test_background_polling_retries_transient_get_errors_and_cancels_on_poll_timeout():
    in_progress = _make_interaction(status="in_progress", text="", interaction_id="int_bg_retry")
    completed = _make_interaction(status="completed", text="ok", interaction_id="int_bg_retry")
    err_503 = _FakeStatusError("service unavailable", status_code=503)
    err_429 = _FakeStatusError("rate limited", status_code=429)

    # 1. Transient 503/429 during interactions.get() retries polling the same id without re-calling create().
    fake_interactions = SimpleNamespace(
        create=MagicMock(return_value=in_progress),
        get=MagicMock(side_effect=[err_503, err_429, completed]),
        cancel=MagicMock(),
    )
    with patch("lmms_eval.models.model_utils.gemini_interactions.time.sleep"):
        result = execute_interaction(
            SimpleNamespace(interactions=fake_interactions),
            model="gemini-3.5-flash",
            input_payload=[{"type": "text", "text": "hi"}],
            generation_config={"max_output_tokens": 32, "temperature": 0},
            safety_settings=build_interactions_safety_settings("BLOCK_NONE"),
            store=True,
            background=True,
            timeout=60,
        )
    assert result.status == "completed"
    assert fake_interactions.create.call_count == 1
    assert fake_interactions.get.call_count == 3
    fake_interactions.cancel.assert_not_called()

    # 2. Wire TimeoutError inside interactions.get() cancels the job and does not re-create it.
    fake_interactions_to = SimpleNamespace(
        create=MagicMock(return_value=in_progress),
        get=MagicMock(side_effect=TimeoutError("read timed out")),
        cancel=MagicMock(),
    )
    with patch("lmms_eval.models.model_utils.gemini_interactions.time.sleep"):
        res = run_interaction_with_retries(
            SimpleNamespace(interactions=fake_interactions_to),
            model="gemini-3.5-flash",
            input_payload=[{"type": "text", "text": "hi"}],
            generation_config={"max_output_tokens": 32, "temperature": 0},
            safety_threshold="BLOCK_NONE",
            store=True,
            background=True,
            service_tier=None,
            timeout=10,
            task_name="t",
            max_retries=3,
            retry_backoff_s=0.0,
            sleep_fn=lambda _: None,
        )
    assert res.success is False
    assert res.text.startswith(REQUEST_FAILED_PREFIX)
    assert fake_interactions_to.create.call_count == 1
    fake_interactions_to.cancel.assert_called_once_with("int_bg_retry")


def test_failed_usage_none_does_not_log_phantom_usage_and_media_mime_sniffing():
    reset_usage_metrics()
    failed_no_usage = _make_interaction(
        status="failed",
        steps=[],
        text="",
        usage=None,
        errors=[{"code": "internal", "message": "temporary failure"}],
    )
    ok_resp = _make_interaction(
        text="42",
        usage=SimpleNamespace(total_input_tokens=10, total_output_tokens=2, total_thought_tokens=0),
    )
    fake_client = SimpleNamespace(interactions=SimpleNamespace(create=MagicMock(side_effect=[failed_no_usage, ok_resp])))
    res = run_interaction_with_retries(
        fake_client,
        model="gemini-3.5-flash",
        input_payload=[{"type": "text", "text": "hi"}],
        generation_config={"max_output_tokens": 16, "temperature": 0},
        safety_threshold="BLOCK_NONE",
        store=False,
        background=False,
        service_tier=None,
        timeout=30,
        task_name="t",
        max_retries=0,  # clamped to 1 attempt on non-retryable edge; verify 2-retry case below
        retry_backoff_s=0.0,
        sleep_fn=lambda _: None,
    )
    # max_retries=0 still executes 1 attempt and logs 0 phantom usage calls when usage is None.
    assert res.success is False
    assert get_running_totals()["n_api_calls"] == 0

    fake_client2 = SimpleNamespace(interactions=SimpleNamespace(create=MagicMock(side_effect=[failed_no_usage, ok_resp])))
    res2 = run_interaction_with_retries(
        fake_client2,
        model="gemini-3.5-flash",
        input_payload=[{"type": "text", "text": "hi"}],
        generation_config={"max_output_tokens": 16, "temperature": 0},
        safety_threshold="BLOCK_NONE",
        store=False,
        background=False,
        service_tier=None,
        timeout=30,
        task_name="t",
        max_retries=2,
        retry_backoff_s=0.0,
        sleep_fn=lambda _: None,
    )
    assert res2.success is True and res2.text == "42"
    assert get_running_totals()["n_api_calls"] == 1

    # Image magic-byte sniffing and audio data URI / bytes dict support.
    jpeg_blk = image_to_interaction_block({"bytes": b"\xff\xd8\xff\xe0dummy"}, image_to_bytes_fn=simple_gemini_module._image_to_bytes)
    assert jpeg_blk["mime_type"] == "image/jpeg"
    webp_blk = image_to_interaction_block({"bytes": b"RIFF\x00\x00\x00\x00WEBPdummy"}, image_to_bytes_fn=simple_gemini_module._image_to_bytes)
    assert webp_blk["mime_type"] == "image/webp"

    audio_data_uri = audio_to_interaction_block("data:audio/mp3;base64,SUQz", audio_mime_fn=simple_gemini_module._audio_mime_type)
    assert audio_data_uri == {"type": "audio", "data": "SUQz", "mime_type": "audio/mp3"}
    audio_bytes = audio_to_interaction_block({"bytes": b"fLaC\x00\x00"}, audio_mime_fn=simple_gemini_module._audio_mime_type)
    assert audio_bytes["mime_type"] == "audio/flac"
