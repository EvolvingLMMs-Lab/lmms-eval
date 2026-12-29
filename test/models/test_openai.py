from __future__ import annotations

import math
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import av
import httpx
import numpy as np
import pytest
from openai import AzureOpenAI

from lmms_eval.models.chat.openai import OpenAICompatible as ChatOpenAICompatible
from lmms_eval.models.model_utils.load_video import _probe_video_metadata
from lmms_eval.models.simple.openai import OpenAICompatible as SimpleOpenAICompatible


def _fake_response(content: str = "ok") -> SimpleNamespace:
    message = SimpleNamespace(content=content)
    choice = SimpleNamespace(message=message, finish_reason="stop", index=0)
    return SimpleNamespace(choices=[choice], usage=None)


class _CaptureCompletions:
    def __init__(self) -> None:
        self.payloads: list[dict] = []

    def create(self, **payload):
        self.payloads.append(payload)
        return _fake_response()


def _request(*args) -> SimpleNamespace:
    return SimpleNamespace(args=args)


def _chat_request(gen_kwargs: dict) -> SimpleNamespace:
    return _request(
        "",
        lambda _doc: [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Respond to this"}],
            }
        ],
        gen_kwargs,
        0,
        "demo",
        "test",
    )


def _configure_openai_model(model, completions: _CaptureCompletions, *, model_version: str = "gpt-4o") -> None:
    model.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    model.model_version = model_version
    model.max_retries = 1
    model.retry_backoff_s = 0
    model.num_concurrent = 1
    model.adaptive_concurrency = False
    model.adaptive_config = SimpleNamespace(max_concurrency=1)
    model.prefix_aware_queue = False
    model.prefix_hash_chars = 256
    model.max_frames_num = 1
    model.video_fps = None
    model.pass_video_url = False
    model.video_target_frames = None
    model.video_max_frames = None
    model.enable_thinking_kwarg = None
    # These fixtures bypass __init__, so supply the chat backend's defaults.
    model.audio_format = "audio_url"
    model.audio_encoding = "base64"
    model.return_response_json = False
    model.preserve_blank_content = False
    model.image_detail = None
    model.token_limit_field = "max_tokens"
    model._rank = 0
    model.task_dict = {"demo": {"test": [{"id": 0}]}}


class TestOpenAICompatibleGenerationParameters(unittest.TestCase):
    def test_simple_backend_preserves_requested_max_new_tokens(self):
        completions = _CaptureCompletions()
        model = SimpleOpenAICompatible.__new__(SimpleOpenAICompatible)
        _configure_openai_model(model, completions)

        model.generate_until(
            [
                _request(
                    "Describe the image",
                    {"max_new_tokens": 8192, "temperature": 0},
                    lambda _doc: None,
                    0,
                    "demo",
                    "test",
                )
            ]
        )

        self.assertEqual(completions.payloads[0]["max_tokens"], 8192)

    def test_simple_reasoning_models_use_reasoning_model_parameters(self):
        for model_version in ("o4-mini", "gpt-5", "gpt-6.1-terra"):
            with self.subTest(model_version=model_version):
                completions = _CaptureCompletions()
                model = SimpleOpenAICompatible.__new__(SimpleOpenAICompatible)
                _configure_openai_model(model, completions, model_version=model_version)

                model.generate_until(
                    [
                        _request(
                            "Reason carefully",
                            {"max_new_tokens": 512, "temperature": 0.7},
                            lambda _doc: None,
                            0,
                            "demo",
                            "test",
                        )
                    ]
                )

                payload = completions.payloads[0]
                self.assertNotIn("temperature", payload)
                self.assertNotIn("max_tokens", payload)
                self.assertEqual(payload["max_completion_tokens"], 512)
                self.assertEqual(payload["reasoning_effort"], "medium")
                self.assertEqual(payload["response_format"], {"type": "text"})

    def test_chat_backend_preserves_requested_max_new_tokens(self):
        completions = _CaptureCompletions()
        model = ChatOpenAICompatible.__new__(ChatOpenAICompatible)
        _configure_openai_model(model, completions)

        model.generate_until(
            [
                _request(
                    "",
                    lambda _doc: [
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": "Describe this"}],
                        }
                    ],
                    {"max_new_tokens": 32768, "temperature": 0},
                    0,
                    "demo",
                    "test",
                )
            ]
        )

        self.assertEqual(completions.payloads[0]["max_tokens"], 32768)

    def test_chat_reasoning_models_use_requested_completion_tokens(self):
        completions = _CaptureCompletions()
        model = ChatOpenAICompatible.__new__(ChatOpenAICompatible)
        _configure_openai_model(model, completions, model_version="gpt-5")

        model.generate_until(
            [
                _request(
                    "",
                    lambda _doc: [
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": "Reason carefully"}],
                        }
                    ],
                    {"max_new_tokens": 32768, "temperature": 0.7},
                    0,
                    "demo",
                    "test",
                )
            ]
        )

        self.assertNotIn("max_tokens", completions.payloads[0])
        self.assertEqual(completions.payloads[0]["max_completion_tokens"], 32768)

    def test_chat_gpt6_uses_reasoning_model_parameters(self):
        completions = _CaptureCompletions()
        model = ChatOpenAICompatible.__new__(ChatOpenAICompatible)
        _configure_openai_model(model, completions, model_version="gpt-6.1-terra")

        model.generate_until([_chat_request({"max_new_tokens": 512, "temperature": 0.7})])

        self.assertNotIn("temperature", completions.payloads[0])
        self.assertNotIn("max_tokens", completions.payloads[0])
        self.assertEqual(completions.payloads[0]["max_completion_tokens"], 512)

    def test_chat_backend_preserves_per_request_sampling_parameters(self):
        completions = _CaptureCompletions()
        model = ChatOpenAICompatible.__new__(ChatOpenAICompatible)
        _configure_openai_model(model, completions)
        generation_kwargs = {
            "max_new_tokens": 512,
            "temperature": 0.4,
            "top_p": 0.8,
            "seed": 42,
            "presence_penalty": 0.1,
            "frequency_penalty": -0.2,
        }
        original_generation_kwargs = dict(generation_kwargs)

        model.generate_until([_chat_request(generation_kwargs)])

        payload = completions.payloads[0]
        self.assertEqual(payload["top_p"], 0.8)
        self.assertEqual(payload["seed"], 42)
        self.assertEqual(payload["presence_penalty"], 0.1)
        self.assertEqual(payload["frequency_penalty"], -0.2)
        self.assertEqual(generation_kwargs, original_generation_kwargs)

    def test_chat_backend_accepts_one_response_choice(self):
        completions = _CaptureCompletions()
        model = ChatOpenAICompatible.__new__(ChatOpenAICompatible)
        _configure_openai_model(model, completions)

        model.generate_until([_chat_request({"n": 1})])

        self.assertEqual(completions.payloads[0]["n"], 1)

    def test_chat_backend_rejects_unsupported_response_choice_counts(self):
        for invalid_n in (0, 2, -1, 1.0, True, "1"):
            with self.subTest(n=invalid_n):
                completions = _CaptureCompletions()
                model = ChatOpenAICompatible.__new__(ChatOpenAICompatible)
                _configure_openai_model(model, completions)

                with self.assertRaisesRegex(ValueError, "n.*integer 1"):
                    model.generate_until([_chat_request({"n": invalid_n})])

                self.assertEqual(completions.payloads, [])


@pytest.mark.parametrize(
    "option, choices, status, expected",
    [
        (None, [{"finish_reason": "stop", "message": {"content": "  x  "}}], 200, "  x  "),
        (None, [{"finish_reason": "stop", "message": {"content": ""}}], 200, None),
        ("false", [{"finish_reason": "stop", "message": {"content": None}}], 200, None),
        ("true", [{"finish_reason": "stop", "message": {"content": "  x  "}}], 200, "  x  "),
        ("true", [{"finish_reason": "stop", "message": {"content": ""}}], 200, ""),
        ("true", [{"finish_reason": "stop", "message": {"content": None}}], 200, ""),
        ("true", [{"finish_reason": "length", "message": {"content": " \n "}}], 200, ""),
        ("true", [{"finish_reason": "stop", "message": {}}], 200, None),
        ("true", [{"finish_reason": "stop"}], 200, None),
        ("true", [], 200, None),
        ("true", [{"finish_reason": "content_filter", "message": {"content": ""}}], 200, None),
        ("true", [{"finish_reason": "content_filter", "message": {"content": "partial"}}], 200, "partial"),
        ("true", [{"finish_reason": "tool_calls", "message": {"content": None}}], 200, None),
        (
            "true",
            [
                {
                    "finish_reason": "length",
                    "message": {
                        "content": None,
                        "tool_calls": [{"type": "function", "function": {"name": "lookup", "arguments": "{"}}],
                    },
                },
            ],
            200,
            None,
        ),
        (
            "true",
            [
                {
                    "finish_reason": "length",
                    "message": {"content": "", "function_call": {"name": "lookup", "arguments": "{"}},
                },
            ],
            200,
            None,
        ),
        ("true", [{"finish_reason": "stop", "message": {"content": None, "refusal": "blocked"}}], 200, None),
        ("true", [], 503, None),
        ("true", [], None, None),
    ],
)
def test_chat_preserves_explicit_blank_completion_only(option, choices, status, expected):
    def respond(request):
        if status is None:
            raise httpx.ConnectError("unavailable", request=request)
        return httpx.Response(status, json={"choices": choices})

    options = {} if option is None else {"preserve_blank_content": option}
    model = ChatOpenAICompatible(
        model_version="demo",
        base_url="http://localhost:1/v1",
        api_key="test",
        max_retries=2,
        retry_backoff_s=0,
        **options,
    )
    model.task_dict = {"demo": {"test": [{}]}}
    transport = mock.Mock(side_effect=respond)
    with httpx.Client(transport=httpx.MockTransport(transport)) as http_client:
        model.client = model.client.copy(http_client=http_client)
        result = model.generate_until([_chat_request({})])[0]
    if expected is None:
        assert result.text.startswith("[LMMS_EVAL_REQUEST_FAILED")
        assert transport.call_count == 2
    else:
        assert result.text == expected
        assert transport.call_count == 1


class TestOpenAICompatibleClientRetries(unittest.TestCase):
    # generate_until owns retries, so the SDK client must not retry on its own.
    def test_simple_backend_disables_sdk_retries(self):
        model = SimpleOpenAICompatible(model_version="gpt-4o", base_url="http://localhost:1/v1", api_key="test")

        self.assertEqual(model.client.max_retries, 0)

    def test_chat_backend_disables_sdk_retries(self):
        model = ChatOpenAICompatible(model_version="gpt-4o", base_url="http://localhost:1/v1", api_key="test")

        self.assertEqual(model.client.max_retries, 0)

    def test_azure_backend_disables_sdk_retries(self):
        azure_env = {
            "AZURE_OPENAI_API_KEY": "test",
            "AZURE_OPENAI_API_BASE": "https://example.openai.azure.com",
            "AZURE_OPENAI_API_VERSION": "2024-06-01",
        }
        with mock.patch.dict(os.environ, azure_env):
            model = SimpleOpenAICompatible(model_version="gpt-4o", azure_openai=True)

        self.assertIsInstance(model.client, AzureOpenAI)
        self.assertEqual(model.client.max_retries, 0)


def _write_video(path: str, *, frames: int = 20, fps: int = 10) -> None:
    with av.open(path, "w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        for _ in range(frames):
            frame = av.VideoFrame.from_ndarray(np.zeros((32, 32, 3), dtype=np.uint8), format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))


def _video_request(*urls: str) -> SimpleNamespace:
    content = [{"type": "video", "url": url} for url in urls] + [{"type": "text", "text": "Describe this"}]
    return _request("", lambda _doc: [{"role": "user", "content": content}], {"max_new_tokens": 8}, 0, "demo", "test")


class TestOpenAICompatibleVideoFrameControls(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.video = os.path.join(self.tmp.name, "clip.mp4")
        _write_video(self.video)  # 20 frames at 10 fps = 2 s

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _media_io_kwargs(self, request: SimpleNamespace, **attrs) -> dict:
        completions = _CaptureCompletions()
        model = ChatOpenAICompatible.__new__(ChatOpenAICompatible)
        _configure_openai_model(model, completions)
        model.pass_video_url = True
        model.max_frames_num = 32
        for name, value in attrs.items():
            setattr(model, name, value)
        model.generate_until([request])
        return completions.payloads[0]["extra_body"]["media_io_kwargs"]

    def test_default_payload_is_unchanged(self):
        self.assertEqual(self._media_io_kwargs(_video_request(self.video)), {"video": {"num_frames": 32}})

    def test_url_passthrough_rejects_video_intervals_before_sending(self):
        completions = _CaptureCompletions()
        model = ChatOpenAICompatible.__new__(ChatOpenAICompatible)
        _configure_openai_model(model, completions)
        model.pass_video_url = True
        for intervals in (
            [{"start_time": 0.0, "end_time": 1.0}],
            [{"start_time": 1.0, "end_time": 2.0}],
            [{"start_time": 1.0}],
            [{"end_time": 1.0}],
            [{}, {"end_time": 0.0}],
        ):
            with self.subTest(intervals=intervals):
                videos = [{"type": "video", "url": self.video, **bounds} for bounds in intervals]
                messages = [{"role": "user", "content": videos}]
                request = _request("", lambda _doc: messages, {}, 0, "demo", "test")
                with self.assertRaisesRegex(ValueError, r"^demo/test doc 0: .*pass_video_url=False"):
                    model.generate_until([request])
                self.assertEqual(completions.payloads, [])

    def test_url_passthrough_accepts_zero_start_without_end(self):
        messages = [{"role": "user", "content": [{"type": "video", "url": self.video, "start_time": 0.0}]}]
        request = _request("", lambda _doc: messages, {}, 0, "demo", "test")
        self.assertEqual(self._media_io_kwargs(request), {"video": {"num_frames": 32}})

    def test_default_target_and_max_payloads_on_one_clip(self):
        """CPU payload check: default stays num_frames only; target and max are opt-in."""
        request = _video_request(self.video)
        default = self._media_io_kwargs(request)
        target = self._media_io_kwargs(request, video_target_frames=8)
        capped = self._media_io_kwargs(request, video_max_frames=16)
        both = self._media_io_kwargs(request, video_target_frames=8, video_max_frames=16)

        self.assertEqual(default, {"video": {"num_frames": 32}})
        self.assertEqual(target["video"]["num_frames"], 8)
        self.assertAlmostEqual(target["video"]["fps"], 4.0, delta=1e-4)
        self.assertNotIn("max_frames", target["video"])
        self.assertEqual(capped, {"video": {"num_frames": 32, "max_frames": 16}})
        self.assertEqual(both["video"]["num_frames"], 8)
        self.assertEqual(both["video"]["max_frames"], 16)
        self.assertAlmostEqual(both["video"]["fps"], 4.0, delta=1e-4)

    def test_target_frames_sends_count_and_matching_fps(self):
        kwargs = self._media_io_kwargs(_video_request(self.video), video_target_frames=8)
        self.assertEqual(kwargs["video"]["num_frames"], 8)
        self.assertAlmostEqual(kwargs["video"]["fps"], 4.0, delta=1e-4)
        self.assertNotIn("max_frames", kwargs["video"])

    def test_target_frames_fps_does_not_round_to_one_frame_fewer(self):
        # 19 frames at 10 fps: 1.9 * (8 / 1.9) == 7.999..., so floor() and int()
        # samplers would return 7 frames for an unadjusted fps.
        clip = os.path.join(self.tmp.name, "rounding.mp4")
        _write_video(clip, frames=19)
        frames, rate = _probe_video_metadata(clip, count_frames=True)
        self.assertEqual((frames, rate), (19, 10.0))
        duration = frames / rate
        self.assertLess(duration * (8 / duration), 8)
        fps = self._media_io_kwargs(_video_request(clip), video_target_frames=8)["video"]["fps"]
        self.assertEqual(math.floor(duration * fps), 8)
        self.assertEqual(int(frames / rate * fps), 8)
        self.assertLess(duration * fps, 8.001)

    def test_target_frames_without_a_video_sends_the_default(self):
        request = _chat_request({"max_new_tokens": 8})
        self.assertEqual(self._media_io_kwargs(request, video_target_frames=8), {"video": {"num_frames": 32}})

    def test_target_frames_accepts_the_same_video_twice(self):
        kwargs = self._media_io_kwargs(_video_request(self.video, self.video), video_target_frames=8)
        self.assertEqual(kwargs["video"]["num_frames"], 8)

    def test_target_frames_reports_unreadable_videos_with_the_doc(self):
        broken = os.path.join(self.tmp.name, "broken.mp4")
        with open(broken, "wb") as handle:
            handle.write(b"not a video")
        with self.assertRaisesRegex(ValueError, "demo/test doc 0: Cannot read the duration"):
            self._media_io_kwargs(_video_request(broken), video_target_frames=8)

    def test_max_frames_is_passed_through(self):
        kwargs = self._media_io_kwargs(_video_request(self.video), video_max_frames=16)
        self.assertEqual(kwargs, {"video": {"num_frames": 32, "max_frames": 16}})

    def test_target_and_max_frames_combine(self):
        kwargs = self._media_io_kwargs(_video_request(self.video), video_target_frames=8, video_max_frames=16)
        self.assertEqual(kwargs["video"]["max_frames"], 16)
        self.assertAlmostEqual(kwargs["video"]["fps"], 4.0, delta=1e-4)

    def test_target_frames_rejects_remote_videos(self):
        for url in ("https://example.com/clip.mp4", "data:video/mp4;base64,AAAA"):
            with self.subTest(url=url), self.assertRaisesRegex(ValueError, "local videos"):
                self._media_io_kwargs(_video_request(url), video_target_frames=8)

    def test_target_frames_rejects_several_videos_per_request(self):
        other = os.path.join(self.tmp.name, "other.mp4")
        _write_video(other, frames=10)
        with self.assertRaisesRegex(ValueError, "one video per request"):
            self._media_io_kwargs(_video_request(self.video, other), video_target_frames=8)

    def test_frame_controls_are_validated(self):
        common = {"model_version": "demo", "base_url": "http://127.0.0.1:1/v1", "api_key": "EMPTY"}
        for name in ("video_target_frames", "video_max_frames"):
            for value in (0, -1, 1.5, True):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, "positive integer"):
                    ChatOpenAICompatible(pass_video_url=True, **{name: value}, **common)
            with self.subTest(name=name, pass_video_url=False), self.assertRaisesRegex(ValueError, "pass_video_url"):
                ChatOpenAICompatible(**{name: 8}, **common)
        model = ChatOpenAICompatible(pass_video_url=True, video_target_frames=8, video_max_frames=16, **common)
        self.assertEqual((model.video_target_frames, model.video_max_frames), (8, 16))


if __name__ == "__main__":
    unittest.main()


@pytest.mark.parametrize("backend", ["chat", "strict", "simple"])
@pytest.mark.parametrize(
    ("until", "reply", "expected"),
    [
        (["TAIL", "END"], "AENDTAIL", "A"),
        ("END", "<think>END in reasoning</think>AENDtail", "<think>END in reasoning</think>A"),
        (["END"], "END in prefilled reasoning</thinking>AENDtail", "END in prefilled reasoning</thinking>A"),
        (["x", "y", "z", "w", "END"], "AENDtail", "A"),
        (None, "AENDtail", "AENDtail"),
        ("", "AENDtail", "AENDtail"),
        ([], "AENDtail", "AENDtail"),
        (["", None, "END"], "AENDtail", "A"),
        (["end"], "AENDtail", "AENDtail"),
    ],
)
def test_generation_honors_until(backend, until, reply, expected):
    completions = _CaptureCompletions()
    completions.create = mock.Mock(return_value=_fake_response(reply))
    gen_kwargs = {"until": until}
    if backend == "simple":
        model = SimpleOpenAICompatible.__new__(SimpleOpenAICompatible)
        request = _request("question", gen_kwargs, lambda _: [], 0, "demo", "test")
    else:
        model = ChatOpenAICompatible.__new__(ChatOpenAICompatible)
        request = _chat_request(gen_kwargs)
    _configure_openai_model(model, completions, model_version="o3")
    model.strict_generation = backend == "strict"
    model.timeout = 1

    assert model.generate_until([request])[0].text == expected
    assert gen_kwargs == {"until": until}
    assert "stop" not in completions.create.call_args.kwargs


@pytest.mark.parametrize("backend", [ChatOpenAICompatible, SimpleOpenAICompatible])
@pytest.mark.parametrize("kwargs", [None, {"max_new_tokens": 1024}, {"until": ["\n\n"]}])
def test_only_explicit_until_stops_paragraphs(backend, kwargs):
    from copy import deepcopy

    from lmms_eval.api.task import TaskConfig

    reply = "Step 1.\n\nStep 2.\nAnswer: B"
    config = TaskConfig(output_type="generate_until", generation_kwargs=deepcopy(kwargs))
    params = deepcopy(config.generation_kwargs)
    assert params["until"] == ["\n\n"]
    completions = _CaptureCompletions()
    completions.create = mock.Mock(return_value=_fake_response(reply))
    model = backend.__new__(backend)
    _configure_openai_model(model, completions)
    model.client.base_url = httpx.URL("https://api.openai.com/v1")
    request = _chat_request(params) if backend is ChatOpenAICompatible else _request("question", params, lambda _: [], 0, "demo", "test")

    assert model.generate_until([request])[0].text == ("Step 1." if "until" in (kwargs or {}) else reply)
    assert "stop" not in completions.create.call_args.kwargs
