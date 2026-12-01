"""Check Video-MME v1 subtitle evidence at both Qwen3-VL processor boundaries."""

import shutil
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import av
import datasets
import numpy as np
import pytest
import torch

import lmms_eval
from lmms_eval.api.task import ConfigurableMessagesTask, ConfigurableTask
from lmms_eval.caching import cache as request_cache
from lmms_eval.models import get_model
from lmms_eval.models.simple import qwen3_vl
from lmms_eval.utils import load_yaml_config

TASK_YAML = Path(lmms_eval.__file__).parent / "tasks/videomme/videomme_w_subtitle.yaml"


def write_video(path: Path, times_ms: list[int], codec: str = "mpeg4") -> None:
    with av.open(str(path), "w") as container:
        stream = container.add_stream(codec, rate=10)
        stream.width = stream.height = 32
        stream.codec_context.max_b_frames = 2
        stream.codec_context.time_base = Fraction(1, 1000)
        for i, time_ms in enumerate(times_ms):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), i, dtype=np.uint8), format="rgb24")
            frame.pts = time_ms
            frame.time_base = stream.codec_context.time_base
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with av.open(str(path)) as container:
        assert [frame.pts * frame.time_base * 1000 for frame in container.decode(video=0)] == times_ms


@pytest.fixture
def media(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    videos = tmp_path / "videomme/data"
    subtitles = tmp_path / "videomme/subtitle"
    videos.mkdir(parents=True)
    subtitles.mkdir()
    write_video(videos / "first.mp4", list(range(0, 1200, 100)))
    for video in ("second", "missing"):
        shutil.copyfile(videos / "first.mp4", videos / f"{video}.mp4")
    # Real SRT syntax. At t=0.4 two cues overlap, one starts exactly there,
    # another ends there, and a fourth starts one millisecond too late.
    intervals = [("300", "400", "ends"), ("390", "420", "overlaps"), ("400", "450", "starts"), ("401", "450", "later")]
    for video in ("first", "second"):
        cues = [f'{i}\n00:00:00,{start} --> 00:00:00,{end}\n<font color="white" size=".72c">{video}-{label}</font>' for i, (start, end, label) in enumerate(intervals, 1)]
        (subtitles / f"{video}.srt").write_text("\n\n".join(cues) + "\n", encoding="utf-8")
    return [{"videoID": name, "question": f"Identify {name}?", "options": ["A. One", "B. Two"], "answer": "A"} for name in ("first", "second", "missing")]


class ProcessorReached(Exception):
    """Stop before tokenization and generation once the full batch is captured."""


def make_task(monkeypatch: pytest.MonkeyPatch, task_class: type, config: dict, docs: list[dict], model_name: str) -> ConfigurableTask:
    def download(task: ConfigurableTask, kwargs: dict) -> None:
        task.dataset = datasets.DatasetDict(test=datasets.Dataset.from_list(docs))
        task.dataset_no_image = task.dataset

    monkeypatch.setattr(ConfigurableTask, "download", download)
    return task_class(config=config, model_name=model_name)


def capture(
    monkeypatch: pytest.MonkeyPatch,
    docs: list[dict],
    force_simple: bool,
    model_args: dict,
    subtitle_mode: str | None = None,
    include_text: bool = False,
    cache_state: str | None = None,
) -> tuple[list[dict], list[str]]:
    processor = Mock(side_effect=ProcessorReached)

    def render(messages: list, **kwargs: object) -> list[str]:
        return ["\n".join(part["text"] for part in turns[-1]["content"] if part["type"] == "text") for turns in messages]

    processor.apply_chat_template.side_effect = render
    weights = torch.nn.Module()
    weights.config = SimpleNamespace()
    monkeypatch.setattr(qwen3_vl, "_resolve_model_class", lambda *args: (SimpleNamespace(from_pretrained=lambda *args, **kwargs: weights), "dtype"))
    monkeypatch.setattr(qwen3_vl.AutoProcessor, "from_pretrained", lambda *args, **kwargs: processor)
    tokenizer = SimpleNamespace(encode=str.split, decode=lambda _: "<eos>", eos_token_id=0)
    monkeypatch.setattr(qwen3_vl.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    adapter = get_model("qwen3_vl", force_simple=force_simple)("offline", device="cpu", device_map="cpu", batch_size=len(docs) + int(include_text), **model_args)
    task_class = ConfigurableTask if force_simple else ConfigurableMessagesTask

    config = load_yaml_config(str(TASK_YAML))
    if subtitle_mode == "legacy":
        preset = config["lmms_eval_specific_kwargs"]["qwen3_vl"]
        preset.pop("subtitle_mode", None)
        preset["frame_num"] = 768
    elif subtitle_mode is not None:
        config["lmms_eval_specific_kwargs"]["qwen3_vl"]["subtitle_mode"] = subtitle_mode
    tasks = [make_task(monkeypatch, task_class, config, docs, "qwen3_vl")]
    if include_text:
        control = {**config, "task": "text_control", "doc_to_visual": None, "doc_to_text": "question", "doc_to_messages": None}
        tasks.append(make_task(monkeypatch, task_class, control, [{"question": "Plain text control?", "answer": "A"}], "qwen3_vl"))
    requests = []
    for task in tasks:
        adapter.task_dict[task.config.task] = task.dataset
        if cache_state == "warm":
            monkeypatch.setattr(task, "fewshot_context", Mock(side_effect=AssertionError("Expected a request cache hit")))
        task.build_all_requests(cache_requests=cache_state is not None)
        requests.extend(task.instances)

    seen_videos = []

    def decode(messages: list, **kwargs: object) -> tuple:
        outputs = []
        for turns in messages:
            for part in turns[-1]["content"]:
                if part["type"] == "video":
                    seen_videos.append(part)
                    name = Path(part["video"]).stem
                    # Predetermined selections exercise rounding, repeat indices and
                    # a second independent clip without duplicating a sampler.
                    indices = [0, 4, 4, 11] if name == "first" else [0, 3, 7, 11]
                    if part.get("nframes") == 12:
                        indices = list(range(12))
                    outputs.append((torch.tensor(indices), {"frames_indices": indices, "fps": 10.0, "total_num_frames": 12}))
        return None, outputs, {"do_sample_frames": False}

    monkeypatch.setattr(f"{type(adapter).__module__}.process_vision_info", decode)
    with pytest.raises(ProcessorReached):
        adapter.generate_until(requests)
    return seen_videos, processor.call_args.kwargs["text"]


@pytest.mark.parametrize("force_simple", [False, True], ids=["chat", "simple"])
@pytest.mark.parametrize(
    ("model_args", "expected_video_args"), [({"max_num_frames": 4}, {"nframes": 4}), ({"max_num_frames": 4, "fps": 2}, {"fps": 2, "max_frames": 4}), ({"max_num_frames": 4, "total_pixels": 8192}, {"max_frames": 4, "total_pixels": 8192})]
)
def test_sampled_subtitles_follow_each_decoded_video(media: list[dict], monkeypatch: pytest.MonkeyPatch, force_simple: bool, model_args: dict, expected_video_args: dict) -> None:
    videos, prompts = capture(monkeypatch, media, force_simple, model_args, include_text=True)
    assert len(videos) == 3
    for video in videos:
        assert {key: video[key] for key in expected_video_args} == expected_video_args
    expected = {"first": ["first-overlaps", "first-starts"], "second": ["second-ends"], "missing": ["No subtitles available"]}
    assert len(prompts) == 4
    for name, cues in expected.items():
        (prompt,) = [p for p in prompts if f"Identify {name}?" in p]
        lines = [line for line in prompt.splitlines() if line.startswith(("first-", "second-")) or line == "No subtitles available"]
        assert lines == cues
        assert "A. One\nB. Two" in prompt
    assert "Plain text control?" in prompts


@pytest.mark.parametrize("force_simple", [False, True], ids=["chat", "simple"])
def test_explicit_full_subtitles_keep_unsampled_cues(media: list[dict], monkeypatch: pytest.MonkeyPatch, force_simple: bool) -> None:
    _, (prompt,) = capture(monkeypatch, media[:1], force_simple, {"max_num_frames": 4}, subtitle_mode="full")
    assert [line for line in prompt.splitlines() if line.startswith("first-")] == ["first-ends", "first-overlaps", "first-starts", "first-later"]


def test_simple_clamps_requested_count_to_short_video(media: list[dict], monkeypatch: pytest.MonkeyPatch) -> None:
    videos, (prompt,) = capture(monkeypatch, media[:1], True, {"max_num_frames": 32})
    assert videos[0]["nframes"] == 12
    assert [line for line in prompt.splitlines() if line.startswith("first-")] == ["first-ends", "first-overlaps", "first-starts"]


@pytest.mark.parametrize("codec", ["mpeg4", "libx264"])
def test_variable_frame_rate_uses_presentation_time(media: list[dict], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codec: str) -> None:
    # Frame 4 moves from 400 to 405 ms. Average fps and decoder ordinals are unchanged.
    times_ms = list(range(0, 1200, 100))
    times_ms[4] = 405
    if codec == "libx264" and codec not in av.codecs_available:
        pytest.skip("This PyAV build has no H.264 encoder")
    write_video(tmp_path / "videomme/data/first.mp4", times_ms, codec)
    _, (prompt,) = capture(monkeypatch, media[:1], False, {"max_num_frames": 4})
    assert [line for line in prompt.splitlines() if line.startswith("first-")] == ["first-overlaps", "first-starts", "first-later"]


@pytest.mark.parametrize(
    ("model_name", "expected"),
    [("gemini_api", ["first-ends", "first-overlaps", "first-starts", "first-later"]), ("llava_vid", ["first-ends", "first-overlaps"]), ("qwen3_vl", ["first-ends", "first-overlaps"])],
)
def test_full_and_legacy_task_presets(media: list[dict], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_name: str, expected: list[str]) -> None:
    config = load_yaml_config(str(TASK_YAML))
    if model_name == "qwen3_vl":
        config["lmms_eval_specific_kwargs"][model_name].pop("subtitle_mode", None)
        config["lmms_eval_specific_kwargs"][model_name]["frame_num"] = 4
    task = make_task(monkeypatch, ConfigurableTask, config, media, model_name)
    assert task.doc_to_visual(media[0]) == [str(tmp_path / "videomme/data/first.mp4")]
    assert [line for line in task.doc_to_text(media[0]).splitlines() if line.startswith("first-")] == expected


def test_simple_request_cache_preserves_subtitle_mode(media: list[dict], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(request_cache, "PATH", str(tmp_path / "requests"))

    def cached_prompt(mode: str, state: str) -> str:
        _, (prompt,) = capture(monkeypatch, media[:1], True, {"max_num_frames": 4}, subtitle_mode=mode, cache_state=state)
        return prompt

    legacy = cached_prompt("legacy", "cold")
    # Cache key recorded on main at 0584277 with the default simple task settings.
    # An existing user can have this payload even on their first patched run.
    old_key = "requests-v2-eec47ffac317300afd8c52940eac5aa6c0800549512b105d5bd58c46eeb73633"
    request_cache.save_to_cache(old_key, [{"doc_id": 0, "context": legacy}])
    expected = {"sampled": ["first-overlaps", "first-starts"], "full": ["first-ends", "first-overlaps", "first-starts", "first-later"], "legacy": ["first-ends", "first-overlaps"]}
    for mode, cues in expected.items():
        cold = cached_prompt(mode, "cold")
        assert [line for line in cold.splitlines() if line.startswith("first-")] == cues
        assert cached_prompt(mode, "warm") == cold


def test_unaligned_timeline_falls_back_to_reader_fps(tmp_path: Path) -> None:
    from lmms_eval.models.model_utils import video_subtitles

    path = tmp_path / "clip.mp4"
    write_video(path, list(range(0, 1200, 100)))
    track = {"prefix": "S:\n", "cues": [(0.0, 0.15, "a"), (0.35, 0.45, "b"), (0.9, 1.0, "c")]}
    # The reader reports one frame more than PyAV decodes, so the presentation timeline cannot be aligned.
    info = {"total_num_frames": 13, "frames_indices": [0, 4], "fps": 10.0}
    assert video_subtitles._render_track(track, str(path), info) == "S:\na\nb\n"
    with pytest.raises(ValueError, match="Cannot align"):
        video_subtitles._render_track(track, str(path), {**info, "fps": None})
