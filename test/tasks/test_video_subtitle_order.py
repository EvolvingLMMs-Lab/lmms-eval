"""Subtitle cues follow the order of their first sampled frame."""

import re
from pathlib import Path

import cv2
import numpy as np
import pytest

import lmms_eval
from lmms_eval.utils import load_yaml_config

TASKS = Path(lmms_eval.__file__).parent / "tasks"
MME = ["videomme_w_subtitle", "videomme_long_w_subtitle"]
MATH = ["videomathqa_mcq_w_subtitle", "videomathqa_mcq_cot_w_subtitle", "videomathqa_mbin_w_subtitle", "videomathqa_mbin_cot_w_subtitle"]
DOC = {"videoID": "test", "question": "Which appeared first?", "options": ["A. red", "B. green"]}


def timestamp(ms: int) -> str:
    return f"00:{ms // 60000:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


@pytest.fixture
def video(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    path = tmp_path / "test.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (32, 32))
    assert writer.isOpened()
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    for _ in range(3000):
        writer.write(frame)
    writer.release()
    return path


def prompt(video: Path, task: str, mode: str, step: int, sparse: bool = False, reverse: bool = False, repeat_text: bool = False) -> str:
    is_mme = task.startswith("videomme")
    folder = TASKS / ("videomme" if is_mme else "videomathqa")
    config = load_yaml_config(str(folder / f"{task}.yaml"))
    cache = video.parent / config["dataset_kwargs"]["cache_dir"]
    video_dir = cache / ("data" if is_mme else "videos")
    subtitle_dir = cache / ("subtitle" if is_mme else "subtitles")
    video_dir.mkdir(parents=True, exist_ok=True)
    subtitle_dir.mkdir(parents=True, exist_ok=True)
    (video_dir / video.name).hardlink_to(video)
    selected = set(range(0, 150, 5))
    cues = []
    for i, start in enumerate(range(0, 300000, step * 1000)):
        end = start + (1 if sparse and i not in selected else step * 1000)
        text = f"cue{0 if repeat_text and i == 149 else i}"
        if is_mme:
            text = f'<font color="white" size=".72c">{text}</font>'
        cues.append(f"{i + 1}\n{timestamp(start)} --> {timestamp(end)}\n{text}\n\n")
    if reverse:
        cues.reverse()
    (subtitle_dir / "test.srt").write_text("".join(cues), encoding="utf-8")
    return config["doc_to_text"](DOC, config["lmms_eval_specific_kwargs"][mode])


@pytest.mark.parametrize("task", MME + MATH)
@pytest.mark.parametrize("step", [2, 3])
def test_sampled_subtitle_order(video: Path, task: str, step: int) -> None:
    result = prompt(video, task, "default", step)
    expected = list(dict.fromkeys(int(i) // (10 * step) for i in np.linspace(0, 2999, 32, dtype=int)))
    assert [int(i) for i in re.findall(r"cue(\d+)", result)] == expected


@pytest.mark.parametrize("task", MATH)
def test_full_subtitle_order(video: Path, task: str) -> None:
    # Cues shorter than one video frame never match, making full sampling sparse.
    result = prompt(video, task, "gemini_api", 2, sparse=True)
    assert [int(i) for i in re.findall(r"cue(\d+)", result)] == list(range(0, 150, 5))


@pytest.mark.parametrize("task", MME + MATH)
def test_dense_sampled_subtitles(video: Path, task: str) -> None:
    mode = "llava_vid" if task in MME else "qwen2_5_vl"
    result = prompt(video, task, mode, 2, repeat_text=True)
    assert [int(i) for i in re.findall(r"cue(\d+)", result)] == [*range(149), 0]


@pytest.mark.parametrize(
    ("task", "mode"),
    [(MME[0], "default"), (MATH[0], "default"), (MATH[0], "gemini_api")],
)
def test_first_sample_order_not_file_order(video: Path, task: str, mode: str) -> None:
    result = prompt(video, task, mode, 2, reverse=True)
    frames = np.linspace(0, 2999, 32, dtype=int) if mode == "default" else range(3000)
    expected = list(dict.fromkeys(int(i) // 20 for i in frames))
    assert [int(i) for i in re.findall(r"cue(\d+)", result)] == expected


def test_worldsense_keeps_chronological_order(video: Path) -> None:
    subtitle = video.with_suffix(".srt")
    cues = [f"{i + 1}\n{timestamp(start)} --> {timestamp(start + 2000)}\ncue{i}\n\n" for i, start in enumerate(range(0, 300000, 2000))]
    subtitle.write_text("".join(cues), encoding="utf-8")
    config = load_yaml_config(str(TASKS / "worldsense/worldsense_w_subtitle.yaml"))
    doc = {"video_path": str(video), "subtitle_path": str(subtitle), "question": DOC["question"], "candidates": DOC["options"]}
    result = config["doc_to_text"](doc, config["lmms_eval_specific_kwargs"]["default"])
    expected = [int(i) // 20 for i in np.linspace(0, 2999, 32, dtype=int)]
    assert [int(i) for i in re.findall(r"cue(\d+)", result)] == expected


@pytest.mark.parametrize("task", MME)
def test_unknown_subtitle_mode_rejected(task: str) -> None:
    config = load_yaml_config(str(TASKS / "videomme" / f"{task}.yaml"))
    with pytest.raises(ValueError, match="Unknown Video-MME subtitle mode"):
        config["doc_to_text"](DOC, {"subtitle_mode": "invalid"})
