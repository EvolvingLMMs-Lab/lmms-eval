"""EgoLifeQA (EgoLife, CVPR 2025) for lmms-eval.

EgoLifeQA asks 4-way multiple-choice questions about a week of first-person
video. Each question is asked at a ``query_time`` and its answer is visible at
one or more earlier ``target_time`` moments (at least five minutes before the
question). The videos are 30-second clips in the Hugging Face dataset
``lmms-lab/EgoLife``::

    <video root>/A1_JAKE/DAY1/DAY1_A1_JAKE_11210000.mp4

where the last field is the clip start time as ``HHMMSSFF``. The video root is
``$EGOLIFE_VIDEO_DIR`` if set, else ``$HF_HOME/egolife``.

Two input settings share the prompt and the scoring:

* ``egolifeqa_evidence``: the clips that contain the annotated evidence times.
* ``egolifeqa_query``: the latest clip that starts at or before the question time.
"""

from __future__ import annotations

import bisect
import os
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from loguru import logger as eval_logger

from lmms_eval.tasks._task_utils.mcq_extract import extract_final_mcq_answer

VIDEO_DIR_ENV = "EGOLIFE_VIDEO_DIR"
DEFAULT_VIDEO_SUBDIR = "egolife"
DEFAULT_PARTICIPANT = "A1_JAKE"
HF_REPO = "lmms-lab/EgoLife"
OPTION_KEYS = ("choice_a", "choice_b", "choice_c", "choice_d")
OPTION_LETTERS = ("A", "B", "C", "D")
CLIP_SECONDS = 30
# A few questions cite up to 7 evidence times; keep the video input bounded.
MAX_EVIDENCE_CLIPS = 4

_CLIP_NAME = re.compile(r"^(DAY\d+)_(A\d+_[A-Za-z]+)_(\d{8})\.mp4$", re.IGNORECASE)
# target_time holds "11152408", a list of such times, or a range written as "11153417DAY1_11181201".
_TIME_TOKEN = re.compile(r"(?:(DAY\d+)_)?(\d{8})", re.IGNORECASE)

Clip = Tuple[str, str, str]  # (day, start HHMMSSFF, path)

_warned: set[Tuple[str, str, str]] = set()


def _clock_seconds(hhmmssff: str) -> int:
    """Whole seconds since midnight of an ``HHMMSSFF`` time (the frame field is ignored)."""
    return int(hhmmssff[0:2]) * 3600 + int(hhmmssff[2:4]) * 60 + int(hhmmssff[4:6])


def _format_clock(hhmmssff: str) -> str:
    return f"{hhmmssff[0:2]}:{hhmmssff[2:4]}:{hhmmssff[4:6]}"


def parse_timestamps(time_field: Dict[str, Any]) -> List[Tuple[str, str]]:
    """Return every ``(day, HHMMSSFF)`` named by a ``query_time`` or ``target_time`` entry.

    The entry has a ``date`` (``"DAY1"``) and either a ``time`` or a ``time_list``.
    A time may also be a range such as ``"11153417DAY1_11181201"``; both ends are returned.
    """
    default_day = str(time_field.get("date") or "").strip().upper()
    values = time_field.get("time_list") or [time_field.get("time")]
    stamps = []
    for value in values:
        if value is None:
            continue
        for day, hhmmssff in _TIME_TOKEN.findall(str(value)):
            day = (day or default_day).upper()
            if not day:
                raise ValueError(f"EgoLifeQA: time {value!r} has no day in {time_field!r}")
            stamps.append((day, hhmmssff))
    if not stamps:
        raise ValueError(f"EgoLifeQA: no HHMMSSFF time in {time_field!r}")
    return stamps


def _participant(doc: Dict[str, Any]) -> str:
    return str(doc.get("participant") or DEFAULT_PARTICIPANT).strip().upper()


def video_root() -> Path:
    """Directory holding ``<participant>/<DAYn>/*.mp4``: ``$EGOLIFE_VIDEO_DIR``, else ``$HF_HOME/egolife``."""
    explicit = os.getenv(VIDEO_DIR_ENV, "").strip()
    if explicit:
        return Path(explicit).expanduser()
    hf_home = os.getenv("HF_HOME", "").strip() or "~/.cache/huggingface"
    return Path(hf_home).expanduser() / DEFAULT_VIDEO_SUBDIR


@lru_cache(maxsize=None)
def _day_clips(root: str, participant: str, day: str) -> Tuple[Tuple[int, str, str], ...]:
    """Sorted ``(start, HHMMSSFF, path)`` of the clips of one participant-day under ``root``."""
    day_dir = Path(root) / participant / day
    if not day_dir.is_dir():
        return ()
    clips = []
    with os.scandir(day_dir) as entries:
        for entry in entries:
            match = _CLIP_NAME.match(entry.name)
            if match and match.group(1).upper() == day and match.group(2).upper() == participant and entry.is_file():
                clips.append((int(match.group(3)), match.group(3), entry.path))
    return tuple(sorted(clips))


def _missing_videos_message(root: Path, participant: str, day: str) -> str:
    return (
        f"EgoLifeQA: no {participant} {day} videos in {root / participant / day}. "
        f"Download the clips of the Hugging Face dataset {HF_REPO}, for example\n"
        f'  hf download {HF_REPO} --repo-type dataset --include "{participant}/{day}/*" --local-dir {root}\n'
        f"or set {VIDEO_DIR_ENV} to a directory that holds {participant}/DAY<n>/DAY<n>_{participant}_<HHMMSSFF>.mp4."
    )


def find_clip(participant: str, day: str, hhmmssff: str) -> Clip:
    """Return the clip that contains a time: the latest clip of that day starting at or before it.

    A time before the day's first clip maps to that first clip. If the chosen clip starts 30 s or
    more before the time, either the recording has a gap there or a clip is missing from the
    download; a warning names the expected file.
    """
    root = video_root()
    clips = _day_clips(str(root), participant, day)
    if not clips:
        raise FileNotFoundError(_missing_videos_message(root, participant, day))
    index = bisect.bisect_right([start for start, _, _ in clips], int(hhmmssff)) - 1
    _, start, path = clips[max(index, 0)]
    offset = _clock_seconds(hhmmssff) - _clock_seconds(start)
    if not 0 <= offset < CLIP_SECONDS and (participant, day, hhmmssff) not in _warned:
        _warned.add((participant, day, hhmmssff))
        seconds = _clock_seconds(hhmmssff) // CLIP_SECONDS * CLIP_SECONDS
        expected = f"{day}_{participant}_{seconds // 3600:02d}{seconds % 3600 // 60:02d}{seconds % 60:02d}00.mp4"
        eval_logger.warning(f"EgoLifeQA: no clip covers {day} {_format_clock(hhmmssff)}; using {os.path.basename(path)} ({offset:+d} s). If the recording has no gap there, {expected} is missing from {root}.")
    return day, start, path


def evidence_clips(doc: Dict[str, Any]) -> List[Clip]:
    """Clips that contain the annotated ``target_time`` moments, in time order, at most ``MAX_EVIDENCE_CLIPS``."""
    participant = _participant(doc)
    clips = sorted({find_clip(participant, day, hhmmssff) for day, hhmmssff in parse_timestamps(doc["target_time"])}, key=lambda clip: (int(clip[0][3:]), clip[1]))
    if len(clips) > MAX_EVIDENCE_CLIPS:
        last = len(clips) - 1
        clips = [clips[round(i * last / (MAX_EVIDENCE_CLIPS - 1))] for i in range(MAX_EVIDENCE_CLIPS)]
    return clips


def query_clips(doc: Dict[str, Any]) -> List[Clip]:
    """The latest clip that starts at or before the question time."""
    day, hhmmssff = parse_timestamps(doc["query_time"])[0]
    return [find_clip(_participant(doc), day, hhmmssff)]


def _format_prompt(doc: Dict[str, Any], clips: Sequence[Clip], lmms_eval_specific_kwargs: Optional[Dict[str, Any]]) -> str:
    kwargs = lmms_eval_specific_kwargs or {}
    wearer = _participant(doc).split("_", 1)[-1].title()
    query_day, query_time = parse_timestamps(doc["query_time"])[0]
    intro = "This is a first-person video" if len(clips) == 1 else "These are first-person videos"
    lines = [f'{intro} recorded by {wearer}, the camera wearer. "I", "me" and "my" refer to {wearer}.']
    lines += [f"Video {i} starts at {day} {_format_clock(start)}." for i, (day, start, _) in enumerate(clips, start=1)]
    lines.append(f"The question is asked at {query_day} {_format_clock(query_time)}.")
    lines.append(f"Question: {str(doc['question']).strip()}")
    lines += [f"{letter}. {str(doc[key]).strip()}" for letter, key in zip(OPTION_LETTERS, OPTION_KEYS)]
    body = "\n".join(lines)
    return f"{kwargs.get('pre_prompt', '')}{body}{kwargs.get('post_prompt', '')}"


def egolifeqa_evidence_doc_to_visual(doc: Dict[str, Any]) -> List[str]:
    """Video paths for ``egolifeqa_evidence``."""
    return [path for _, _, path in evidence_clips(doc)]


def egolifeqa_evidence_doc_to_text(doc: Dict[str, Any], lmms_eval_specific_kwargs: Optional[Dict[str, Any]] = None) -> str:
    """Prompt for ``egolifeqa_evidence``: clip start times, question time, question and options."""
    return _format_prompt(doc, evidence_clips(doc), lmms_eval_specific_kwargs)


def egolifeqa_query_doc_to_visual(doc: Dict[str, Any]) -> List[str]:
    """Video path for ``egolifeqa_query``."""
    return [path for _, _, path in query_clips(doc)]


def egolifeqa_query_doc_to_text(doc: Dict[str, Any], lmms_eval_specific_kwargs: Optional[Dict[str, Any]] = None) -> str:
    """Prompt for ``egolifeqa_query``: clip start time, question time, question and options."""
    return _format_prompt(doc, query_clips(doc), lmms_eval_specific_kwargs)


def egolifeqa_process_results(doc: Dict[str, Any], results: List[str]) -> Dict[str, Dict[str, Any]]:
    """Score the option letter that the response states; a response without a final answer is wrong.

    The 0/1 value is stored under ``score``, the framework's default ``score_key``, so the standard
    error, ``--repeats`` and ``--baseline`` code can read it.
    """
    response = results[0] if results else ""
    pred = extract_final_mcq_answer(response, list(OPTION_LETTERS))
    answer = str(doc["answer"]).strip().upper()
    return {"egolifeqa_accuracy": {"id": str(doc["ID"]), "category": str(doc["type"]), "answer": answer, "pred": pred, "score": float(pred == answer)}}


def egolifeqa_aggregate_accuracy(results: List[Dict[str, Any]]) -> float:
    """Accuracy in percent over all questions; per-category accuracy is logged."""
    if not results:
        return 0.0
    by_category = defaultdict(list)
    for result in results:
        by_category[result["category"]].append(result["score"])
    for category in sorted(by_category):
        scores = by_category[category]
        eval_logger.info(f"EgoLifeQA {category}: {100.0 * sum(scores) / len(scores):.2f}% ({int(sum(scores))}/{len(scores)})")
    return 100.0 * sum(result["score"] for result in results) / len(results)
