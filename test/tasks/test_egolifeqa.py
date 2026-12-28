"""EgoLifeQA: time parsing, clip lookup, prompt and scoring.

The docs copy rows of EgoLifeQA_A1_JAKE.json (lmms-lab/EgoLife); the clips are empty files in a
temporary directory, so no data, video or model is loaded.
"""

import pytest

from lmms_eval.tasks.egolifeqa import utils

DOC = {
    "ID": "1",
    "query_time": {"date": "DAY1", "time": "11210217"},
    "type": "EntityLog",
    "question": "Who used the screwdriver first?",
    "choice_a": "Tasha",
    "choice_b": "Alice",
    "choice_c": "Shure",
    "choice_d": "Lucia",
    "answer": "B",
    "target_time": {"date": "DAY1", "time": "11152408", "time_list": None},
}

CLIPS = ["DAY1_A1_JAKE_11094208.mp4", "DAY1_A1_JAKE_11150000.mp4", "DAY1_A1_JAKE_11153000.mp4", "DAY1_A1_JAKE_11180000.mp4", "DAY1_A1_JAKE_11210000.mp4", "DAY2_A1_JAKE_10440000.mp4"]


@pytest.fixture
def video_dir(tmp_path, monkeypatch):
    for name in CLIPS:
        day_dir = tmp_path / "A1_JAKE" / name.split("_", 1)[0]
        day_dir.mkdir(parents=True, exist_ok=True)
        (day_dir / name).write_bytes(b"")
    monkeypatch.setenv(utils.VIDEO_DIR_ENV, str(tmp_path))
    utils._day_clips.cache_clear()
    utils._warned.clear()
    yield tmp_path
    utils._day_clips.cache_clear()
    utils._warned.clear()


@pytest.mark.parametrize(
    ("time_field", "expected"),
    [
        ({"date": "DAY1", "time": "11152408"}, [("DAY1", "11152408")]),
        ({"date": "DAY1", "time": None, "time_list": ["13394908", "13512718"]}, [("DAY1", "13394908"), ("DAY1", "13512718")]),
        ({"date": "DAY1", "time": "11153417DAY1_11181201"}, [("DAY1", "11153417"), ("DAY1", "11181201")]),
        ({"date": "DAY2", "time": "22000000DAY3_09000000"}, [("DAY2", "22000000"), ("DAY3", "09000000")]),
        # Row ID 93 spells the day "Day1".
        ({"date": "Day1", "time": "17160718"}, [("DAY1", "17160718")]),
    ],
)
def test_parse_timestamps(time_field, expected):
    assert utils.parse_timestamps(time_field) == expected


def test_parse_timestamps_rejects_an_entry_without_time():
    with pytest.raises(ValueError):
        utils.parse_timestamps({"date": "DAY1", "time": ""})


def test_find_clip_returns_the_clip_that_contains_the_time(video_dir):
    day, start, path = utils.find_clip("A1_JAKE", "DAY1", "11152408")
    assert (day, start) == ("DAY1", "11150000")
    assert path.endswith("DAY1_A1_JAKE_11150000.mp4")
    assert utils.find_clip("A1_JAKE", "DAY1", "11094300")[1] == "11094208"
    # Before the first clip of the day: the first clip.
    assert utils.find_clip("A1_JAKE", "DAY1", "11000000")[1] == "11094208"


def test_find_clip_warns_when_no_clip_covers_the_time(video_dir):
    messages = []
    handler = utils.eval_logger.add(messages.append, level="WARNING")
    try:
        # 11:17:10 falls between the 11:15:30 and 11:18:00 clips, so 11:17:00 is missing or a recording gap.
        assert utils.find_clip("A1_JAKE", "DAY1", "11171000")[1] == "11153000"
        # Exactly 30 s after the 11:15:30 clip starts, that clip has ended and 11:16:00 is not there.
        assert utils.find_clip("A1_JAKE", "DAY1", "11160000")[1] == "11153000"
        # A time inside a clip gives no warning.
        assert utils.find_clip("A1_JAKE", "DAY1", "11152959")[1] == "11150000"
    finally:
        utils.eval_logger.remove(handler)
    assert any("DAY1_A1_JAKE_11170000.mp4" in str(message) for message in messages)
    assert any("DAY1_A1_JAKE_11160000.mp4" in str(message) for message in messages)
    assert len(messages) == 2


def test_missing_day_raises_with_download_instructions(video_dir):
    with pytest.raises(FileNotFoundError, match=r"hf download lmms-lab/EgoLife --repo-type dataset --include \"A1_JAKE/DAY5/\*\""):
        utils.find_clip("A1_JAKE", "DAY5", "12000000")


def test_default_video_root_is_under_hf_home(monkeypatch, tmp_path):
    monkeypatch.delenv(utils.VIDEO_DIR_ENV, raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    assert utils.video_root() == tmp_path / "egolife"


def test_evidence_and_query_visuals(video_dir):
    assert [p.rsplit("_", 1)[-1] for p in utils.egolifeqa_evidence_doc_to_visual(DOC)] == ["11150000.mp4"]
    assert [p.rsplit("_", 1)[-1] for p in utils.egolifeqa_query_doc_to_visual(DOC)] == ["11210000.mp4"]
    ranged = {**DOC, "target_time": {"date": "DAY1", "time": "11153417DAY2_10441201", "time_list": None}}
    assert [p.rsplit("/", 1)[-1].rsplit("\\", 1)[-1] for p in utils.egolifeqa_evidence_doc_to_visual(ranged)] == ["DAY1_A1_JAKE_11153000.mp4", "DAY2_A1_JAKE_10440000.mp4"]


def test_evidence_clips_are_capped(video_dir):
    many = {**DOC, "target_time": {"date": "DAY1", "time": None, "time_list": ["11094300", "11150100", "11153100", "11180100", "11210100"]}}
    starts = [start for _, start, _ in utils.evidence_clips(many)]
    assert len(starts) == utils.MAX_EVIDENCE_CLIPS
    assert starts[0] == "11094208" and starts[-1] == "11210000"


def test_prompt(video_dir):
    text = utils.egolifeqa_evidence_doc_to_text(DOC, {"pre_prompt": "", "post_prompt": "\nAnswer with the option's letter from the given choices directly."})
    assert text == (
        'This is a first-person video recorded by Jake, the camera wearer. "I", "me" and "my" refer to Jake.\n'
        "Video 1 starts at DAY1 11:15:00.\n"
        "The question is asked at DAY1 11:21:02.\n"
        "Question: Who used the screwdriver first?\n"
        "A. Tasha\nB. Alice\nC. Shure\nD. Lucia\n"
        "Answer with the option's letter from the given choices directly."
    )
    assert "Video 1 starts at DAY1 11:21:00." in utils.egolifeqa_query_doc_to_text(DOC)
    ranged = {**DOC, "target_time": {"date": "DAY1", "time": "11153417DAY2_10441201", "time_list": None}}
    two_clips = utils.egolifeqa_evidence_doc_to_text(ranged)
    assert two_clips.startswith("These are first-person videos recorded by Jake")
    assert "Video 1 starts at DAY1 11:15:30.\nVideo 2 starts at DAY2 10:44:00.\n" in two_clips


@pytest.mark.parametrize(("response", "correct"), [("B", 1.0), ("B. Alice", 1.0), ("The answer is B.", 1.0), ("A", 0.0), ("I cannot tell from the video.", 0.0), ("", 0.0)])
def test_process_results(response, correct):
    record = utils.egolifeqa_process_results(DOC, [response])["egolifeqa_accuracy"]
    # "score" is the framework's default score_key, which the standard-error code reads.
    assert record["score"] == correct
    assert record["category"] == "EntityLog"


def test_aggregate_accuracy_is_a_percentage():
    records = [{"category": "EntityLog", "score": 1.0}, {"category": "EntityLog", "score": 0.0}, {"category": "TaskMaster", "score": 1.0}, {"category": "TaskMaster", "score": 1.0}]
    assert utils.egolifeqa_aggregate_accuracy(records) == pytest.approx(75.0)
    assert utils.egolifeqa_aggregate_accuracy([]) == 0.0
