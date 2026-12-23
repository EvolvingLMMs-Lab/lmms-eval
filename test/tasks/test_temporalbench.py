"""TemporalBench must hand its clip to the models as a list with one path.

A bare string is iterated one character at a time: chat models then get one "video" per character, and simple models
that only pick known file extensions find no video at all and answer from the text alone.
"""

import pytest

from lmms_eval.api.task import ConfigurableMessagesTask
from lmms_eval.tasks.temporalbench import utils

DOC = {
    "idx": "short_video/Charades/clip.mp4_0",
    "video_name": "short_video/Charades/clip.mp4",
    "question": "Which caption best describes this video?\nA. left hand\nB. right hand",
    "GT": "A",
}


@pytest.fixture
def clip(tmp_path, monkeypatch):
    path = tmp_path / utils.cache_name / DOC["video_name"]
    path.parent.mkdir(parents=True)
    path.touch()
    monkeypatch.setattr(utils, "base_cache_dir", str(tmp_path))
    return str(path)


def test_doc_to_visual_returns_a_list(clip):
    assert utils.temporalbench_doc_to_visual(DOC) == [clip]


def test_chat_turn_has_one_video(clip):
    visuals = utils.temporalbench_doc_to_visual(DOC)
    content = ConfigurableMessagesTask._build_user_turn(visuals, utils.temporalbench_doc_to_text(DOC))[0]["content"]
    assert content == [{"type": "video", "url": clip}, {"type": "text", "text": DOC["question"]}]
