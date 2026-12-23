"""videomme_long is the subtitle-free setting on the long-video subset.

Every long Video-MME video has subtitles, so a prompt built by the subtitle
template would give this task the "w/ subs" setting under the plain name.
"""

from pathlib import Path

import lmms_eval
from lmms_eval.utils import load_yaml_config

TASKS = Path(lmms_eval.__file__).parent / "tasks" / "videomme"

DOC = {
    "videoID": "missing-video",
    "duration": "long",
    "question": "What is the man holding?",
    "options": ["A. A cup.", "B. A pen.", "C. A phone.", "D. A book."],
    "answer": "C",
}


def _prompt(yaml_name: str) -> str:
    config = load_yaml_config(str(TASKS / yaml_name))
    return config["doc_to_text"](DOC, config["lmms_eval_specific_kwargs"]["default"])


def test_videomme_long_prompt_has_no_subtitles():
    prompt = _prompt("videomme_long.yaml")

    assert "subtitles are listed below" not in prompt
    assert prompt == _prompt("videomme.yaml")


def test_videomme_long_w_subtitle_keeps_subtitles():
    assert "subtitles are listed below" in _prompt("videomme_long_w_subtitle.yaml")
