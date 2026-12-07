"""Video-MME v1 scoring of replies that restate a listed option.

The options are copied from the lmms-lab/Video-MME test split. The scorer is
loaded through each task YAML that uses it, so the test reaches the same
function an evaluation run calls. No dataset or video is downloaded.
"""

from pathlib import Path

import pytest

import lmms_eval
from lmms_eval.tasks._task_utils.mcq_extract import extract_mcq_answer
from lmms_eval.tasks.videomme.utils import extract_characters_regex
from lmms_eval.utils import load_yaml_config

TASKS = Path(lmms_eval.__file__).parent / "tasks"
TASK_YAMLS = [
    "videomme/videomme.yaml",
    "videomme/videomme_w_subtitle.yaml",
    "videomme/videomme_long.yaml",
    "videomme/videomme_long_w_subtitle.yaml",
    "tempcore/tempcore_videomme.yaml",
]

# question_id: (options, gold)
DOCS = {
    "001-1": (["A. Apples.", "B. Candles.", "C. Berries.", "D. The three kinds are of the same number."], "C"),
    "072-3": (["A. (c)(a)(d)(e)(b).", "B. (c)(e)(a)(b)(d).", "C. (a)(c)(e)(b)(d).", "D. (a)(e)(b)(c)(d)."], "B"),
    "259-1": (["A. 5:59 a.m.", "B. 6:00 a.m.", "C. 6:00 p.m.", "D. 5:59 p.m."], "B"),
    "309-2": (["A. The lawyer's.", "B. The judge's.", "C. Che Guevara's.", "D. Castro's."], "C"),
    "321-1": (["A. Gene activation by Vitamin D.", "B. Hormonal changes during adolescence.", "C. Exposure to ultraviolet light.", "D. Cellular metabolism during exercise."], "A"),
    "840-2": (["A. A.", "B. F.", "C. B.", "D. K."], "C"),
    # Options A and B have the same text; the letter decides.
    "119-1": (["A. The shortest man in the world.", "B. The shortest man in the world.", "C. Life in the United States.", "D. Medical care in the United States."], "B"),
}


def _doc(question_id):
    options, answer = DOCS[question_id]
    return {
        "question_id": question_id,
        "duration": "short",
        "domain": "Knowledge",
        "sub_category": "Humanity & History",
        "task_type": "Counting Problem",
        "videoID": "v",
        "options": options,
        "answer": answer,
    }


@pytest.fixture(scope="module", params=TASK_YAMLS)
def process_results(request):
    return load_yaml_config(str(TASKS / request.param))["process_results"]


def _scored(process_results, question_id, reply):
    result = process_results(_doc(question_id), [reply])["videomme_perception_score"]
    return result["pred_answer"], result["score"]


@pytest.mark.parametrize(
    ("question_id", "reply"),
    [
        ("001-1", "C. Berries."),
        ("072-3", "B. (c)(e)(a)(b)(d)."),
        ("259-1", "B. 6:00 a.m."),
        ("309-2", "C. Che Guevara's."),
        ("321-1", "A. Gene activation by Vitamin D."),
        ("840-2", "C. B."),
        ("119-1", "B. The shortest man in the world."),
        # The letter on its own line, then the option text.
        ("001-1", "C\nBerries."),
        ("309-2", "C\nChe Guevara's."),
        ("001-1", "C.\nBerries."),
        # The same with Windows (CRLF) or old Mac (CR) line endings.
        ("001-1", "C\r\nBerries."),
        ("309-2", "C \r\nChe Guevara's."),
        ("001-1", "C.\r\nBerries."),
        ("001-1", "C\rBerries."),
        ("001-1", "C.\rBerries."),
        # Without the final period, or with extra spaces.
        ("259-1", "B. 6:00 a.m"),
        ("309-2", "  C.  Che  Guevara's.  "),
    ],
)
def test_reply_that_restates_the_gold_option_is_credited(process_results, question_id, reply):
    assert _scored(process_results, question_id, reply) == (DOCS[question_id][1], 1.0)


@pytest.mark.parametrize(
    ("question_id", "reply", "picked"),
    [
        # A wrong letter followed by the gold option text picks the wrong letter or nothing.
        ("001-1", "B. Berries.", "B"),
        ("001-1", "B\nBerries.", ""),
        ("001-1", "B\r\nBerries.", ""),
        ("001-1", "The answer is B. Berries.", "B"),
        ("001-1", "B, because the video shows Berries.", ""),
        # A wrong option restated in full.
        ("001-1", "B. Candles.", "B"),
        ("309-2", "D. Castro's.", "D"),
        # ``B.`` is option B, not option ``C. B.``.
        ("840-2", "B.", "B"),
        ("840-2", "B", "B"),
        # Same text as the gold option, listed under another letter.
        ("119-1", "A. The shortest man in the world.", "A"),
    ],
)
def test_wrong_pick_is_not_credited(process_results, question_id, reply, picked):
    assert _scored(process_results, question_id, reply) == (picked, 0.0)


@pytest.mark.parametrize("reply", ["C", "C.", "(C)", "The answer is C.", "Answer: C", "The best answer is: C"])
def test_well_formed_letter_reply_keeps_its_score(process_results, reply):
    assert _scored(process_results, "001-1", reply) == ("C", 1.0)
    assert _scored(process_results, "309-2", reply) == ("C", 1.0)


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        # More than the option: the shared parser decides, as before.
        ("C. Berries. They cover the tree.", "C"),
        ("C\nWait, the answer is D.", "D"),
        ("C\r\nWait, the answer is D.", "D"),
        ("C. Berries.\n\nFinal answer: D", "D"),
        ("C\nThe tree has the most berries.", ""),
        ("Berries.", ""),
        ("", ""),
        (None, ""),
    ],
)
def test_reply_with_more_than_the_option_is_parsed_as_before(reply, expected):
    assert extract_characters_regex(reply, DOCS["001-1"][0]) == extract_mcq_answer(reply, list("ABCD")) == expected
