import pytest

from lmms_eval.tasks.mmworld.utils import mmworld_process_results


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("A", "A"),
        ("(B)", "B"),
        ("Answer: C", "C"),
        ("Based on the video, the answer is D.", "D"),
        ("According to the video, the scene is dark.", ""),
        ("shock\n\nAnswer: shock.", ""),
        ("Cannot determine", ""),
        ("Answer: Cannot determine", ""),
        ("Based on the video, I cannot tell.", ""),
        ("A or B", ""),
        ("", ""),
    ],
)
def test_mmworld_requires_an_option_label(reply, expected):
    doc = {"video_id": "clip", "discipline": "Health & Medicine", "correct_answer_label": "a"}
    result = mmworld_process_results(doc, [reply])["mmworld_accuracy"]
    assert result["pred_answer"] == expected
