import importlib
import sys
from unittest import mock

import pytest


@pytest.fixture(scope="module")
def visulogic(tmp_path_factory):
    # The module downloads the VisuLogic dataset on import; scoring doesn't need it.
    sys.modules.pop("lmms_eval.tasks.visulogic.utils", None)
    with mock.patch("huggingface_hub.snapshot_download", return_value=str(tmp_path_factory.mktemp("visulogic"))):
        module = importlib.import_module("lmms_eval.tasks.visulogic.utils")
    yield module
    sys.modules.pop("lmms_eval.tasks.visulogic.utils", None)


def _score(visulogic, label: str, reply: str) -> float:
    return visulogic.visulogic_process_results({"label": label}, [reply])["visulogic_acc"]


@pytest.mark.parametrize(
    "reply",
    [
        "B. The shapes rotate 90 degrees clockwise in each step.",
        "**B**",
        "B\n\nExplanation: the number of dots grows by one.",
    ],
)
def test_stated_letter_followed_by_text_is_credited(visulogic, reply: str) -> None:
    assert _score(visulogic, "B", reply) == 1.0


@pytest.mark.parametrize(
    "reply",
    ["B", "(B)", "B.", "<answer>B</answer>", "The answer is B", "I choose (B)."],
)
def test_formats_read_before_are_unchanged(visulogic, reply: str) -> None:
    assert _score(visulogic, "B", reply) == 1.0


@pytest.mark.parametrize("reply", ["A or B", "Based on the rotation, C", "None"])
def test_reply_without_a_stated_option_scores_zero(visulogic, reply: str) -> None:
    assert _score(visulogic, "B", reply) == 0.0


@pytest.mark.parametrize(
    "reply",
    [
        "Option A rotates the shape. Option B mirrors it. Perhaps the answer is D, but let me check again.\n\nTherefore the final answer is \\boxed{C}.",
        "B. The shapes rotate.\n\nBut wait, the dots grow by one in each step.\n\nAnswer: C",
        "B. The shapes rotate 90 degrees.\n\nOn reflection the pattern is a count of dots.\n\nFinal answer: C",
        "Option A: circle. Option B: square.\n\nThinking again about the count.\n\nThe best choice is C.",
        "I compared A, then B, then C.\n\nC",
    ],
)
def test_final_answer_of_a_long_reply_wins_over_earlier_letters(visulogic, reply: str) -> None:
    assert _score(visulogic, "C", reply) == 1.0
