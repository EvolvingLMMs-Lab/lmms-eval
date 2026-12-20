"""VocalSound scores the class a reply names first, matched as a whole word."""

import pytest

from lmms_eval.tasks.vocalsound.utils import get_answer, vocalsound_process_results


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("Cough", "Cough"),
        ("Throat clearing", "Throat clearing"),
        ("The person is sniffing.", "Sniff"),
        ("The person is sniffling.", "Sniff"),
        ("A sniffle.", "Sniff"),
        ("She sighs.", "Sigh"),
        # Two classes named: the first one in the reply is the answer, not the first one in the class list.
        ("This is a cough, not laughter.", "Cough"),
        ("Sneeze. It is not a sigh.", "Sneeze"),
        # "sight" is not "sigh".
        ("At first sight, a sneeze.", "Sneeze"),
        ("No vocal sound in sight.", None),
    ],
)
def test_get_answer(reply, expected):
    assert get_answer(reply) == expected


def test_process_results_scores_the_named_class():
    doc = {"answer": "Cough", "age_group": 2, "spk_id": "f0001"}
    assert vocalsound_process_results(doc, ["This is a cough, not laughter."])["accuracy"]["overall"] == 1.0
