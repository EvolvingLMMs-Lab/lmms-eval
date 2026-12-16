"""videomme_revert_oe_mcq does not score empty, fragment or option-listing replies as correct."""

import pytest

from lmms_eval.tasks.videomme.revert_oe_mcq.utils import process_results

# Public lmms-lab/Video-MME test rows.
ROW_001_1 = {"question_id": "001-1", "options": ["A. Apples.", "B. Candles.", "C. Berries.", "D. The three kinds are of the same number."], "answer": "C"}
ROW_001_2 = {
    "question_id": "001-2",
    "options": [
        "A. It is a news report that introduces the history behind Christmas decorations.",
        "B. It is a documentary on the evolution of Christmas holiday recipes.",
        "C. It is a travel vlog exploring Christmas markets around the world.",
        "D. It is a tutorial on DIY Christmas ornament crafting.",
    ],
    "answer": "A",
}
ROW_471_1 = {"question_id": "471-1", "options": ["A. 12.", "B. 4.", "C. 14.", "D. 9."], "answer": "B"}
ROW_004_3 = {"question_id": "004-3", "options": ["A. Dryopithecus.", "B. Homo Sapiens.", "C. Ardipithecus Ramidus.", "D. Homo Sapiens Neanderthalensi."], "answer": "D"}
ROW_022_1 = {"question_id": "022-1", "options": ["A. About 5 minutes.", "B. About 20 minutes.", "C. About 50 minutes.", "D. About 2 hours."], "answer": "B"}
ROWS = [ROW_001_1, ROW_001_2, ROW_471_1, ROW_004_3]


def _score(doc, reply):
    return process_results(doc, [reply])["acc_score"]


@pytest.mark.parametrize("doc", ROWS, ids=lambda doc: doc["question_id"])
@pytest.mark.parametrize("reply", ["", "   ", ".", "a"])
def test_empty_and_one_letter_replies_score_zero(doc, reply):
    # On main "", "   " and "." normalise to "" and matched every row; "a" matched every answer containing the letter a.
    assert _score(doc, reply) == 0.0


@pytest.mark.parametrize("doc", ROWS, ids=lambda doc: doc["question_id"])
def test_listing_every_option_scores_zero(doc):
    assert _score(doc, " ".join(doc["options"])) == 0.0


@pytest.mark.parametrize(
    ("doc", "reply"),
    [
        (ROW_001_1, "Berries or candles"),
        (ROW_471_1, "4 or 9"),
        (ROW_471_1, "14"),  # "4" is not found inside "14"
        (ROW_001_2, "It is a"),  # part of every option
        (ROW_001_2, "Christmas"),  # part of every option
        (ROW_022_1, "About"),  # part of every option
        (ROW_022_1, "5"),  # another option
        (ROW_004_3, "Homo Sapiens"),  # another option, also part of the answer
    ],
)
def test_wrong_and_ambiguous_replies_score_zero(doc, reply):
    assert _score(doc, reply) == 0.0


@pytest.mark.parametrize(
    ("doc", "reply"),
    [
        (ROW_001_1, "Berries"),
        (ROW_001_1, "berries."),
        (ROW_001_1, "The answer is berries."),
        (ROW_471_1, "4"),
        (ROW_471_1, "He wins 4 points on serve."),
        (ROW_001_2, "It is a news report that introduces the history behind Christmas decorations."),
        (ROW_001_2, "A news report"),  # shortened, found only in the answer
        (ROW_004_3, "Homo Sapiens Neanderthalensi"),  # contains another option that is part of the answer
        (ROW_004_3, "Neanderthalensi"),
        (ROW_022_1, "20"),  # a bare number is a shortened answer, though it has no word of 3+ characters
        (ROW_022_1, "20 minutes"),
    ],
)
def test_correct_replies_still_score_one(doc, reply):
    assert _score(doc, reply) == 1.0


def test_score_is_averaged_over_replies():
    assert process_results(ROW_001_1, ["Berries", ""])["acc_score"] == 0.5
    assert process_results(ROW_001_1, [])["acc_score"] == 0.0
