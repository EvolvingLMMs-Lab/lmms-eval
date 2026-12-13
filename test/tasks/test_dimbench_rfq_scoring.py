"""DimBench-RFQ hole-table scoring: entries that are not objects count as extra records.

``score_records`` used to drop them before matching, so a junk entry next to a correct hole
did not lower the score, and an empty answer key with only junk entries divided by zero.
"""

import json

from lmms_eval.tasks.dimbench_rfq import utils

HOLE = {"kind": "plain", "count": 2, "dia": 6.6, "thread": None, "depth": "THRU"}


def score(pred, gt):
    return utils.score(f"<answer>{json.dumps(pred)}</answer>", gt, "records")


def test_exact_hole_table_scores_one():
    assert score([HOLE], [HOLE]) == 1.0


def test_non_object_entry_counts_as_an_extra_record():
    assert score([HOLE, "junk"], [HOLE]) == 0.5


def test_empty_key_with_junk_reply_scores_zero_instead_of_raising():
    assert score(["junk", 3], []) == 0.0


def test_empty_key_with_empty_reply_scores_one():
    assert score([], []) == 1.0


def test_each_non_object_entry_lowers_the_score():
    other = dict(HOLE, count=4, dia=9.0)
    assert score([HOLE, other, "junk"], [HOLE, other]) == 2 / 3
    assert score([HOLE, other, "junk", None], [HOLE, other]) == 0.5


def test_only_non_object_entries_against_a_key_scores_zero():
    assert score(["junk", 3], [HOLE]) == 0.0
