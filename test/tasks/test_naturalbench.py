from itertools import chain

import pytest

from lmms_eval.tasks.naturalbench import utils


def _metrics(rows: list[dict]) -> dict[str, float]:
    return {
        "G_Acc": utils.naturalbench_aggregate_results_G_ACC(rows),
        "Q_Acc": utils.naturalbench_aggregate_results_Q_ACC(rows),
        "I_Acc": utils.naturalbench_aggregate_results_I_ACC(rows),
        "Acc": utils.naturalbench_aggregate_results_ACC(rows),
    }


def test_complete_groups_use_original_indices() -> None:
    # A perfect group and one with only the first question correct on both images.
    rows = [{"id": str(i), "score": score} for i, score in zip([4, 5, 6, 7, 12, 13, 14, 15], [1, 0, 0, 1, 1, 0, 1, 0])]
    expected = {"G_Acc": 0.5, "Q_Acc": 0.75, "I_Acc": 0.5, "Acc": 0.75}
    assert _metrics(rows) == expected
    assert _metrics(rows[::2] + rows[1::2]) == expected


def test_full_split_in_rank_order_matches_original_scoring() -> None:
    groups = [[1, 0, 0, 1], [0, 0, 1, -1]] * 950
    rows = [{"id": i, "score": score} for i, score in enumerate(chain.from_iterable(groups))]
    assert _metrics(rows[::2] + rows[1::2]) == _metrics(rows) == utils.get_scores(groups)


def test_limit_that_stops_inside_a_group_scores_the_complete_groups() -> None:
    # --limit 6 gives one whole group and half of the next one: the whole group is scored, the half group is skipped.
    rows = [{"id": i, "score": score} for i, score in enumerate([1, 0, 0, 1, 1, 1])]
    assert _metrics(rows) == {"G_Acc": 1.0, "Q_Acc": 1.0, "I_Acc": 1.0, "Acc": 1.0}
    assert _metrics(rows[::-1]) == _metrics(rows)


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("The image shows a sphinx sculpture facing left. The answer is B.", 0),
        ("The image shows a cat. The answer is A.", 1),
        ("It is a cat. **Answer: B**", 0),
        ("The image shows a red car. The correct option is B.", 0),
        ("A", 1),
        ("B", 0),
        ("Answer: B", 0),
    ],
)
def test_multiple_choice_reads_stated_answer_before_article(reply: str, expected: int) -> None:
    assert utils.extract_answer(reply, task_type="multiple_choice") == expected


@pytest.mark.parametrize("indices", [[], [0, 1, 2], [1, 2, 3, 4], [0, 1, 2, 2], [0, 1, 2, 3] * 2, [-4, -3, -2, -1]])
def test_rejects_invalid_groups(indices: list[int]) -> None:
    with pytest.raises(ValueError, match="NaturalBench"):
        utils.naturalbench_aggregate_results_ACC([{"id": i, "score": 1} for i in indices])
