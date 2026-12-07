import math
import random

import pytest
from loguru import logger

from lmms_eval.tasks.camerabench_vqa import utils

# Rows 0-7 of chancharikm/camerabench_vqa_lmms_eval (test.csv, revision 903ef106).
# The split has 14,172 rows = 3,543 groups of four consecutive Index values:
# (q0, v0) Yes, (q0, v1) No, (q1, v0) No, (q1, v1) Yes.
REAL_ROWS = [
    {"Index": 0, "Video": "videos/5454.1.13.mp4", "Question": "Is the camera completely still without any visible movement?", "Answer": "Yes"},
    {"Index": 1, "Video": "videos/0OFBj7EjZ-g.0.7.mp4", "Question": "Is the camera completely still without any visible movement?", "Answer": "No"},
    {"Index": 2, "Video": "videos/5454.1.13.mp4", "Question": "Is the camera not completely still and shows visible movement?", "Answer": "No"},
    {"Index": 3, "Video": "videos/0OFBj7EjZ-g.0.7.mp4", "Question": "Is the camera not completely still and shows visible movement?", "Answer": "Yes"},
    {"Index": 4, "Video": "videos/5qKYrajRNwo.2.4.mp4", "Question": "Is the camera completely still without any visible movement?", "Answer": "Yes"},
    {"Index": 5, "Video": "videos/016570694b24f7fefbc284e65d330e11e053542bd6ae8c24194ac0823b82c1eb.1.mp4", "Question": "Is the camera completely still without any visible movement?", "Answer": "No"},
    {"Index": 6, "Video": "videos/5qKYrajRNwo.2.4.mp4", "Question": "Is the camera not completely still and shows visible movement?", "Answer": "No"},
    {"Index": 7, "Video": "videos/016570694b24f7fefbc284e65d330e11e053542bd6ae8c24194ac0823b82c1eb.1.mp4", "Question": "Is the camera not completely still and shows visible movement?", "Answer": "Yes"},
]
FULL_SPLIT_ROWS = 14172

AGGREGATORS = {
    "G_Acc": utils.cambench_aggregate_results_G_ACC,
    "Q_Acc": utils.cambench_aggregate_results_Q_ACC,
    "I_Acc": utils.cambench_aggregate_results_I_ACC,
    "Acc": utils.cambench_aggregate_results_ACC,
}


def main_aggregate(results, key, check_length=True):
    """Aggregation body from main (096b2490), shared by all four functions there."""
    if check_length:
        assert len(results) == 1900 * 4
    answers = {}
    number_answered_samples = len(results) // 4
    for i in range(number_answered_samples):
        assert int(results[i * 4]["id"]) == i * 4
        assert int(results[i * 4 + 1]["id"]) == i * 4 + 1
        assert int(results[i * 4 + 2]["id"]) == i * 4 + 2
        assert int(results[i * 4 + 3]["id"]) == i * 4 + 3
        answers[i] = {"q0_i0": results[i * 4]["score"], "q0_i1": results[i * 4 + 1]["score"], "q1_i0": results[i * 4 + 2]["score"], "q1_i1": results[i * 4 + 3]["score"]}
    return utils.get_scores(answers)[key]


def synthetic_results(n, seed=0):
    """Ordered results as process_results emits them: one per row, scores 1 / 0 / -1 (no answer)."""
    rng = random.Random(seed)
    return [{"id": i, "score": rng.choice([1, 1, 0, 0, -1])} for i in range(n)]


@pytest.fixture
def warnings_log():
    messages = []
    sink_id = logger.add(lambda message: messages.append(message.record["message"]), level="WARNING")
    yield messages
    logger.remove(sink_id)


@pytest.mark.parametrize("key", list(AGGREGATORS))
def test_7600_ordered_results_bit_identical_to_main(key, warnings_log):
    results = synthetic_results(1900 * 4, seed=1)
    assert AGGREGATORS[key](results) == main_aggregate(results, key)
    assert warnings_log == []


@pytest.mark.parametrize("key", list(AGGREGATORS))
def test_full_14172_row_split_scores_every_group(key, warnings_log):
    results = synthetic_results(FULL_SPLIT_ROWS, seed=2)
    # main asserts len(results) == 7600 and crashes here; its per-group logic is otherwise unchanged.
    with pytest.raises(AssertionError):
        main_aggregate(results, key)
    assert AGGREGATORS[key](results) == main_aggregate(results, key, check_length=False)
    assert warnings_log == []


@pytest.mark.parametrize("key", list(AGGREGATORS))
def test_rank_interleaved_order_gives_same_score(key):
    # With N ranks the evaluator shards docs by stride and chains rank outputs, so results are not in Index order.
    results = synthetic_results(FULL_SPLIT_ROWS, seed=3)
    world_size = 3
    gathered = [r for rank in range(world_size) for r in results[rank::world_size]]
    assert AGGREGATORS[key](gathered) == AGGREGATORS[key](results)


@pytest.mark.parametrize("key", list(AGGREGATORS))
def test_limit_trailing_incomplete_group_is_skipped_with_warning(key, warnings_log):
    results = synthetic_results(10, seed=4)  # --limit 10: groups 0 and 1 complete, rows 8-9 left over
    assert AGGREGATORS[key](results) == main_aggregate(results[:8], key, check_length=False)
    assert warnings_log == ["CameraBench VQA: skipped 2 of 10 results in 1 incomplete group(s) of 4; scoring 2 complete group(s)"]


def test_offset_leading_incomplete_group_is_skipped(warnings_log):
    full = synthetic_results(16, seed=5)
    results = full[3:]  # --offset 3: row 3 is alone in group 0, groups 1-3 complete
    expected = utils.get_scores([[r["score"] for r in full[i : i + 4]] for i in (4, 8, 12)])["Acc"]
    assert utils.cambench_aggregate_results_ACC(results) == expected
    assert warnings_log == ["CameraBench VQA: skipped 1 of 13 results in 1 incomplete group(s) of 4; scoring 3 complete group(s)"]


def test_no_complete_group_returns_nan_with_warning(warnings_log):
    assert math.isnan(utils.cambench_aggregate_results_Q_ACC(synthetic_results(3)))
    assert warnings_log[-1] == "CameraBench VQA: no complete group of 4 results; returning NaN"


def test_duplicate_index_raises():
    results = synthetic_results(8)
    results.append(dict(results[5]))
    with pytest.raises(ValueError, match="1 duplicate Index"):
        utils.cambench_aggregate_results_ACC(results)


@pytest.mark.parametrize(
    "responses",
    [
        ["Yes", "No", "No", "Yes"],
        ["Yes.", "No.", "no", "YES"],
        ["Yes, the camera is still.", "No, it moves.", "No", "Yes, it moves."],
    ],
)
def test_well_formed_correct_answers_keep_full_score(responses, warnings_log):
    results_per_metric = {}
    for doc, response in zip(REAL_ROWS, responses * 2):
        for metric, value in utils.cambench_process_results(doc, [response]).items():
            results_per_metric.setdefault(metric, []).append(value)
    scores = {
        "G_Acc": utils.cambench_aggregate_results_G_ACC(results_per_metric["cambench_G_ACC"]),
        "Q_Acc": utils.cambench_aggregate_results_Q_ACC(results_per_metric["cambench_Q_ACC"]),
        "I_Acc": utils.cambench_aggregate_results_I_ACC(results_per_metric["cambench_I_ACC"]),
        "Acc": utils.cambench_aggregate_results_ACC(results_per_metric["cambench_ACC"]),
    }
    assert scores == {"G_Acc": 1.0, "Q_Acc": 1.0, "I_Acc": 1.0, "Acc": 1.0}
    assert warnings_log == []


def test_always_yes_model_scores_half_acc_and_zero_group():
    results = [utils.cambench_process_results(doc, ["Yes"])["cambench_ACC"] for doc in REAL_ROWS]
    assert utils.cambench_aggregate_results_ACC(results) == 0.5
    assert utils.cambench_aggregate_results_Q_ACC(results) == 0.0
    assert utils.cambench_aggregate_results_I_ACC(results) == 0.0
    assert utils.cambench_aggregate_results_G_ACC(results) == 0.0
