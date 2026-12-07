import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
from loguru import logger

from lmms_eval.evaluator_utils import TaskOutput, consolidate_results
from lmms_eval.tasks.camerabench_vqa import utils
from lmms_eval.utils import handle_non_serializable, load_yaml_config, make_table

YAML_PATH = Path(utils.__file__).with_name("camerabench_vqa.yaml")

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


GROUP_KEYS = ["G_Acc", "Q_Acc", "I_Acc"]


@pytest.mark.parametrize("key", GROUP_KEYS)
def test_limit_trailing_incomplete_group_is_skipped_with_warning(key, warnings_log):
    results = synthetic_results(10, seed=4)  # --limit 10: groups 0 and 1 complete, rows 8-9 left over
    assert AGGREGATORS[key](results) == main_aggregate(results[:8], key, check_length=False)
    assert warnings_log == ["CameraBench VQA: skipped 2 of 10 results in 1 incomplete group(s) of 4; scoring 2 complete group(s)"]


def test_offset_leading_incomplete_group_is_skipped(warnings_log):
    full = synthetic_results(16, seed=5)
    results = full[3:]  # --offset 3: row 3 is alone in group 0, groups 1-3 complete
    expected = utils.get_scores([[r["score"] for r in full[i : i + 4]] for i in (4, 8, 12)])["Q_Acc"]
    assert utils.cambench_aggregate_results_Q_ACC(results) == expected
    assert warnings_log == ["CameraBench VQA: skipped 1 of 13 results in 1 incomplete group(s) of 4; scoring 3 complete group(s)"]


def per_row_accuracy(results):
    """Binary accuracy per row; every group's answers are Yes, No, No, Yes (slot = Index % 4)."""
    return sum(1 for r in results if r["score"] == (1, 0, 0, 1)[int(r["id"]) % 4]) / len(results)


@pytest.mark.parametrize("n_rows", [3, 5, 10, FULL_SPLIT_ROWS - 2])
def test_acc_counts_every_scored_row_including_incomplete_groups(n_rows, warnings_log):
    results = synthetic_results(n_rows, seed=6)
    assert utils.cambench_aggregate_results_ACC(results) == per_row_accuracy(results)
    assert warnings_log == []


def test_limit_5_four_right_one_wrong_gives_acc_0_8():
    responses = ["Yes", "No", "No", "Yes", "No"]  # row 4 expects Yes
    results = [utils.cambench_process_results(doc, [r])["cambench_ACC"] for doc, r in zip(REAL_ROWS, responses)]
    assert utils.cambench_aggregate_results_ACC(results) == 0.8
    assert utils.cambench_aggregate_results_Q_ACC(results) == 1.0  # only group 0 is complete


@pytest.mark.parametrize("key", GROUP_KEYS)
def test_no_complete_group_returns_na_string_with_warning(key, warnings_log):
    assert AGGREGATORS[key](synthetic_results(3)) == "N/A"
    assert warnings_log[-1] == "CameraBench VQA: no complete group of 4 results; group metric is N/A"


def test_acc_with_no_rows_is_na():
    assert utils.cambench_aggregate_results_ACC([]) == "N/A"


def run_evaluator_aggregation(responses):
    """Real yaml metric_list -> TaskOutput aggregation -> consolidate_results; only the Task object is a stand-in."""
    aggregations = {m["metric"]: m["aggregation"] for m in load_yaml_config(str(YAML_PATH))["metric_list"]}
    task = SimpleNamespace(aggregation=lambda: aggregations, higher_is_better=lambda: {m: True for m in aggregations}, args=None)
    task_output = TaskOutput(task=task, task_name="camerabench_vqa", task_config={})
    for doc, response in zip(REAL_ROWS, responses):
        for metric, value in utils.cambench_process_results(doc, [response]).items():
            task_output.sample_metrics[(metric, "none")].append(value)
    task_output.sample_len = len(responses)
    task_output.calculate_aggregate_metric(bootstrap_iters=100000)
    task_output.calculate_clt_aggregate_metric()
    results, _, _, _, num_fewshot, higher_is_better = consolidate_results([task_output])
    return {"results": dict(results), "n-shot": dict(num_fewshot), "higher_is_better": dict(higher_is_better)}


def reject_constant(name):
    raise ValueError(f"invalid JSON constant {name}")


def test_limit_3_results_json_stays_valid_and_table_renders():
    result_dict = run_evaluator_aggregation(["Yes", "No", "No"])
    task_results = result_dict["results"]["camerabench_vqa"]
    assert task_results["cambench_Q_ACC,none"] == "N/A"
    assert task_results["cambench_ACC,none"] == 1.0

    dumped = json.dumps(result_dict, indent=2, default=handle_non_serializable, ensure_ascii=False)
    loaded = json.loads(dumped, parse_constant=reject_constant)
    assert loaded["results"]["camerabench_vqa"]["cambench_Q_ACC,none"] == "N/A"

    table = make_table(result_dict)
    cells = {line.split("|")[4].strip(): line.split("|")[6].strip() for line in table.splitlines() if line.startswith("|camerabench_vqa")}
    assert cells["cambench_Q_ACC"] == "N/A"
    assert float(cells["cambench_ACC"]) == 1.0
    assert "nan" not in table.lower()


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
