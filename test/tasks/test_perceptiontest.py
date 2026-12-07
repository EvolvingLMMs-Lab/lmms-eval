import random
import re
from pathlib import Path
from unittest.mock import Mock

import datasets
import pytest

import lmms_eval
from lmms_eval.api.task import ConfigurableTask
from lmms_eval.evaluator_utils import TaskOutput
from lmms_eval.tasks.perceptiontest.val import utils
from lmms_eval.utils import load_yaml_config

VAL_DIR = Path(lmms_eval.__file__).parent / "tasks/perceptiontest/val"
FULL_SPLIT_SIZE = 19140  # rows in lmms-eval/PerceptionTest_Val mc_question_val/validation

# First rows of lmms-eval/PerceptionTest_Val (mc_question_val, validation); answer_id is a string.
REAL_ROWS = [
    {
        "video_name": "video_10909",
        "question": "Is the camera moving or static?",
        "question_id": "0",
        "options": ["I don't know", "moving", "static or shaking"],
        "answer_id": "2",
        "area": "physics",
        "reasoning": "descriptive",
        "tag": ["motion"],
    },
    {
        "video_name": "video_10909",
        "question": "Where is the person?",
        "question_id": "1",
        "options": ["Indoors in the kitchen", "Outdoors", "Indoors in the living room or bedroom"],
        "answer_id": "2",
        "area": "semantics",
        "reasoning": "descriptive",
        "tag": ["place recognition"],
    },
    {
        "video_name": "video_8913",
        "question": "How many times did the person launch the object on the slanted plane?",
        "question_id": "1",
        "options": ["2", "3", "6"],
        "answer_id": "1",
        "area": "abstraction",
        "reasoning": "descriptive",
        "tag": ["action counting"],
    },
]


# Copied verbatim from 096b2490:lmms_eval/tasks/perceptiontest/val/utils.py (main before this fix).
def main_aggregate_accuracy(results, args):
    yes_count = 0

    # results is a list of dict
    for answer_dict in results:
        if answer_dict["correct"] == 1:
            yes_count = yes_count + 1

    accuracy = yes_count / len(results)

    return accuracy


def main_process_results_mc(doc, result):
    pred = result[0].strip()  # raw text prediction

    # Use regex to match A, B, C, or D
    match = re.search(r"\b([A-D])\b", pred)

    if match:
        pred = match.group(1)  # Extract the matched letter
        pred = pred.upper()
    else:
        pred = ""  # Set to empty string if no match found

    # Map the prediction to an index
    pred_to_index = {"A": 0, "B": 1, "C": 2, "D": 3}
    index = pred_to_index.get(pred, -1)  # Default to -1 if the prediction is not found

    correct = 1 if index == int(doc["answer_id"]) else 0

    return {
        "accuracy": {
            "video_name": doc["video_name"],
            "question": doc["question"],
            "pred_id": index,
            "answer_id": doc["answer_id"],
            "correct": correct,
        }
    }


# Copied verbatim from 400392a1:lmms_eval/tasks/perceptiontest/val/utils.py (mcppl scoring before the finite-loss check).
def previous_process_results_mc_ppl(doc, result):
    # Initialize minimum value and index
    min_value = float("inf")
    min_index = -1

    # Iterate through the results to find the index of the lowest value
    for i, (value, _) in enumerate(result):
        if value < min_value:
            min_value = value
            min_index = i

    # answer_id is a string ("0".."2") in lmms-eval/PerceptionTest_Val
    correct = 1 if min_index == int(doc["answer_id"]) else 0

    # Return the result with the index of the lowest value
    return {
        "accuracy": {
            "video_name": doc["video_name"],
            "question": doc["question"],
            "question_id": doc["question_id"],
            "pred_id": min_index,
            "answer_id": doc["answer_id"],
            "area": doc["area"],
            "reasoning": doc["reasoning"],
            "tag": doc["tag"],
            "correct": correct,
        }
    }


def synthetic_rows(n):
    return [
        {
            "video_name": f"video_{i // 5}",
            "question": f"Question {i}?",
            "question_id": str(i % 5),
            "options": ["first", "second", "third"],
            "answer_id": str(i % 3),
            "area": "physics",
            "reasoning": "descriptive",
            "tag": ["motion"],
        }
        for i in range(n)
    ]


def make_task(monkeypatch, yaml_name, rows):
    """Build the real task from its yaml; only the Hugging Face download is replaced by in-memory rows."""

    def download(task, kwargs=None):
        task.dataset = datasets.DatasetDict(validation=datasets.Dataset.from_list(rows))
        task.dataset_no_image = task.dataset

    monkeypatch.setattr(ConfigurableTask, "download", download)
    task = ConfigurableTask(config=load_yaml_config(str(VAL_DIR / yaml_name)))
    task.args = None  # evaluator.py sets task.args = cli_args before aggregation
    return task


def score(task, responses):
    """Run the evaluator's per-doc process_results and TaskOutput aggregation."""
    output = TaskOutput(task=task, task_name=task.config.task)
    for doc, response in zip(task.dataset["validation"], responses):
        for metric, value in task.process_results(doc, response).items():
            output.sample_metrics[(metric, "none")].append(value)
    output.calculate_aggregate_metric(bootstrap_iters=0)
    return output


def test_mcppl_aggregates_real_rows_through_task(monkeypatch):
    task = make_task(monkeypatch, "perceptiontest_mcppl.yaml", REAL_ROWS)
    # Per-option (loss, is_greedy) as the loglikelihood backends return; the lowest loss is the prediction.
    responses = [
        [(2.0, False), (1.5, False), (0.3, True)],  # picks 2, gold "2"
        [(0.4, True), (1.0, False), (2.0, False)],  # picks 0, gold "2"
        [(1.1, False), (0.2, True), (0.9, False)],  # picks 1, gold "1"
    ]
    output = score(task, responses)
    records = output.sample_metrics[("accuracy", "none")]
    assert [(r["pred_id"], r["correct"]) for r in records] == [(2, 1), (0, 0), (1, 1)]
    assert output.agg_metrics["accuracy,none"] == 2 / 3


def test_mcppl_full_split_matches_main_aggregation(monkeypatch):
    rows = synthetic_rows(FULL_SPLIT_SIZE)
    rng = random.Random(0)
    responses = [[(rng.random(), False) for _ in row["options"]] for row in rows]
    task = make_task(monkeypatch, "perceptiontest_mcppl.yaml", rows)
    output = score(task, responses)
    records = output.sample_metrics[("accuracy", "none")]

    assert len(records) == FULL_SPLIT_SIZE
    expected_correct = sum(min(range(3), key=lambda i: losses[i][0]) == int(row["answer_id"]) for row, losses in zip(rows, responses))
    assert sum(r["correct"] for r in records) == expected_correct
    assert output.agg_metrics["accuracy,none"] == main_aggregate_accuracy(records, None) == expected_correct / FULL_SPLIT_SIZE


def test_mc_full_split_is_unchanged_from_main(monkeypatch):
    rows = synthetic_rows(FULL_SPLIT_SIZE)
    answers = ["A", "B", "C", "The answer is C.", "", "D"]
    responses = [[answers[i % len(answers)]] for i in range(FULL_SPLIT_SIZE)]
    task = make_task(monkeypatch, "perceptiontest_mc.yaml", rows)
    output = score(task, responses)

    main_records = [main_process_results_mc(row, response)["accuracy"] for row, response in zip(rows, responses)]
    assert output.sample_metrics[("accuracy", "none")] == main_records
    assert output.agg_metrics["accuracy,none"] == main_aggregate_accuracy(main_records, None)


@pytest.mark.parametrize("answer_id", ["2", 2], ids=["str", "int"])
def test_well_formed_answers_keep_their_score(answer_id):
    doc = {**REAL_ROWS[0], "answer_id": answer_id}
    mcppl = utils.perceptiontest_val_process_results_mc_ppl(doc, [(2.0, False), (1.5, False), (0.3, True)])["accuracy"]
    mc = utils.perceptiontest_val_process_results_mc(doc, ["C"])["accuracy"]
    assert mcppl["correct"] == mc["correct"] == 1
    assert utils.perceptiontest_val_aggregate_accuracy([mcppl, mc], None) == 1.0


def test_mcppl_record_keeps_existing_fields():
    record = utils.perceptiontest_val_process_results_mc_ppl(REAL_ROWS[1], [(0.4, True), (1.0, False), (2.0, False)])["accuracy"]
    assert record == {
        "video_name": "video_10909",
        "question": "Where is the person?",
        "question_id": "1",
        "pred_id": 0,
        "answer_id": "2",
        "area": "semantics",
        "reasoning": "descriptive",
        "tag": ["place recognition"],
        "correct": 0,
    }


def patch_logger(monkeypatch, task):
    """load_yaml_config imports utils.py by path, so patch the logger the task's own process_results sees."""
    logger = Mock()
    monkeypatch.setitem(task.config.process_results.__globals__, "eval_logger", logger)
    return logger


NAN = float("nan")
INF = float("inf")


@pytest.mark.parametrize(
    "row, losses, expected_warning",
    [
        # Reviewer's row: gold "2"; option 0 was never compared, yet 400392a1 credited option 2.
        (REAL_ROWS[0], [NAN, 2.0, 0.3], "3 option results for 3 options, 1 non-finite"),
        (REAL_ROWS[0], [NAN, NAN, NAN], "3 option results for 3 options, 3 non-finite"),
        (REAL_ROWS[0], [0.5, 1.0, -INF], "3 option results for 3 options, 1 non-finite"),
        # Gold "1": too few / too many option results would otherwise still pick option 1.
        (REAL_ROWS[2], [0.9, 0.2], "2 option results for 3 options, 0 non-finite"),
        (REAL_ROWS[2], [0.9, 0.2, 0.5, 0.7], "4 option results for 3 options, 0 non-finite"),
    ],
    ids=["nan_option", "all_nan", "neg_inf_at_gold", "too_few_results", "too_many_results"],
)
def test_mcppl_incomplete_comparison_scores_wrong_and_warns(monkeypatch, row, losses, expected_warning):
    task = make_task(monkeypatch, "perceptiontest_mcppl.yaml", [row])
    logger = patch_logger(monkeypatch, task)
    output = score(task, [[(loss, False) for loss in losses]])

    [record] = output.sample_metrics[("accuracy", "none")]
    assert (record["pred_id"], record["correct"]) == (-1, 0)
    assert output.agg_metrics["accuracy,none"] == 0.0
    logger.warning.assert_called_once()
    message = logger.warning.call_args.args[0]
    assert expected_warning in message
    assert row["video_name"] in message and f"question_id={row['question_id']}" in message


def test_mcppl_finite_losses_score_as_before(monkeypatch):
    rows = synthetic_rows(FULL_SPLIT_SIZE)
    rng = random.Random(1)
    # One decimal place so many rows have tied minima; ties must still go to the first lowest option.
    responses = [[(round(rng.uniform(0.0, 3.0), 1), False) for _ in row["options"]] for row in rows]
    task = make_task(monkeypatch, "perceptiontest_mcppl.yaml", rows)
    logger = patch_logger(monkeypatch, task)
    output = score(task, responses)

    previous = [previous_process_results_mc_ppl(row, response)["accuracy"] for row, response in zip(rows, responses)]
    assert output.sample_metrics[("accuracy", "none")] == previous
    assert output.agg_metrics["accuracy,none"] == main_aggregate_accuracy(previous, None)
    logger.warning.assert_not_called()
