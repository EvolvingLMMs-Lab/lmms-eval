import random
from types import SimpleNamespace

import pytest
from loguru import logger

from lmms_eval.api.metrics import aggregate_subtask_metrics
from lmms_eval.api.task import ConfigurableTask
from lmms_eval.tasks.mvbench.utils import (
    mcq_acc,
    mvbench_aggregate_results,
    mvbench_process_results,
)


@pytest.mark.parametrize(
    ("pred", "gt", "expected_score"),
    [
        # Bare option letters (case-insensitive)
        ("A", "A", 1),
        ("b", "B", 1),
        ("C", "c", 1),
        ("d", "D", 1),
        ("E", "e", 1),
        ("B", "A", 0),
        # Formatted option letters
        ("A. running", "A", 1),
        ("B. jumping", "B", 1),
        ("(C)", "C", 1),
        ("The answer is B.", "B", 1),
        # Truncated or prose response containing the English article "a" (#1694)
        (
            "Looking at the sequence of images, I can see a person's hand appearing in",
            "B",
            0,
        ),
        (
            "Looking at the sequence of images, I can see a person's hand appearing in",
            "A",
            0,
        ),
        # Sentence that starts with the article "A" (capital) is not option A
        ("A person walks into the room", "A", 0),
        ("A cat sits on a table", "A", 0),
        ("a person", "A", 0),
        # Uppercase B-E in prose is still read
        ("I can see a B", "B", 1),
        # Sentence containing article "a" before the actual answer letter
        (
            "I see a cat in the video, so the answer is B.",
            "B",
            1,
        ),
    ],
)
def test_mcq_acc(pred, gt, expected_score):
    assert mcq_acc(gt, pred) == expected_score


def _main_mvbench_aggregate_results(results):
    # mvbench_aggregate_results as of 096b2490 (before blank replies counted), kept to check that
    # results without blank replies still score exactly the same.
    total_answered = 0
    total_correct = 0
    for result in results:
        if result["pred_answer"] != "":
            total_answered += 1
            total_correct += result["score"]

    return 100 * total_correct / total_answered if total_answered > 0 else 0


DOC = {"candidates": ["running", "jumping", "sitting", "standing"], "answer": "running"}


def _score(replies, doc=DOC):
    # ConfigurableTask.process_results strips each generate_until reply (None becomes "") before
    # calling the task's process_results; run that real method with only the config it reads.
    task = SimpleNamespace(OUTPUT_TYPE="generate_until", config=SimpleNamespace(process_results=mvbench_process_results, generation_kwargs={}))
    return [ConfigurableTask.process_results(task, doc, [reply])["mvbench_accuracy"] for reply in replies]


def test_blank_replies_count_as_wrong():
    results = _score(["A", "", "   ", "\n", None])

    assert [result["pred_answer"] for result in results] == ["A", "", "", "", ""]
    assert mvbench_aggregate_results(results) == 20.0


def test_one_correct_and_two_blank_replies_score_a_third():
    assert mvbench_aggregate_results(_score(["A", "", ""])) == 100 / 3


def test_blank_replies_are_logged_with_counts():
    messages = []
    handle = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        mvbench_aggregate_results(_score(["A", "", "B"]))
    finally:
        logger.remove(handle)

    assert any("1 of 3 replies are blank" in message for message in messages)


def test_well_formed_replies_keep_their_score():
    replies = ["A", "(A) running", "A. running", "The answer is A.", "B", "(C) sitting", "D. standing"]
    results = _score(replies)

    assert [result["score"] for result in results] == [1, 1, 1, 1, 0, 0, 0]
    assert mvbench_aggregate_results(results) == 100 * 4 / 7


def test_empty_result_list_scores_zero():
    assert mvbench_aggregate_results([]) == 0


def test_full_run_without_blanks_matches_main():
    # MVBench has 20 subtasks of 200 questions; build a full-size run with no blank replies.
    rng = random.Random(0)
    replies_pool = ["A", "B", "C", "D", "(A) running", "B. jumping", "The answer is C.", "I see a person, so D"]
    subtask_scores = []
    for _ in range(20):
        results = []
        for _ in range(200):
            candidates = ["running", "jumping", "sitting", "standing"]
            doc = {"candidates": candidates, "answer": rng.choice(candidates)}
            results += _score([rng.choice(replies_pool)], doc)
        new, old = mvbench_aggregate_results(results), _main_mvbench_aggregate_results(results)
        assert new == old and type(new) is type(old)
        subtask_scores.append((new, old))

    sizes = [200] * 20
    assert aggregate_subtask_metrics([new for new, _ in subtask_scores], sizes) == aggregate_subtask_metrics([old for _, old in subtask_scores], sizes)


def test_group_score_counts_blank_replies():
    # The mvbench group weights each subtask by its number of samples, blanks included.
    first = _score(["A", "", "", ""])  # 1 of 4
    second = _score(["A", "A", "B", "C"])  # 2 of 4
    group = aggregate_subtask_metrics([mvbench_aggregate_results(first), mvbench_aggregate_results(second)], [4, 4])

    assert group == 100 * 3 / 8
