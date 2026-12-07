"""WeMath aggregation on full and partial result sets.

The synthetic split mirrors We-Math/We-Math testmini: 165 three-step problems
(4 rows each) followed by 360 two-step problems (3 rows each), 1740 rows in the
order the dataset stores them, so ``docs[:n]`` is what ``--limit n`` evaluates.
"""

import random

import pandas as pd
import pytest
from loguru import logger

from lmms_eval.tasks.wemath import wemath_utils
from lmms_eval.tasks.wemath.reasoning import utils

N_3STEPS = 165
N_2STEPS = 360


def _docs():
    docs = []
    for steps, count in ((3, N_3STEPS), (2, N_2STEPS)):
        for i in range(1, count + 1):
            parts = [str(n) for n in range(1, steps + 1)] + ["multi"]
            for number, part in enumerate(parts, start=1):
                docs.append(
                    {
                        "ID": f"{steps}steps_{i}",
                        "split": "testmini",
                        "knowledge concept": "concept",
                        "question": f"question {steps}-{i}-{part}",
                        "option": "A. 1;B. 2;C. 3;D. 4;E. No correct answer",
                        "answer": "ABCD"[(i + number) % 4],
                        "key": f"{steps}steps_{part}",
                        "question number": number,
                        "knowledge concept description": "description",
                    }
                )
    return docs


DOCS = _docs()


def _right(doc):
    return f"<think>reasoning</think><answer>{doc['answer']}</answer>"


def _wrong(doc):
    return "<think>reasoning</think><answer>E</answer>"


def _results(docs, correct):
    """Score each doc with the real process_results; ``correct(doc)`` picks the response."""
    return [utils.wemath_reasoning_process_results(doc, [_right(doc) if correct(doc) else _wrong(doc)])["wemath_loose"] for doc in docs]


def _random(seed, p):
    rng = random.Random(seed)
    return lambda doc: rng.random() < p


@pytest.fixture
def warnings():
    messages = []
    handler_id = logger.add(lambda message: messages.append(message.record["message"]), level="WARNING")
    yield messages
    logger.remove(handler_id)


def _main_compute_final_scores(metrics, total_count):
    # compute_final_scores as of 096b2490 (before the zero-denominator guard).
    total_counts = {
        "InadequateGeneralization": len(metrics["steps2_filtered_rows_2"]) + len(metrics["steps3_filtered_rows_2"]),
        "InsufficientKnowledge": len(metrics["steps2_filtered_rows_3"]) + len(metrics["steps3_filtered_rows_3"]),
        "CompleteMastery_loose": len(metrics["steps2_filtered_rows_4_loose"]) + len(metrics["steps3_filtered_rows_4_loose"]),
        "CompleteMastery_strict": len(metrics["steps2_filtered_rows_4_strict"]) + len(metrics["steps3_filtered_rows_4_strict"]),
        "RoteMemorization_loose": len(metrics["steps2_filtered_rows_1_loose"]) + len(metrics["steps3_filtered_rows_1_loose"]),
        "RoteMemorization_strict": len(metrics["steps2_filtered_rows_1_strict"]) + len(metrics["steps3_filtered_rows_1_strict"]),
    }
    rates = {
        "InadequateGeneralization_rate": "{:.2%}".format(total_counts["InadequateGeneralization"] / total_count),
        "InsufficientKnowledge_rate": "{:.2%}".format(total_counts["InsufficientKnowledge"] / total_count),
        "CompleteMastery_loose_rate": "{:.2%}".format(total_counts["CompleteMastery_loose"] / total_count),
        "CompleteMastery_strict_rate": "{:.2%}".format(total_counts["CompleteMastery_strict"] / total_count),
        "RoteMemorization_loose_rate": "{:.2%}".format(total_counts["RoteMemorization_loose"] / (total_counts["CompleteMastery_loose"] + total_counts["RoteMemorization_loose"])),
        "RoteMemorization_strict_rate": "{:.2%}".format(total_counts["RoteMemorization_strict"] / (total_counts["CompleteMastery_strict"] + total_counts["RoteMemorization_strict"])),
    }
    return total_counts, rates


def _metrics(results):
    data = pd.DataFrame(results)
    data["joker"] = data["acc_score"] == 1.0
    merged_2steps = wemath_utils.process_steps_data(data[data["key"].str.contains("2steps")], 2)
    merged_3steps = wemath_utils.process_steps_data(data[data["key"].str.contains("3steps")], 3)
    return wemath_utils.calculate_metrics(merged_2steps, merged_3steps)


@pytest.mark.parametrize(
    "correct",
    [lambda doc: True, lambda doc: doc["key"].endswith("multi"), _random(0, 0.5), _random(1, 0.8), _random(2, 0.2), _random(3, 0.05)],
    ids=["all-right", "only-multi-right", "random-50", "random-80", "random-20", "random-5"],
)
def test_full_split_matches_main(correct, warnings):
    results = _results(DOCS, correct)
    assert len(results) == 1740
    metrics = _metrics(results)

    main_counts, main_rates = _main_compute_final_scores(metrics, total_count=525)
    counts, rates = wemath_utils.compute_final_scores(metrics, total_count=525)
    main_row = wemath_utils.update_main_results_df(main_counts, main_rates)

    assert (counts, rates) == (main_counts, main_rates)
    assert wemath_utils.update_main_results_df(counts, rates) == main_row
    assert utils.wemath_aggregate_results_loose(results) == main_row["Score (Loose)"]
    assert utils.wemath_aggregate_results_strict(results) == main_row["Score (Strict)"]
    assert warnings == []


@pytest.mark.parametrize(
    ("correct", "expected"),
    [(lambda doc: False, "0.00%"), (lambda doc: not doc["key"].endswith("multi"), "50.00%")],
    ids=["all-wrong", "only-steps-right"],
)
def test_full_split_without_a_right_multi_step_answer_still_scores(correct, expected, warnings):
    # Main raised ZeroDivisionError here: the rote memorization rate is taken
    # over the multi-step questions answered correctly, and there are none.
    results = _results(DOCS, correct)

    assert utils.wemath_aggregate_results_loose(results) == expected
    assert utils.wemath_aggregate_results_strict(results) == expected

    counts, rates = wemath_utils.compute_final_scores(_metrics(results), total_count=525)
    assert counts["CompleteMastery_loose"] + counts["RoteMemorization_loose"] == 0
    assert rates["RoteMemorization_loose_rate"] == "N/A"
    assert rates["RoteMemorization_strict_rate"] == "N/A"
    assert any("RoteMemorization_loose_rate is N/A" in message for message in warnings)
    assert any("RoteMemorization_strict_rate is N/A" in message for message in warnings)


@pytest.mark.parametrize("limit", [1, 3, 5, 10, 100])
@pytest.mark.parametrize("correct", [lambda doc: True, lambda doc: False], ids=["right", "wrong"])
def test_limit_runs_aggregate_and_warn_the_score_is_partial(limit, correct, warnings):
    results = _results(DOCS[:limit], correct)

    assert utils.wemath_aggregate_results_loose(results).endswith("%")
    assert utils.wemath_aggregate_results_strict(results).endswith("%")
    assert any(f"WeMath: {limit} of 1740 testmini rows" in message for message in warnings)


def test_two_step_only_subset_aggregates():
    results = _results(DOCS[4 * N_3STEPS : 4 * N_3STEPS + 9], lambda doc: False)

    assert utils.wemath_aggregate_results_loose(results) == "{:.2%}".format((525 - 3) / 525)


def test_right_multi_step_answer_keeps_its_rates(warnings):
    # One three-step problem with every step and the composite question right.
    results = _results(DOCS[:4], lambda doc: True)
    counts, rates = wemath_utils.compute_final_scores(_metrics(results), total_count=525)

    assert counts["CompleteMastery_strict"] == 1
    assert rates["RoteMemorization_loose_rate"] == "0.00%"
    assert rates["RoteMemorization_strict_rate"] == "0.00%"
    assert utils.wemath_aggregate_results_strict(results) == "100.00%"
    assert not any("is N/A" in message for message in warnings)


def test_right_composite_with_wrong_step_is_rote_memorization():
    # Composite right, one step wrong: strict rote memorization, as on main.
    results = _results(DOCS[:4], lambda doc: doc["key"] != "3steps_2")
    counts, rates = wemath_utils.compute_final_scores(_metrics(results), total_count=525)

    assert counts["RoteMemorization_strict"] == 1
    assert rates["RoteMemorization_strict_rate"] == "100.00%"
    assert rates["RoteMemorization_loose_rate"] == "0.00%"
    assert utils.wemath_aggregate_results_strict(results) == "{:.2%}".format(524 / 525)


def test_offset_run_with_a_right_composite_names_what_is_zero(warnings):
    # --offset 3 --limit 1: only the composite row of the first three-step
    # problem, answered correctly. The join starts from the first step row,
    # which the slice skips, so the composite is never classified.
    results = _results(DOCS[3:4], lambda doc: True)
    assert [(row["key"], row["acc_score"]) for row in results] == [("3steps_multi", 1.0)]

    assert utils.wemath_aggregate_results_loose(results) == "100.00%"
    assert utils.wemath_aggregate_results_strict(results) == "100.00%"

    assert not any("answered correctly" in message for message in warnings)
    assert any("CompleteMastery_strict + RoteMemorization_strict = 0" in message for message in warnings)
    assert any("1 of 1740 testmini rows" in message and "--offset" in message for message in warnings)
