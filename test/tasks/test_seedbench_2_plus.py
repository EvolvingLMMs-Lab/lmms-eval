"""SEED-Bench-2-Plus scores the option a reply states, not the reply's first character."""

import pytest

from lmms_eval.tasks.seedbench_2_plus.utils import seed_aggregation_result, seed_process_result

METRICS = ["seedbench_2_plus_Chart", "seedbench_2_plus_Map", "seedbench_2_plus_Web", "seedbench_2_plus_all"]


def _doc(answer, image_type="chart", question_id=0):
    return {"answer": answer, "question_image_type": image_type, "question_id": question_id}


def _score(answer, reply, image_type="chart"):
    """Run process_results and the yaml aggregation for every metric the doc reaches."""
    results = seed_process_result(_doc(answer, image_type), [reply])
    return {metric: seed_aggregation_result([value]) for metric, value in results.items()}


@pytest.mark.parametrize(
    ("reply", "selected"),
    [
        ("Based on the chart, the answer is C.", "C"),  # was read as "B"
        ("(B)", "B"),  # was read as "("
        ("The answer is B.", "B"),  # was read as "T"
        ("Answer: D", "D"),  # was read as "A"
        ("**C**", "C"),  # was read as "*"
    ],
)
def test_stated_option_is_scored(reply, selected):
    for gold in "ABCD":
        expected = 1.0 if gold == selected else 0.0
        assert _score(gold, reply) == {"seedbench_2_plus_Chart": expected, "seedbench_2_plus_all": expected}, (reply, gold)


@pytest.mark.parametrize("reply", ["A", "B", "C", "D", "b", " C ", "D.", "B. Shanghai"])
def test_well_formed_answer_keeps_its_score(reply):
    letter = reply.strip()[0].upper()
    for gold in "ABCD":
        expected = 1.0 if gold == letter else 0.0
        assert _score(gold, reply) == {"seedbench_2_plus_Chart": expected, "seedbench_2_plus_all": expected}, (reply, gold)


@pytest.mark.parametrize("image_type", ["chart", "map", "web"])
def test_type_metric_and_all_metric_read_the_same_prediction(image_type):
    results = seed_process_result(_doc("C", image_type), ["Based on the chart, the answer is C."])
    assert set(results) == {f"seedbench_2_plus_{image_type.capitalize()}", "seedbench_2_plus_all"}
    assert set(results) <= set(METRICS)
    assert [value["pred"] for value in results.values()] == ["C", "C"]


def test_constant_reply_scores_only_the_docs_whose_gold_it_states():
    # Gold letters of 20 docs; a server that always answers C used to be credited on the 8 gold-B docs.
    golds = "B" * 8 + "C" * 3 + "A" * 5 + "D" * 4
    results = [seed_process_result(_doc(gold, question_id=i), ["Based on the chart, the answer is C."])["seedbench_2_plus_all"] for i, gold in enumerate(golds)]
    assert seed_aggregation_result(results) == pytest.approx(3 / 20)
