"""SEED-Bench-2-Plus scores the option a reply states, not the first character of a word."""

import pytest

from lmms_eval.tasks.seedbench_2_plus.utils import seed_aggregation_result, seed_process_result

METRICS = ["seedbench_2_plus_Chart", "seedbench_2_plus_Map", "seedbench_2_plus_Web", "seedbench_2_plus_all"]
IMAGE_TYPES = ["chart", "map", "web"]


def _doc(answer, image_type="chart", question_id=0):
    return {"answer": answer, "question_image_type": image_type, "question_id": question_id}


def _score(answer, reply, image_type="chart"):
    """Run process_results and the yaml aggregation for every metric the doc reaches."""
    results = seed_process_result(_doc(answer, image_type), [reply])
    return {metric: seed_aggregation_result([value]) for metric, value in results.items()}


def _expected(image_type, score):
    return {f"seedbench_2_plus_{image_type.capitalize()}": score, "seedbench_2_plus_all": score}


def _main_prediction(reply):
    """The rule on main before this fix: the first character of the stripped reply."""
    pred = reply.strip()
    return pred[0] if len(pred) > 1 else pred


# A word that starts with an option letter names no option.
NO_OPTION = ["Based on the chart, I cannot tell.", "based on the chart, i cannot tell.", "Because the line rises"]


@pytest.mark.parametrize(
    ("reply", "selected"),
    [
        ("Based on the chart, the answer is C.", "C"),  # was read as "B"
        ("(B)", "B"),  # was read as "("
        ("The answer is B.", "B"),  # was read as "T"
        ("Answer: D", "D"),  # was read as "A"
        ("**C**", "C"),  # was read as "*"
        ("Option B", "B"),
        ("\\boxed{C}", "C"),
        ("<answer>D</answer>", "D"),
        ("The 2020 bar is the tallest.\n\nTherefore, the correct option is C.", "C"),
    ],
)
def test_stated_option_is_scored(reply, selected):
    for gold in "ABCD":
        assert _score(gold, reply) == _expected("chart", 1.0 if gold == selected else 0.0), (reply, gold)


@pytest.mark.parametrize("reply", ["B", "b", "(B)", "B.", " B ", "B. Shanghai", "B: 42%", "**B**"])
def test_well_formed_answer_keeps_its_score(reply):
    for gold in "ABCD":
        assert _score(gold, reply) == _expected("chart", 1.0 if gold == "B" else 0.0), (reply, gold)


@pytest.mark.parametrize("image_type", IMAGE_TYPES)
@pytest.mark.parametrize("reply", [*NO_OPTION, "Because the line rises.", ""])
def test_reply_without_an_option_scores_zero_on_every_metric(reply, image_type):
    for gold in "ABCD":
        assert _score(gold, reply, image_type) == _expected(image_type, 0.0), (reply, gold)
    results = seed_process_result(_doc("B", image_type), [reply])
    assert [value["pred"] for value in results.values()] == ["", ""]


# (reply, prediction). Every reply that main credits keeps its credit, except NO_OPTION.
REPLIES = [
    ("A", "A"),
    ("b", "B"),
    ("C.", "C"),
    ("D. Shanghai", "D"),
    ("B)", "B"),
    ("B: 42%", "B"),
    ("C, the bar is tallest", "C"),
    ("B is correct", "B"),
    ("B because the line rises", "B"),
    ("B since the line rises", "B"),
    ("B (2020)", "B"),
    ("B - 2020", "B"),
    ("B, 2020", "B"),
    ("B\n", "B"),
    ("b.", "B"),
    ("b)", "B"),
    ("(b)", "B"),
    ("Option B", "B"),
    ("option b", "B"),
    ("B. 42%", "B"),
    ("B: Shanghai", "B"),
    ("**B. Shanghai**", "B"),
    ("B 2020", "B"),
    ("B Shanghai", "B"),
    ("A blue bar is tallest", "A"),  # read by the first character, as on main
    ("Because the line rises", ""),
    ("A or B", "A"),  # read by the first character, as on main
    ("B or C", "B"),  # read by the first character, as on main
    ("B and C", "B"),  # read by the first character, as on main
    ("I think it's C", ""),
    ("I think the answer is C", "C"),
    ("C\n\nThe bar for 2020 is the tallest.", "C"),
    ("None of the options", ""),
    ("Based on the chart, I cannot tell.", ""),
    ("based on the chart, i cannot tell.", ""),
    ("The correct option is B", "B"),
    ("B.Shanghai", "B"),
    ("B:Shanghai", "B"),
    ("[B]", "B"),
    ("'B'", "B"),
    ('"B"', "B"),
]


@pytest.mark.parametrize(("reply", "prediction"), REPLIES)
def test_no_reply_scores_lower_than_on_main_unless_it_names_no_option(reply, prediction):
    assert seed_process_result(_doc("A"), [reply])["seedbench_2_plus_all"]["pred"] == prediction
    for gold in "ABCD":
        before = 1.0 if _main_prediction(reply).lower() == gold.lower() else 0.0
        now = _score(gold, reply)["seedbench_2_plus_all"]
        assert (now == 0.0) if reply in NO_OPTION else (now >= before), (reply, gold, before, now)


@pytest.mark.parametrize("image_type", IMAGE_TYPES)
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
