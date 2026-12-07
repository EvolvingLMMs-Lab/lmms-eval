import pytest

from lmms_eval.tasks.vsibench import utils

DIRECTION_TYPES = ["object_rel_direction_easy", "object_rel_direction_medium", "object_rel_direction_hard"]


def mca_doc(question_type, ground_truth="A"):
    return {"question_type": question_type, "ground_truth": ground_truth, "options": ["A. x", "B. y"]}


def na_doc(question_type, ground_truth):
    return {"question_type": question_type, "ground_truth": ground_truth}


def scored(doc, prediction):
    return utils.vsibench_process_results(dict(doc), [prediction])["vsibench_overall"]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("3", 3.0),
        ("3.0", 3.0),
        ("12.5 meters", 12.5),
        ("There are 3 boxes", 3.0),
        ("-2", -2.0),
        ("three", 3.0),
        ("twenty-one", 21.0),
        ("one apple, room 2", 1.0),
        ("2, 3", 2.0),
        ("3.", 3.0),
        ("approx.5", 5.0),
    ],
)
def test_extract_number_keeps_existing_results(text, expected):
    assert utils.extract_number(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        (".5", 0.5),
        ("About .75 meters", 0.75),
        ("-.5", -0.5),
        ("1,200", 1200.0),
        ("1,200.5 cm", 1200.5),
        ("12,345,678", 12345678.0),
    ],
)
def test_extract_number_reads_leading_dot_and_thousands_separators(text, expected):
    assert utils.extract_number(text) == expected


def test_extract_number_does_not_join_short_comma_groups():
    assert utils.extract_number("1,20") == 1.0
    assert utils.extract_number("1,2345") == 1.0


def test_leading_dot_answer_gets_full_mra():
    doc = na_doc("object_abs_distance", "0.5")
    assert scored(doc, ".5")["MRA:.5:.95:.05"] == 1.0
    assert scored(doc, "0.5")["MRA:.5:.95:.05"] == 1.0


def test_well_formed_numeric_answers_keep_their_score():
    assert scored(na_doc("object_counting", "3"), "3")["MRA:.5:.95:.05"] == 1.0
    assert scored(na_doc("object_size_estimation", "120"), "120")["MRA:.5:.95:.05"] == 1.0
    assert scored(na_doc("room_size_estimation", "20.0"), "The room is 20 square meters.")["MRA:.5:.95:.05"] == 1.0
    assert scored(na_doc("object_abs_distance", "2.5"), "2.5")["MRA:.5:.95:.05"] == 1.0
    assert scored(na_doc("object_counting", "3"), "no idea")["MRA:.5:.95:.05"] == 0.0


def full_results():
    plan = [
        (mca_doc("object_rel_direction_easy", "A"), ["A", "A", "B", "A"]),
        (mca_doc("object_rel_direction_medium", "B"), ["B", "A"]),
        (mca_doc("object_rel_direction_hard", "C"), ["C", "A", "A"]),
        (mca_doc("object_rel_distance", "A"), ["A", "B"]),
        (mca_doc("route_planning", "D"), ["D"]),
        (mca_doc("obj_appearance_order", "A"), ["B", "A"]),
        (na_doc("object_abs_distance", "2.0"), ["2.0", "3.0"]),
        (na_doc("object_counting", "4"), ["4", "5"]),
        (na_doc("object_size_estimation", "100"), ["100"]),
        (na_doc("room_size_estimation", "20"), ["15"]),
    ]
    return [scored(doc, pred) for doc, preds in plan for pred in preds]


def test_overall_unchanged_when_all_direction_subtypes_present():
    results = full_results()
    subscores = utils._compute_all_subscores(results)
    assert not any(f"{t}_accuracy" in subscores for t in DIRECTION_TYPES)
    expected_direction = (0.75 + 0.5 + 1 / 3) / 3.0
    assert subscores["object_rel_direction_accuracy"] == expected_direction
    others = [v for k, v in subscores.items() if k != "overall"]
    assert len(others) == 8
    assert subscores["overall"] == sum(others) / 8
    assert utils.vsibench_aggregate_object_rel_direction_accuracy(results) == round(expected_direction, 6)


@pytest.mark.parametrize("missing", [["object_rel_direction_easy"], ["object_rel_direction_medium", "object_rel_direction_hard"]])
def test_aggregation_averages_present_direction_subtypes(missing):
    results = [r for r in full_results() if r["question_type"] not in missing]
    per_type = {"object_rel_direction_easy": 0.75, "object_rel_direction_medium": 0.5, "object_rel_direction_hard": 1 / 3}
    present = [per_type[t] for t in DIRECTION_TYPES if t not in missing]
    subscores = utils._compute_all_subscores(results)
    assert subscores["object_rel_direction_accuracy"] == pytest.approx(sum(present) / len(present))
    assert utils.vsibench_aggregate_overall(results) == round(subscores["overall"], 6)


def test_aggregation_without_any_direction_subtype():
    # A small --limit run reads only the first rows of the dataset, which are all object_counting.
    results = [scored(na_doc("object_counting", "4"), pred) for pred in ["4", "0"]]
    assert utils.vsibench_aggregate_overall(results) == 0.5
    assert "object_rel_direction_accuracy" not in utils._compute_all_subscores(results)
    assert utils.vsibench_aggregate_object_rel_direction_accuracy(results) == 0.0
    assert utils.vsibench_aggregate_object_counting_mra(results) == 0.5
