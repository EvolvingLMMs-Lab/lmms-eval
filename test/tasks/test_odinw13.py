import pytest

from lmms_eval.tasks.odinw13 import utils


def doc(labels=("raccoon",), boxes=([10.0, 20.0, 110.0, 220.0],), categories=("raccoon",), dataset_name="Raccoon", image_id=0):
    return {
        "image_width": 400,
        "image_height": 300,
        "image_id": image_id,
        "dataset_name": dataset_name,
        "categories": list(categories),
        "bboxes": [list(b) for b in boxes],
        "labels": list(labels),
    }


def reply(*items):
    body = ", ".join(f'{{"bbox_2d": {list(box)}, "label": "{label}"}}' for box, label in items)
    return f"```json\n[{body}]\n```"


@pytest.mark.parametrize(
    "label",
    ["raccoon", "´raccoon´", "´raccoon", "raccoon´", "'raccoon'", '"raccoon"', "`raccoon`", "‘raccoon’", " ´Raccoon´ "],
)
def test_labels_match_with_or_without_quote_marks(label):
    assert utils._norm_label(label) == "raccoon"


def test_quote_marks_inside_a_label_are_kept():
    assert utils._norm_label("´Cottontail-Rabbit´") == "cottontail-rabbit"
    assert utils._norm_label("people's car") == "people's car"


@pytest.mark.parametrize("label", ["raccoon", "´raccoon´"])
def test_a_correct_box_scores_full_marks_whether_or_not_the_label_is_quoted(label):
    d = doc()
    result = utils.odinw13_process_results(d, [reply(([10, 20, 110, 220], label))])
    records = [result["odinw13_mAP"]]
    assert utils.odinw13_map(records) == pytest.approx(1.0)
    assert utils._make_acc_aggregator(0.5)(records) == pytest.approx(1.0)


def test_quoted_labels_on_the_first_and_last_class_of_a_list_still_match():
    boxes = ([10.0, 20.0, 110.0, 120.0], [150.0, 20.0, 250.0, 120.0], [280.0, 20.0, 380.0, 120.0])
    d = doc(labels=("fish", "jellyfish", "penguin"), boxes=boxes, categories=("fish", "jellyfish", "penguin"), dataset_name="Aquarium")
    text = reply((boxes[0], "´fish"), (boxes[1], "jellyfish"), (boxes[2], "penguin´"))
    records = [utils.odinw13_process_results(d, [text])["odinw13_mAP"]]
    assert utils.odinw13_map(records) == pytest.approx(1.0)


def test_a_box_with_the_wrong_class_still_scores_zero():
    d = doc()
    records = [utils.odinw13_process_results(d, [reply(([10, 20, 110, 220], "´dog´"))])["odinw13_mAP"]]
    assert utils.odinw13_map(records) == 0.0
