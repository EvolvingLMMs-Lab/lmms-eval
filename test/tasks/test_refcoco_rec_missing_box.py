import importlib

import pytest


@pytest.mark.parametrize("task", ["refcoco", "refcocog", "refcoco+"])
def test_reply_without_a_box_is_a_miss_for_a_target_in_the_corner(task):
    utils_rec = importlib.import_module(f"lmms_eval.tasks.{task}.utils_rec")
    doc = {"question_id": "1", "answer": "the cat", "bbox": [0.0, 0.0, 0.5, 0.5]}

    def score(aggregate, *replies):
        return aggregate([utils_rec.refcoco_bbox_rec_process_result(doc, [reply])["refcoco_Center_ACC"] for reply in replies])

    for missing in ("", "[0.1, 0.1, 0.4"):
        assert score(utils_rec.refcoco_bbox_rec_center_acc, missing) == 0
        assert score(utils_rec.refcoco_bbox_rec_iou, missing) == 0
        assert score(utils_rec.refcoco_bbox_rec_acc05, missing) == 0
    assert score(utils_rec.refcoco_bbox_rec_center_acc, "[0.0, 0.0, 0.5, 0.5]", "") == 0.5


@pytest.mark.parametrize("task", ["refcoco", "refcocog", "refcoco+"])
def test_box_in_the_format_of_the_prompt_is_scored(task):
    utils_rec = importlib.import_module(f"lmms_eval.tasks.{task}.utils_rec")
    doc = {"question_id": "1", "answer": "the cat", "bbox": [0.1, 0.2, 0.5, 0.6]}
    assert "(top-left x, top-left y, bottom-right x, bottom-right y)" in utils_rec.refcoco_bbox_rec_doc_to_text(doc)

    def iou(reply):
        return utils_rec.refcoco_bbox_rec_iou([utils_rec.refcoco_bbox_rec_process_result(doc, [reply])["refcoco_IoU"]])

    assert iou("(0.1, 0.2, 0.5, 0.6)") == pytest.approx(1.0)
    assert iou("The region is at (0.1, 0.2, 0.5, 0.6).") == pytest.approx(1.0)
    assert iou("(0.6, 0.7, 0.9, 0.9)") == 0


@pytest.mark.parametrize("task", ["refcoco", "refcocog", "refcoco+"])
@pytest.mark.parametrize(
    "reply, expected",
    [
        ("[0.1, 0.2, 0.5, 0.6]", [0.1, 0.2, 0.5, 0.6]),
        ("In the (0, 0, 1, 1) frame the box is [0.1, 0.2, 0.5, 0.6].", [0.1, 0.2, 0.5, 0.6]),
        ("(0.1, 0.2, 0.5", None),
        ("(top-left x, top-left y, bottom-right x, bottom-right y)", None),
        ("I cannot find it.", None),
    ],
)
def test_other_replies_are_read_as_before(task, reply, expected):
    utils_rec = importlib.import_module(f"lmms_eval.tasks.{task}.utils_rec")
    assert utils_rec.parse_float_sequence_within(reply) == expected
