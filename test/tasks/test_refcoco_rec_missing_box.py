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
