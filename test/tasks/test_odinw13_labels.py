import pytest

from lmms_eval.tasks.odinw13 import utils

DOC = {
    "image_width": 400,
    "image_height": 300,
    "image_id": 0,
    "dataset_name": "Raccoon",
    "categories": ["raccoon"],
    "bboxes": [[10.0, 20.0, 110.0, 220.0]],
    "labels": ["raccoon"],
}


@pytest.mark.parametrize("label", ["raccoon", "´raccoon´", "'raccoon'", '"Raccoon"', "`raccoon`"])
def test_quoted_label_still_matches_its_class(label):
    # The prompt wraps class names in acute accents, and models often copy them.
    reply = '[{"bbox_2d": [10, 20, 110, 220], "label": "%s"}]' % label.replace('"', '\\"')
    record = utils.odinw13_process_results(DOC, [reply])["odinw13_mAP"]
    assert utils.odinw13_map([record]) == pytest.approx(1.0)
