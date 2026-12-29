from lmms_eval.tasks.screenspot import utils_rec


def test_missing_box_counts_as_a_miss_for_target_at_origin():
    doc = {
        "file_name": "pc_bd6711e1-ddc1-4873-8cf1-19654285f4ea.png",
        "instruction": "personal account",
        "bbox": [0, 0, 40 / 960, 32 / 540],
        "data_type": "icon",
        "data_source": "windows",
    }
    missing = utils_rec.screenspot_rec_process_result(doc, ["[0.13, 1.30, 0.2"])["screenspot_Center_ACC"]
    hit = utils_rec.screenspot_rec_process_result(doc, ["[0, 0, 40, 50]"])["screenspot_Center_ACC"]

    assert utils_rec.screenspot_rec_iou([missing]) == 0
    assert utils_rec.screenspot_rec_center_acc([missing]) == 0
    assert utils_rec.screenspot_rec_center_acc([hit, missing]) == 0.5
