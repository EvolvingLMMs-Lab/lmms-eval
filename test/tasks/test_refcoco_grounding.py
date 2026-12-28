"""Regression tests for missing RefCOCO grounding predictions."""

import importlib.util
from pathlib import Path

import pytest
from PIL import Image

TASK = Path(__file__).resolve().parents[2] / "lmms_eval/tasks/refcoco_grounding"
SPEC = importlib.util.spec_from_file_location("refcoco_grounding_utils", TASK / "utils.py")
utils = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(utils)


def score_row(response):
    # At 1000 x 1000 the pixel and normalized box interpretations coincide.
    doc = {"image": Image.new("RGB", (1000, 1000)), "answer": ["the object on the left"], "bbox": [0, 0, 30, 33]}
    return utils.refcoco_grounding_process_result(doc, [response])["refcoco_grounding_Center_ACC"]


@pytest.mark.parametrize("response", ["", "No object found", "[]"])
def test_missing_box_is_a_miss_even_when_target_contains_origin(response):
    missing = score_row(response)
    assert utils.refcoco_grounding_center_acc([missing]) == 0.0


def test_missing_box_stays_in_denominator():
    hit = score_row("[0, 0, 30, 33]")
    missing = score_row("")
    assert utils.refcoco_grounding_center_acc([hit, missing]) == 0.5


def test_center_accuracy_preserves_parsed_boxes():
    hit = score_row("[0, 0, 2, 2]")
    miss = score_row("[50, 40, 60, 45]")
    assert utils.refcoco_grounding_center_acc([hit]) == 1.0
    assert utils.refcoco_grounding_center_acc([miss]) == 0.0
