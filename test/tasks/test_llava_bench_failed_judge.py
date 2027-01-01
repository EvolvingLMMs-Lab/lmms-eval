"""A failed judge call is stored as [-1, -1]; it must not count as a score of its own."""

import importlib.util
from pathlib import Path

import pytest

TASKS_DIR = Path(__file__).resolve().parents[2] / "lmms_eval" / "tasks"
CASES = {
    "ferret/utils.py": "ferret_aggregation",
    "llava-bench-coco/utils.py": "llava_aggregation",
    "llava-in-the-wild/utils.py": "llava_aggregation",
    "llava-in-the-wild/utils_ko.py": "llava_aggregation",
    "multilingual-llava-bench-in-the-wild/utils.py": "llava_aggregation",
}
GRADED = {"scores": [8.0, 4.0]}
FAILED = {"scores": [-1, -1]}
OTHER_CATEGORY = {"scores": [-999, -999]}


@pytest.fixture(params=CASES, ids=str)
def aggregate(request, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test")
    spec = importlib.util.spec_from_file_location("judged_task_utils", TASKS_DIR / request.param)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return lambda results: getattr(module, CASES[request.param])(results, "all")


def test_graded_replies_keep_their_ratio(aggregate):
    assert aggregate([GRADED, GRADED, OTHER_CATEGORY]) == 50.0


def test_failed_judgments_are_left_out(aggregate):
    assert aggregate([GRADED, FAILED, GRADED, FAILED, OTHER_CATEGORY]) == 50.0


def test_no_score_when_every_judgment_failed(aggregate):
    assert aggregate([FAILED, FAILED, OTHER_CATEGORY]) is None
