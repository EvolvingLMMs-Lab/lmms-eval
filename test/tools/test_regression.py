"""Regression report formatting must preserve metric units and uncertainty."""

import importlib.util
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[2] / "tools" / "regression.py"
SPEC = importlib.util.spec_from_file_location("regression", MODULE_PATH)
regression = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(regression)


def report(task: str, metrics: dict) -> dict:
    return {"model": {"results": {task: metrics}}}


@pytest.mark.parametrize(
    "task, metric, score, stderr",
    [
        ("ai2d", "exact_match,flexible-extract", 0.5, 0.1),
        ("mmmu_val", "mmmu_acc,none", 0.5, 0.1),
        ("ocrbench", "ocrbench_accuracy,none", 0.5, 0.1),
        ("muirbench", "muirbench_score_overall,flexible-extract", 0.5, 0.1),
        ("videomme", "videomme_perception_score,none", 50.0, 10.0),
    ],
)
def test_score_and_stderr_in_percentage_points(task: str, metric: str, score: float, stderr: float) -> None:
    stderr_key = metric.replace(",", "_stderr,")
    results = report(task, {metric: score, stderr_key: stderr})
    assert regression.format_value(None, results, "model", task) == "50.00 ± 10.00"


@pytest.mark.parametrize("stderr", ["N/A", None])
def test_unavailable_stderr_is_not_the_score(stderr: str | None) -> None:
    results = report("ai2d", {"exact_match,flexible-extract": 0.5, "exact_match_stderr,flexible-extract": stderr})
    assert regression.format_value(None, results, "model", "ai2d") == "50.00"


def test_zero_stderr_is_a_valid_measurement() -> None:
    results = report("ai2d", {"exact_match,flexible-extract": 0.5, "exact_match_stderr,flexible-extract": 0.0})
    assert regression.format_value(None, results, "model", "ai2d") == "50.00 ± 0.00"


def test_missing_results_do_not_become_zero_scores() -> None:
    results = report("ai2d", {"exact_match,flexible-extract": 0.5})
    empty = {"model": {"results": {}}}
    assert regression.format_value(None, empty, "model", "ai2d") == "N/A"
    assert regression.format_diff(None, results, empty, "model", "ai2d") == "N/A"
    assert regression.format_value(None, report("ai2d", {}), "model", "ai2d") == "N/A"


def test_video_difference_is_in_percentage_points() -> None:
    old = report("videomme", {"videomme_perception_score,none": 25.0})
    new = report("videomme", {"videomme_perception_score,none": 30.0})
    assert regression.format_diff(None, old, new, "model", "videomme") == "**+5.00**"


def test_fractional_score_difference_is_in_percentage_points() -> None:
    old = report("ai2d", {"exact_match,flexible-extract": 0.25})
    new = report("ai2d", {"exact_match,flexible-extract": 0.30})
    assert regression.format_diff(None, old, new, "model", "ai2d") == "**+5.00**"
