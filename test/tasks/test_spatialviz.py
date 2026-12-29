"""Exercise SpatialViz scoring without downloading the image archive."""

import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.fixture(scope="module")
def score(tmp_path_factory):
    path = Path(__file__).resolve().parents[2] / "lmms_eval/tasks/spatialviz/utils.py"
    spec = importlib.util.spec_from_file_location("spatialviz_utils", path)
    utils = importlib.util.module_from_spec(spec)
    with patch("huggingface_hub.snapshot_download", return_value=str(tmp_path_factory.mktemp("spatialviz"))):
        spec.loader.exec_module(utils)
    return utils.spatialviz_process_results


@pytest.mark.parametrize(
    "response, gold, expected",
    [
        ("B", "B", True),
        (" C.", "C", True),
        (" C.", "D", False),
        ("C. or D", "C", False),
        (" \tB\n", "B", True),
        ("\nB ", "D", False),
        ("<think>A or C?</think><answer>B</answer>", "B", True),
        ("<think>...</think><answer>Answer: B</answer>", "B", True),
        ("<think>...</think><answer>Cannot determine</answer>", "C", False),
        ("<answer>Answer: D</answer>", "D", True),
        ("Answer: Cannot determine", "C", False),
        ("The answer is Choice B.", "B", True),
        ("Final answer: (D).", "D", True),
        ("答案B", "B", True),
        ("Answer: AB", "A", False),
        ("Answer: C2", "C", False),
        ("Answer: A or B", "A", False),
        ("Answer: B (B)", "B", True),
        ("<think>...</think><answer>A or B</answer>", "B", False),
        ("", "A", False),
    ],
)
def test_spatialviz_option_extraction(score, response, gold, expected):
    doc = {"Question": "Choose a path", "Choices": ["up", "down", "left", "right"], "Answer": gold, "Image_id": "1", "Category": "MentalAnimation", "Task": "ArrowMoving", "Level": "Level0"}
    assert score(doc, [response])["spatialviz_score"]["is_correct"] is expected
