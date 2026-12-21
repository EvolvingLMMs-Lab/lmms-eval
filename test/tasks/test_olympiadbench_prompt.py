"""OlympiadBench physics questions need their context and all of their images."""

import importlib
import sys

import pytest
from PIL import Image

MODULES = ["olympiadbench.testmini_utils", "olympiadbench_mimo.en_utils", "olympiadbench_mimo.utils"]
CONTEXT = "A bead slides on the wire in <image_6>.\n\n(a) Find its energy."
QUESTION = "(b) Find the period."


def _doc(**fields):
    doc = {
        "question": QUESTION,
        "context": CONTEXT,
        "subject": "Physics",
        "subfield": "Mechanics",
        "language": "English",
        "is_multiple_answer": False,
        "answer_type": "Numerical",
        **{f"image_{i}": None for i in range(1, 10)},
    }
    return {**doc, **fields}


@pytest.fixture(params=MODULES)
def task_utils(request, monkeypatch):
    from lmms_eval.tasks.olympiadbench_mimo import olympiadbench_evals

    try:
        olympiadbench_evals.OlympiadBenchEvaluator()
    except ImportError:  # sympy's parse_latex needs antlr4 4.11; the prompt does not
        monkeypatch.setattr(olympiadbench_evals, "OlympiadBenchEvaluator", lambda: None)
    monkeypatch.setenv("OPENAI_API_KEY", "unused")  # testmini_utils creates its judge client on import
    name = f"lmms_eval.tasks.{request.param}"
    sys.modules.pop(name, None)
    yield importlib.import_module(name)
    sys.modules.pop(name, None)


def test_physics_context_precedes_the_question(task_utils):
    assert f"\n{CONTEXT}\n{QUESTION}\n" in task_utils.olympiadbench_doc_to_text(_doc())


@pytest.mark.parametrize("fields", [{"context": None}, {"context": ""}, {"subject": "Math"}])
def test_prompt_has_only_the_question_without_a_physics_context(task_utils, fields):
    text = task_utils.olympiadbench_doc_to_text(_doc(**fields))

    assert f"competition.\n{QUESTION}\n" in text


# Hothan/OlympiadBench has nine image columns; the copy used by the mimo tasks has five.
@pytest.mark.parametrize("task_utils", MODULES[:1], indirect=True)
def test_every_image_is_sent(task_utils):
    images = {f"image_{i}": Image.new("RGB", (i, 1)) for i in range(1, 10)}

    visuals = task_utils.olympiadbench_doc_to_visual(_doc(**images))

    assert [image.width for image in visuals] == list(range(1, 10))
