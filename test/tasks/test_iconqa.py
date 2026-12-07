"""Offline tests for ICON-QA's configured prompts, targets, and ANLS."""

from pathlib import Path

import datasets
import pytest
from PIL import Image

import lmms_eval.api.metrics  # noqa: F401  # Register metrics as the evaluator does.
from lmms_eval.api.task import ConfigurableTask
from lmms_eval.utils import load_yaml_config

TASK_DIR = Path(__file__).resolve().parents[2] / "lmms_eval" / "tasks" / "iconqa"


@pytest.fixture(params=["val", "test"])
def task(monkeypatch, request):
    rows = [
        {"question_id": "1", "question": "How many dice long is the line?", "ques_type": "fill_in_blank", "choices": None, "answer": "3"},
        {"question_id": "16", "question": "How many hearts are there?", "ques_type": "choose_txt", "choices": "4,6,8,7,2", "answer": "7"},
        {"question_id": "441", "question": "Which object is beside the baseball?", "ques_type": "choose_img", "choices": "choice_0.png,choice_1.png,choice_2.png,choice_3.png,choice_4.png", "answer": "choice_2.png"},
    ]

    def download(task, dataset_kwargs):
        task.dataset = datasets.DatasetDict({request.param: datasets.Dataset.from_list(rows)})
        task.dataset_no_image = task.dataset

    monkeypatch.setattr(ConfigurableTask, "download", download)
    config = load_yaml_config(str(TASK_DIR / f"iconqa_{request.param}.yaml"))
    return ConfigurableTask(config=config)


def test_exact_fill_in_answer_scores_one(task):
    doc = task.eval_docs[0]
    assert (task.doc_to_target(doc), task.process_results(doc, ["3"])["anls"]) == ("3", 1.0)
    assert task.process_results(doc, ["nine"])["anls"] == 0.0


def test_fill_in_answer_keeps_fuzzy_anls(task):
    doc = {**task.eval_docs[0], "answer": "three"}
    assert task.process_results(doc, ["  TREE  "])["anls"] == pytest.approx(0.8)


@pytest.mark.parametrize(("row", "prediction", "score"), [(1, "D", 1.0), (1, "C", 0.0), (2, "(c)", 1.0), (2, "B", 0.0)])
def test_multiple_choice_letter_is_scored_against_the_selected_option(task, row, prediction, score):
    assert task.process_results(task.eval_docs[row], [prediction])["anls"] == score


@pytest.mark.parametrize(("row", "prediction", "score"), [(1, "7", 1.0), (2, "choice_2.png", 1.0), (2, "choice_1.png", 0.0)])
def test_multiple_choice_accepts_direct_answers(task, row, prediction, score):
    assert task.process_results(task.eval_docs[row], [prediction])["anls"] == score


def test_prompt_names_every_image_choice(task):
    prompt = task.doc_to_text(task.eval_docs[2])
    assert "C. The third image.\nD. The fourth image.\nE. The fifth image.\n" in prompt


def test_visual_keeps_five_image_choices_in_prompt_order(task):
    doc = task.eval_docs[2]
    doc["query_image"] = Image.new("L", (1, 1), 0)
    for index in range(5):
        doc[f"choice_image_{index}"] = Image.new("L", (1, 1), index + 1)
    assert [image.getpixel((0, 0)) for image in task.doc_to_visual(doc)] == [(value,) * 3 for value in range(6)]
