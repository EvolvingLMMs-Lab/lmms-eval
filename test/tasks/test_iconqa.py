"""Offline tests for ICON-QA's configured prompts, targets, and exact-match scoring."""

from pathlib import Path

import datasets
import pytest
from PIL import Image

import lmms_eval.api.metrics  # noqa: F401  # Register metrics as the evaluator does.
from lmms_eval.api.task import ConfigurableTask
from lmms_eval.utils import load_yaml_config

TASK_DIR = Path(__file__).resolve().parents[2] / "lmms_eval" / "tasks" / "iconqa"


@pytest.fixture(params=["val", "test"])
def task(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> ConfigurableTask:
    missing_image_row = {
        "val": {"question_id": "441", "question": "Which object is beside the baseball?", "ques_type": "choose_img", "choices": "choice_0.png,choice_1.png,choice_2.png,choice_3.png,choice_4.png", "answer": "choice_2.png"},
        "test": {
            "question_id": "42",
            "question": "Which tool would you use to find out how much time you have before dinner?",
            "ques_type": "choose_img",
            "choices": "choice_0.png,choice_1.png,choice_2.png,choice_3.png",
            "answer": "choice_3.png",
        },
    }[request.param]
    rows = [
        {"question_id": "1", "question": "How many dice long is the line?", "ques_type": "fill_in_blank", "choices": None, "answer": "3"},
        {"question_id": "39", "question": "What fraction of the shape is purple?", "ques_type": "choose_txt", "choices": "1/4,1/3,1/5,1/2", "answer": "1/2"},
        {"question_id": "5", "question": "What shape comes next?", "ques_type": "choose_img", "choices": "choice_0.png,choice_1.png", "answer": "choice_1.png"},
        missing_image_row,
    ]

    def download(task: ConfigurableTask, dataset_kwargs: dict | None) -> None:
        task.dataset = datasets.DatasetDict({request.param: datasets.Dataset.from_list(rows)})
        task.dataset_no_image = task.dataset

    monkeypatch.setattr(ConfigurableTask, "download", download)
    config = load_yaml_config(str(TASK_DIR / f"iconqa_{request.param}.yaml"))
    return ConfigurableTask(config=config)


def test_exact_fill_in_answer_scores_one(task: ConfigurableTask) -> None:
    doc = task.eval_docs[0]
    assert (task.doc_to_target(doc), task.process_results(doc, ["3"])["exact_match"]) == ("3", 1.0)
    assert task.process_results(doc, ["nine"])["exact_match"] == 0.0


def test_fill_in_answer_needs_an_exact_match(task: ConfigurableTask) -> None:
    doc = {**task.eval_docs[0], "answer": "three"}
    assert task.process_results(doc, ["  TREE  "])["exact_match"] == 0.0
    assert task.process_results(doc, [" Three. "])["exact_match"] == 1.0
    number = {**task.eval_docs[0], "answer": "10"}
    assert task.process_results(number, ["1"])["exact_match"] == 0.0


@pytest.mark.parametrize(("row", "prediction", "score"), [(1, "D", 1.0), (1, "C", 0.0), (2, "(b)", 1.0), (2, "A", 0.0)])
def test_multiple_choice_letter_is_scored_against_the_selected_option(task: ConfigurableTask, row: int, prediction: str, score: float) -> None:
    assert task.process_results(task.eval_docs[row], [prediction])["exact_match"] == score


@pytest.mark.parametrize(("row", "prediction", "letter", "score"), [(1, "1/2", "D", 1.0), (1, "1/4", "A", 0.0), (2, "  CHOICE_1.PNG  ", "B", 1.0), (2, "choice_0.png", "A", 0.0)])
def test_multiple_choice_scores_offered_text_like_its_letter(task: ConfigurableTask, row: int, prediction: str, letter: str, score: float) -> None:
    doc = task.eval_docs[row]
    assert task.process_results(doc, [letter])["exact_match"] == score
    assert task.process_results(doc, [prediction])["exact_match"] == score


def test_exact_option_text_takes_precedence_over_its_letter_prefix(task: ConfigurableTask) -> None:
    doc = {**task.eval_docs[1], "choices": "one,A. two", "answer": "A. two"}
    assert task.process_results(doc, ["A. two"])["exact_match"] == 1.0


def test_text_choice_scores_unrecognized_answers_as_wrong(task: ConfigurableTask) -> None:
    assert task.process_results(task.eval_docs[1], ["1/6"])["exact_match"] == 0.0
    assert task.process_results(task.eval_docs[1], ["1/2."])["exact_match"] == 1.0


@pytest.mark.parametrize("response_format", ["letter", "filename"])
def test_image_choice_rejects_unshipped_gold(task: ConfigurableTask, response_format: str) -> None:
    doc = task.eval_docs[3]
    missing_letter = {"441": "C", "42": "D"}[doc["question_id"]]
    prediction = missing_letter if response_format == "letter" else doc["answer"]
    assert task.process_results(doc, [prediction])["exact_match"] == 0.0


@pytest.mark.parametrize("prediction", ["choice_9.png", ""])
def test_image_choice_gives_no_credit_for_unresolved_answers(task: ConfigurableTask, prediction: str) -> None:
    assert task.process_results(task.eval_docs[2], [prediction])["exact_match"] == 0.0


@pytest.mark.parametrize(
    ("answer", "prediction", "score"),
    [("choice_1.png", "The second image.", 1.0), ("choice_1.png", "  THE SECOND   IMAGE.  ", 1.0), ("choice_0.png", "The first image.", 1.0), ("choice_1.png", "The first image.", 0.0)],
)
def test_image_choice_accepts_displayed_option_text(task: ConfigurableTask, answer: str, prediction: str, score: float) -> None:
    doc = {**task.eval_docs[2], "answer": answer}
    assert task.process_results(doc, [prediction])["exact_match"] == score


def test_prompt_lists_only_the_two_published_image_choices(task: ConfigurableTask) -> None:
    prompt = task.doc_to_text(task.eval_docs[3])
    assert "\nOptions:\nA. The first image.\nB. The second image.\nPlease answer" in prompt


def test_visual_keeps_image_order_and_main_image_limit(task: ConfigurableTask) -> None:
    doc = task.eval_docs[2]
    doc["query_image"] = Image.new("L", (1, 1), 0)
    for index in range(2):
        doc[f"choice_image_{index}"] = Image.new("L", (1, 1), index + 1)
    assert [image.getpixel((0, 0)) for image in task.doc_to_visual(doc)] == [(value,) * 3 for value in range(3)]

    for index in range(2, 5):
        doc[f"choice_image_{index}"] = Image.new("L", (1, 1), index + 1)
    with pytest.raises(AssertionError, match="Maximum 5 images allowed for ICON-QA"):
        task.doc_to_visual(doc)
