"""VisualWebBench caption and OCR scoring, on gold answers from lmms-lab-encoder/VisualWebBench."""

from pathlib import Path

import pytest
import yaml

pytest.importorskip("rouge")

from lmms_eval.tasks.visualwebbench import utils

TASK_DIR = Path(utils.__file__).parent

CAPTION = {
    "task_type": "web_caption",
    "answer": "Join All Poetry, the world's largest poetry community. Share your work, get feedback, and improve your writing.",
}
ELEMENT = {
    "task_type": "element_ocr",
    "answer": "The web's largest poetry writing group - from beginners to experts. Improve your poetry, create a fan base, and read the best poetry of our generation.",
}
HEADING = {"task_type": "heading_ocr", "answer": "Discover, Appreciate, & Understand the Animal World!"}


def _rouge_1(doc, reply):
    return utils.visualwebbench_process_results_rouge(doc, [reply])["rouge_1"]


@pytest.mark.parametrize(
    "doc, reply",
    [
        (CAPTION, '<meta name="description" content="{}">'),
        (CAPTION, '```html\n<meta name="description" content="{}">\n```'),
        (CAPTION, "{}"),
        (ELEMENT, "The text content within the red bounding box is: {}"),
        (ELEMENT, 'The text content within the red bounding box is: "{}"'),
        (ELEMENT, "{}"),
        (HEADING, "{}"),
    ],
)
def test_right_answer_gets_full_marks_with_or_without_the_requested_format(doc, reply):
    assert _rouge_1(doc, reply.format(doc["answer"])) == pytest.approx(100, abs=0.01)


@pytest.mark.parametrize(
    "doc, reply",
    [
        (CAPTION, '<meta name="description" content="Cheap flights">'),
        (ELEMENT, "The text content within the red bounding box is: Sign in"),
        (CAPTION, '<meta name="description" content="">'),
        (ELEMENT, "The text content within the red bounding box is:"),
    ],
)
def test_wrong_or_empty_answer_gets_nothing_for_the_format(doc, reply):
    assert _rouge_1(doc, reply) == pytest.approx(0, abs=0.01)


@pytest.mark.parametrize("task", ["web_caption", "element_ocr", "heading_ocr"])
def test_reply_budget_matches_the_official_harness(task):
    text = (TASK_DIR / f"visualwebbench_{task}.yaml").read_text(encoding="utf-8").replace("!function ", "")
    assert yaml.safe_load(text)["generation_kwargs"]["max_new_tokens"] == 512
