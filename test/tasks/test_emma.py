"""EMMA-mini uses automatic chat messages, while EMMA builds its own."""

from pathlib import Path

import datasets
import pytest
from PIL import Image

from lmms_eval.api.task import ConfigurableMessagesTask
from lmms_eval.utils import load_yaml_config

EMMA = Path(__file__).resolve().parents[2] / "lmms_eval/tasks/emma"


def make_task(monkeypatch, tmp_path, filename):
    monkeypatch.setenv("LMMS_EVAL_DATASETS_CACHE", str(tmp_path))
    monkeypatch.setattr("lmms_eval.llm_judge.get_server", lambda **kwargs: None)
    dataset = datasets.DatasetDict(test=datasets.Dataset.from_dict({"answer": ["A"], "context": [""], "question": ["Which one?"], "type": ["open"]}))
    monkeypatch.setattr(datasets, "load_dataset", lambda *args, **kwargs: dataset)
    return ConfigurableMessagesTask(config=load_yaml_config(str(EMMA / filename)))


@pytest.mark.parametrize(
    "context, question, options, expected",
    [
        ("<image_1>", "Which one?", ["left", "right"], [1]),
        ("", "Compare <image_1>.", ["<image_2>", "<image_3>", "<image_4>", "<image_5>"], [1, 2, 3, 4, 5]),
        ("", "<image_2> and <image_3>", ["left", "right"], [2, 3]),
        ("", "Compare <image_3> with <image_1>.", ["left", "right"], [1, 3]),
        ("", "<image_1> <image_2> <image_1> <image_2>", ["left", "right"], [1, 2]),
        ("", "No image", ["left", "right"], []),
    ],
)
def test_emma_mini_keeps_referenced_images(monkeypatch, tmp_path, context, question, options, expected):
    task = make_task(monkeypatch, tmp_path, "emma_mini_all.yaml")
    doc = dict(context=context, question=question, options=options, type="multiple choice", answer="A")
    doc.update({f"image_{i}": Image.new("L", (2, 2), i) for i in expected})

    content = task.doc_to_messages(doc)[0]["content"]
    assert [part["type"] for part in content] == ["image"] * len(expected) + ["text"]
    images = [part["url"] for part in content if part["type"] == "image"]
    assert [im.getpixel((0, 0)) for im in images] == [(i, i, i) for i in expected]
    assert content[-1]["text"] == task.doc_to_text(doc)
    assert task.doc_to_visual(doc) == images


def test_emma_mini_open_question_ignores_unused_images(monkeypatch, tmp_path):
    task = make_task(monkeypatch, tmp_path, "emma_mini_all.yaml")
    image = Image.new("RGB", (2, 2), "red")
    doc = dict(context="", question="What color is <image_2>?", type="open", answer="red", image_1=None, image_2=image, image_3=Image.new("RGB", (2, 2), "blue"))

    assert task.doc_to_messages(doc)[0]["content"] == [{"type": "image", "url": image}, {"type": "text", "text": task.doc_to_text(doc)}]


def test_emma_mini_keeps_images_after_full_emma(monkeypatch, tmp_path):
    mini = make_task(monkeypatch, tmp_path, "emma_mini_all.yaml")
    full = make_task(monkeypatch, tmp_path, "emma_all.yaml")
    doc = dict(context="", question="Look at <image_1> first.", type="open", answer="x", image_1=Image.new("RGB", (2, 2)))
    before = mini.doc_to_messages(doc)
    full.doc_to_messages(doc)
    assert mini.doc_to_messages(doc) == before
    assert before[0]["content"][0] == {"type": "image", "url": doc["image_1"]}


def test_emma_still_interleaves_images(monkeypatch, tmp_path):
    task = make_task(monkeypatch, tmp_path, "emma_all.yaml")
    doc = dict(context="", question="Look at <image_1> first.", type="open", answer="x", image_1=Image.new("RGB", (2, 2)))
    content = task.doc_to_messages(doc)[0]["content"]
    assert [part["type"] for part in content] == ["text", "image", "text"]
    assert content[1]["url"] == doc["image_1"]


@pytest.mark.parametrize(
    "response, expected",
    [
        ("The answer is 3.14", "3.14"),
        ("The final answer is 0.5.", "0.5"),
        ("Answer: -2.75", "-2.75"),
        ("The answer is 3.", "3"),
        ("The correct answer is D.", "d"),
        ("The answer is 3.14\nbecause the radius is 1", "3.14"),
        ("3.14", "3.14"),
    ],
)
def test_emma_fast_extract_answer_preserves_decimals(monkeypatch, response, expected):
    monkeypatch.setattr("lmms_eval.llm_judge.get_server", lambda **kwargs: None)
    from lmms_eval.tasks.emma.utils import fast_extract_answer

    assert fast_extract_answer(response) == expected


def test_emma_task_metadata_version_bumped(monkeypatch, tmp_path):
    full = make_task(monkeypatch, tmp_path, "emma_all.yaml")
    mini = make_task(monkeypatch, tmp_path, "emma_mini_all.yaml")
    assert full._config.metadata["version"] == 0.2
    assert mini._config.metadata["version"] == 0.2
