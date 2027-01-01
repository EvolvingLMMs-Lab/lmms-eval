"""PRISMM-Bench lists its options in letter order; the dataset stores the correct option first.

Letters and answers come from rows of daluggas/PRISMM-Bench.
"""

import json

import pytest
from PIL import Image

pytest.importorskip("pdf2image")

from lmms_eval.tasks.prismm_bench import utils

LETTERS = ["C", "B", "A", "D"]
COLORS = {"C": (255, 0, 0), "B": (0, 255, 0), "A": (0, 0, 255), "D": (9, 9, 9)}


def _choice(letter):
    return json.dumps({"letter": letter, "attribute": f"attribute {letter}"})


@pytest.fixture
def doc():
    question = {"question": "Which one?", "choices": [_choice(letter) for letter in LETTERS], "answer": "C", "letters": LETTERS}
    return {
        "parts": {"content_text": ["Some text."], "content_image": [None]},
        "task_identification": question,
        "task_remedy": question,
        "task_pair_match": {
            "is_available": True,
            "query_type": "text",
            "query_text": "A query.",
            "query_image": None,
            "candidates": [Image.new("RGB", (4, 4), COLORS[letter]) for letter in LETTERS],
            "answer": "C",
            "letters": LETTERS,
        },
    }


def _text(messages):
    return "\n".join(part["text"] for message in messages for part in message["content"] if part["type"] == "text")


def _images(messages):
    return [part["url"] for message in messages for part in message["content"] if part["type"] == "image"]


@pytest.mark.parametrize("name", ["prismm_doc_to_text", "prismm_edit_doc_to_text", "prismm_doc_to_messages", "prismm_edit_doc_to_messages"])
def test_choices_are_listed_in_letter_order(doc, name):
    prompt = getattr(utils, name)(doc)
    text = prompt if isinstance(prompt, str) else _text(prompt)
    positions = [text.index(_choice(letter)) for letter in "ABCD"]
    assert positions == sorted(positions)


def test_pair_match_candidates_keep_their_letter_and_are_listed_in_letter_order(doc):
    in_order = [COLORS[letter] for letter in "ABCD"]

    messages = utils.prismm_pair_match_doc_to_messages(doc)
    labels = [line[0] for line in _text(messages).splitlines() if line[1:] == ") "]
    assert labels == list("ABCD")
    assert [image.getpixel((0, 0)) for image in _images(messages)] == in_order

    text = utils.prismm_pair_match_doc_to_text(doc)
    assert "A) <image>\nB) <image>\nC) <image>\nD) <image>" in text
    assert [image.getpixel((0, 0)) for image in utils.prismm_pair_match_doc_to_visual(doc)] == in_order


def test_query_image_still_comes_before_the_candidates(doc):
    doc["task_pair_match"].update(query_type="image", query_image=Image.new("RGB", (4, 4), (1, 2, 3)))
    assert utils.prismm_pair_match_doc_to_visual(doc)[0].getpixel((0, 0)) == (1, 2, 3)


def test_scoring_still_uses_the_dataset_letter(doc):
    assert utils.prismm_pair_match_process_results(doc, ["C"]) == {"exact_match": 1.0}
    assert utils.prismm_pair_match_process_results(doc, ["A"]) == {"exact_match": 0.0}
