"""Check the exact text and image sequence sent by full EMMA."""

from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from lmms_eval.utils import load_yaml_config

EMMA = Path(__file__).resolve().parents[2] / "lmms_eval/tasks/emma/emma_all.yaml"


@pytest.fixture(scope="module")
def emma():
    with patch("lmms_eval.llm_judge.get_server"):
        return load_yaml_config(str(EMMA))


def parts(emma, doc):
    (message,) = emma["doc_to_messages"](doc)
    assert message["role"] == "user"
    result = []
    for part in message["content"]:
        if part["type"] == "text":
            result.append(part["text"])
        else:
            assert part["type"] == "image"
            image = part["url"]
            assert image.mode == "RGB"
            result.append(image.getpixel((0, 0))[0])
    return result


def test_fifth_image_precedes_answer_instructions(emma):
    doc = dict(context="", question="<image_1> Which?", options=[f"<image_{i}>" for i in range(2, 6)], type="multiple choice", answer="D")
    doc.update({f"image_{i}": Image.new("L", (2, 2), i) for i in range(1, 6)})
    instructions = emma["doc_to_text"](doc).split("<image_5>")[-1].strip()
    assert instructions
    assert parts(emma, doc) == [1, "Which?\nA:", 2, "B:", 3, "C:", 4, "D:", 5, instructions]


@pytest.mark.parametrize(
    "question, expected",
    [
        ("Look <image_1> here.", ["Look", 1, "here."]),
        ("Compare <image_2> with <image_1> now.", ["Compare", 2, "with", 1, "now."]),
        ("See <image_1> then <image_1> again.", ["See", 1, "then", 1, "again."]),
        ("<image_2><image_1><image_2> Which?", [2, 1, 2, "Which?"]),
        ("No diagram.", ["No diagram."]),
    ],
)
def test_image_references_follow_the_prompt(emma, question, expected):
    doc = dict(context="", question=question, type="open", answer="x", image_1=Image.new("L", (2, 2), 1), image_2=Image.new("L", (2, 2), 2))
    suffix = emma["doc_to_text"](doc).split(question)[-1]
    assert parts(emma, doc) == [*expected[:-1], expected[-1] + suffix]
