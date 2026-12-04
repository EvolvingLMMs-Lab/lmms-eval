"""MMAD keeps the official prompt order, answer parsing and source-balanced scoring."""

import zipfile

import pytest
from PIL import Image

from lmms_eval.tasks.mmad import utils


def _doc(**overrides):
    doc = {
        "query_image": "DS-MVTec/bottle/image/broken_large/000.png",
        "template_image": "MVTec-AD/bottle/train/good/001.png",
        "question": "Is there any defect in the object?",
        "question_index": 1,
        "question_type": "Anomaly Detection",
        "options": ["Yes.", "No."],
        "answer": "A",
    }
    return {**doc, **overrides}


@pytest.fixture
def archives(tmp_path, monkeypatch):
    for path, color in [(_doc()["query_image"], "red"), (_doc()["template_image"], "blue")]:
        image = tmp_path / "image.png"
        Image.new("RGB", (4, 4), color).save(image)
        with zipfile.ZipFile(tmp_path / f"{path.split('/')[0]}.zip", "w") as archive:
            archive.write(image, path)
    monkeypatch.delenv("MMAD_ROOT", raising=False)
    monkeypatch.setattr(utils, "_download", lambda filename: tmp_path / filename)
    utils._open_archive.cache_clear()
    yield
    utils._open_archive.cache_clear()


def test_messages_show_the_normal_template_before_the_query(archives):
    (message,) = utils.mmad_doc_to_messages(_doc())
    images = [item["url"].getpixel((0, 0)) for item in message["content"] if item["type"] == "image"]

    assert images == [(0, 0, 255), (255, 0, 0)]
    assert message["content"][-1]["text"] == "Question 1: Is there any defect in the object? \nA. Yes.\nB. No.\n"


@pytest.mark.parametrize(
    "response, expected",
    [("B", "B"), ("B. No.", "B"), ("The answer is A.", "A"), ("No.", "B"), ("", "")],
)
def test_parse_answer(response, expected):
    assert utils.parse_answer(response, ["Yes.", "No."]) == expected


def _score(docs_and_responses):
    records = [utils.mmad_process_results(doc, [response])["mmad_average"] for doc, response in docs_and_responses]
    return utils.mmad_aggregate_average(records)


def test_anomaly_detection_balances_normal_and_abnormal_images():
    normal = _doc(query_image="DS-MVTec/bottle/image/good/000.png", answer="B")

    assert _score([(_doc(), "A"), (_doc(), "A"), (_doc(), "A"), (normal, "A")]) == 50


def test_sources_weigh_the_same_whatever_their_size():
    defect = {"question_type": "Defect Analysis"}
    visa = _doc(query_image="VisA/pcb3/test/bad/016.JPG", **defect)

    assert _score([(_doc(**defect), "A")] * 3 + [(visa, "B")]) == 50


def test_object_structure_counts_as_object_analysis():
    assert set(utils.mmad_process_results(_doc(question_type="Object Structure"), ["A"])) == {"mmad_average", "mmad_object_analysis"}
