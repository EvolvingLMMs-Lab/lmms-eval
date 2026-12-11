import json
from pathlib import Path
from types import SimpleNamespace

import datasets
from datasets import Dataset

from lmms_eval.tasks.vantage_vqa import utils
from lmms_eval.utils import load_yaml_config


def test_vantage_vqa_process_docs_adds_index_and_video():
    dataset = Dataset.from_list([{"q_uid": "sample.json", "options": [], "question": "Q"}])

    processed = utils.vantage_vqa_process_docs(dataset)

    assert processed[0]["index"] == 0
    assert processed[0]["video"] == "sample.mp4"


def test_vantage_vqa_doc_to_text_formats_labeled_and_unlabeled_options():
    doc = {
        "question": "What happened?",
        "options": ["A: One", "Two", "C. Three", "D) Four"],
    }

    prompt = utils.vantage_vqa_doc_to_text(doc, {"post_prompt": "\nAnswer only."})

    assert "Question: What happened?" in prompt
    assert "A. One" in prompt
    assert "B. Two" in prompt
    assert "C. Three" in prompt
    assert "D. Four" in prompt
    assert prompt.endswith("\nAnswer only.")


def test_vantage_vqa_doc_to_messages_uses_downloaded_video(monkeypatch):
    monkeypatch.setattr(utils, "_download_video", lambda video: f"/tmp/{video}")
    doc = {"q_uid": "clip.json", "question": "Q?", "options": ["one", "two", "three", "four"]}

    messages = utils.vantage_vqa_doc_to_messages(doc)

    assert messages[0]["content"][0] == {"type": "video", "url": "/tmp/clip.mp4"}
    assert messages[0]["content"][1]["type"] == "text"


def test_vantage_vqa_process_results_emits_canonical_submission_record():
    doc = {"q_uid": "clip.json", "video": "clip.mp4", "index": 7}

    result = utils.vantage_vqa_process_results(doc, ["The answer is C."])

    assert result["submission"] == {
        "id": "clip__q_000007",
        "task": "video_qa",
        "conversations": [{"from": "assistant", "value": "The answer is C."}],
        "metadata": {"model": "", "extra": {}},
    }


def test_vantage_vqa_aggregate_submissions_writes_jsonl(tmp_path: Path):
    args = SimpleNamespace(output_path=str(tmp_path), model="dummy")
    rows = [
        {
            "id": "clip__q_000007",
            "task": "video_qa",
            "conversations": [{"from": "assistant", "value": "C"}],
            "metadata": {"model": "", "extra": {}},
        },
    ]

    utils.vantage_vqa_aggregate_submissions(rows, args)

    output = tmp_path / "submissions" / "vantage_vqa_submission.jsonl"
    assert json.loads(output.read_text(encoding="utf-8")) == {**rows[0], "metadata": {"model": "dummy", "extra": {}}}


def test_vantage_vqa_yaml_loads_the_annotation_files_without_a_hub_config(tmp_path):
    """The Hub repo has no ``vqa`` config any more: the task must read the annotation JSON files directly."""
    config = load_yaml_config(yaml_path=str(Path(utils.__file__).with_name("vantage_vqa.yaml")), mode="simple")
    prefix = f"hf://datasets/{utils.REPO_ID}/"
    pattern = config["dataset_kwargs"]["data_files"]["test"]

    assert config["dataset_path"] == "json"
    assert "dataset_name" not in config
    assert pattern.startswith(prefix + "data/vqa/data_jsons/annotations/") and pattern.endswith("*.json")

    annotations = tmp_path / "data/vqa/data_jsons/annotations"
    annotations.mkdir(parents=True)
    for name in ("a.json", "b.json"):
        (annotations / name).write_text(json.dumps([{"q_uid": f"{name}.mp4", "question": "Q?", "options": ["w", "x", "y", "z"]}]))
    local_files = {"test": str(tmp_path / pattern.removeprefix(prefix))}
    dataset = datasets.load_dataset(config["dataset_path"], data_files=local_files, split="test")
    processed = utils.vantage_vqa_process_docs(dataset)

    assert processed.column_names == ["q_uid", "question", "options", "index", "video"]
    assert [row["index"] for row in processed] == [0, 1]
