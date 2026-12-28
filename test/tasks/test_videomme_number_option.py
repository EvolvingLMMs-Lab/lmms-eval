"""videomme_number_option: prompt, target and the parsed reply all use the numbers 1-4."""

from pathlib import Path

import datasets
import pytest

from lmms_eval.tasks.videomme.number_option import utils
from lmms_eval.utils import load_yaml_config

YAML_PATH = Path(utils.__file__).with_name("videomme_number_option.yaml")

# Row 001-1 of lmms-eval/Video-MME.
ROW = {
    "duration": "short",
    "domain": "Knowledge",
    "sub_category": "Humanity & History",
    "videoID": "fFjv93ACGo8",
    "question_id": "001-1",
    "task_type": "Counting Problem",
    "question": "Which kind of the decoration has the largest number?",
    "options": ["A. Apples.", "B. Candles.", "C. Berries.", "D. The three kinds are of the same number."],
    "answer": "C",
}


@pytest.fixture(scope="module")
def config():
    return load_yaml_config(YAML_PATH, yaml_config=None, mode="full")


@pytest.fixture(scope="module")
def doc(config):
    return config["process_docs"](datasets.Dataset.from_list([ROW]))[0]


def test_prompt_and_target_use_numbers(config, doc):
    prompt = config["doc_to_text"](doc, config["lmms_eval_specific_kwargs"]["default"])
    assert "\n1. Apples.\n2. Candles.\n3. Berries.\n4. The three kinds" in prompt
    assert "option's number" in prompt
    assert doc["answer"] == "3"


@pytest.mark.parametrize("reply, score", [("3", 100.0), ("3. Berries.", 100.0), ("2", 0.0), ("C", 0.0), ("", 0.0)])
def test_reply_is_scored_through_the_configured_functions(config, doc, reply, score):
    result = config["process_results"](doc, [reply])["videomme_perception_score"]
    assert result["score"] == score / 100
    assert result["videoID"] == ROW["videoID"]
    assert config["metric_list"][0]["aggregation"]([result]) == score


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("2", "2"),
        ("(2)", "2"),
        ("2) Candles.", "2"),
        ("**2**", "2"),
        ("The answer is 2.", "2"),
        (r"\boxed{2}", "2"),
        ("2. The 3 men", "2"),
        # A number met before the stated answer is not the answer.
        ("There are 3 people, so the answer is 2", "2"),
        ("1 of the 4 men waves, answer: 3", "3"),
        # No option number is stated.
        ("The man waits 3 minutes.", ""),
        ("3 apples are shown", ""),
        ("10", ""),
        ("2.5", ""),
        ("B", ""),
    ],
)
def test_extract_number_answer(reply, expected):
    assert utils.extract_number_answer(reply) == expected
