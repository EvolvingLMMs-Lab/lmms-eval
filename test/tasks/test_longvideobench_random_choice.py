"""longvideobench_random_choice: the shuffled options, the target and the score must describe the same row."""

import subprocess
import sys
from pathlib import Path

import datasets
import pytest

from lmms_eval.tasks.longvideobench import utils
from lmms_eval.utils import load_yaml_config

YAML_PATH = Path(utils.__file__).parent / "random_choice" / "longvideobench_random_choice.yaml"


def _row(name, options, correct_choice):
    columns = {f"option{i}": text for i, text in enumerate(options + ["N/A"] * (5 - len(options)))}
    return {"id": name, "question": "What is shown?", "correct_choice": correct_choice, "duration_group": 15, "question_category": "TOS", **columns}


TEXTS = ["a red car", "a blue bike", "a green tree", "an old book", "a cup"]
# Rows of LongVideoBench have 3, 4 or 5 options; 0 is a valid correct_choice.
ROWS = [_row(f"86CxyhFV9MI_{n}_{gold}", TEXTS[:n], gold) for n in (3, 4, 5) for gold in range(n)]


@pytest.fixture(scope="module")
def config():
    return load_yaml_config(YAML_PATH, yaml_config=None, mode="full")


@pytest.fixture(scope="module")
def docs(config):
    return list(config["process_docs"](datasets.Dataset.from_list(ROWS)))


def test_options_are_shuffled_and_the_answer_follows(docs):
    for doc, row in zip(docs, ROWS):
        options = [doc[f"option{i}"] for i in range(5)]
        used = sum(row[f"option{i}"] != "N/A" for i in range(5))
        assert sorted(options[:used]) == sorted(TEXTS[:used])
        assert options[used:] == ["N/A"] * (5 - used)
        assert options[doc["correct_choice"]] == TEXTS[row["correct_choice"]]
    assert any(doc["option0"] != row["option0"] for doc, row in zip(docs, ROWS))


def test_prompt_and_score_use_the_shuffled_options(config, docs):
    aggregate = config["metric_list"][0]["aggregation"]
    for doc, row in zip(docs, ROWS):
        letter = chr(ord("A") + doc["correct_choice"])
        other = "B" if letter == "A" else "A"
        prompt = config["doc_to_text"](doc, config["lmms_eval_specific_kwargs"]["default"])
        assert f"\n{letter}. {TEXTS[row['correct_choice']]}\n" in prompt
        assert "N/A" not in prompt
        assert aggregate([config["process_results"](doc, [letter])["lvb_acc"]]) == 1
        assert aggregate([config["process_results"](doc, [other])["lvb_acc"]]) == 0


def test_shuffle_is_the_same_in_every_process(docs):
    code = f"import datasets; from lmms_eval.tasks.longvideobench.random_choice.utils import longvideobench_process_docs_random_choice as f; datasets.disable_caching(); print(f(datasets.Dataset.from_list({ROWS!r}))['correct_choice'][:])"
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=YAML_PATH.parents[4]).stdout
    assert output.strip().splitlines()[-1] == str([doc["correct_choice"] for doc in docs])
