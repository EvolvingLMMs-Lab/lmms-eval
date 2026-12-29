"""The option variants of Video-MMMU: prompt, target and the parsed reply must describe the same options."""

import subprocess
import sys
from pathlib import Path

import datasets
import pytest

from lmms_eval.tasks.videommmu import utils
from lmms_eval.tasks.videommmu.number_option.utils import extract_number_answer
from lmms_eval.utils import load_yaml_config

TASK_DIR = Path(utils.__file__).parent
SUBSETS = ("perception", "comprehension", "adaptation")

ROWS = [
    # Row dev_Biology_3 of the Perception subset, with the gold answer moved to J: the variants skipped I and J.
    {
        "id": "dev_Biology_3",
        "question": "How many carbon atoms do they have respectively?",
        "options": ["3, 3", "3, 4", "3, 5", "3, 6", "4, 3", "4, 4", "4, 5", "4, 6", "5, 5", "5, 6"],
        "answer": "J",
        "question_type": "multiple-choice",
    },
    # Row validation_Economics_2 (shortened) is the one row whose options are stored with their labels.
    {"id": "validation_Economics_2", "question": "Which order?", "options": ["A. (Q*, P1)", "B. (Q1, P1)", "C. (Q2, P2)"], "answer": "A", "question_type": "multiple-choice"},
    {"id": "validation_Math_1", "question": "Find x.", "options": [], "answer": "8.4", "question_type": "open"},
]
TEXTS = [ROWS[0]["options"], ["(Q*, P1)", "(Q1, P1)", "(Q2, P2)"]]


def _load(variant, subset):
    config = load_yaml_config(TASK_DIR / variant / f"{subset}.yaml", yaml_config=None, mode="full")
    docs = list(config["process_docs"](datasets.Dataset.from_list(ROWS)))
    prompts = [config["doc_to_text"](doc, config["lmms_eval_specific_kwargs"]["default"]) for doc in docs]
    return config, docs, prompts


def _score(config, doc, reply):
    return config["metric_list"][0]["aggregation"]([config["process_results"](doc, [reply])["mmmu_acc"]])


@pytest.mark.parametrize("subset", SUBSETS)
def test_number_option(subset):
    config, docs, prompts = _load("number_option", subset)
    for doc, prompt, texts, gold in zip(docs, prompts, TEXTS, ("10", "1")):
        assert "\n" + "\n".join(f"{i}. {text}" for i, text in enumerate(texts, 1)) in prompt
        assert "\nA. " not in prompt
        assert doc["answer"] == gold
        assert _score(config, doc, f"The answer is {gold}.") == 1
        assert _score(config, doc, f"{gold}. {texts[int(gold) - 1]}") == 1
        assert _score(config, doc, "2") == 0
    assert _score(config, docs[0], "J") == 0


@pytest.mark.parametrize("subset", SUBSETS)
def test_random_choice(subset):
    config, docs, prompts = _load("random_choice", subset)
    for doc, prompt, texts, gold in zip(docs, prompts, TEXTS, (9, 0)):
        assert sorted(doc["options"]) == sorted(texts)
        assert doc["options"][ord(doc["answer"]) - ord("A")] == texts[gold]
        assert f"\n{doc['answer']}. {texts[gold]}" in prompt
        assert _score(config, doc, doc["answer"]) == 1
    assert docs[0]["options"] != TEXTS[0]


@pytest.mark.parametrize("subset", SUBSETS)
def test_gt_none_option(subset):
    config, docs, prompts = _load("gt_none_option", subset)
    for doc, prompt, texts, gold in zip(docs, prompts, TEXTS, "JA"):
        assert f"\n{gold}. None" in prompt
        assert [option for option in doc["options"] if option != "None"] == [text for i, text in enumerate(texts) if i != ord(gold) - ord("A")]
        assert _score(config, doc, gold) == 1


@pytest.mark.parametrize("variant", ("number_option", "random_choice", "gt_none_option"))
def test_open_question_is_unchanged(variant):
    config, docs, _ = _load(variant, "adaptation")
    assert docs[2] == ROWS[2]
    assert _score(config, docs[2], "x is 8.4") == 1


def test_shuffle_is_the_same_in_every_process():
    code = f"import datasets; from lmms_eval.tasks.videommmu.random_choice.utils import videommmu_process_docs_random_choice as f; datasets.disable_caching(); print(f(datasets.Dataset.from_list({ROWS[:1]!r}))[0]['options'])"
    _, docs, _ = _load("random_choice", "perception")
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=TASK_DIR.parents[2]).stdout
    assert output.strip().splitlines()[-1] == str(docs[0]["options"])


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("10", "10"),
        ("(2)", "2"),
        ("**10**", "10"),
        (r"\boxed{7}", "7"),
        ("The answer is 9.", "9"),
        ("There are 3 people, so the answer is 2", "2"),
        ("A force T_A of 5 N acts.\n\nThe answer is 8.", "8"),
        # The text of an option can hold other option numbers.
        ("6. 4, 4", "6"),
        ("The answer is 6. 4, 4", "6"),
        ("4, 4", ""),
        # The numbers of the steps of an explanation are not answers.
        ("**1. Read the values:**\n4 and 5 atoms.\n\n**2. Compare them:**\nThe ratio is", ""),
        ("1. Read the values.\n2. Compare them.\n\nThe answer is 7.", "7"),
        ("7. 4, 5\n\nExplanation:\n1. Read the values.\n2. Compare them.", "7"),
        # No option number is stated.
        ("11", ""),
        ("0", ""),
        ("2.5", ""),
        ("3 apples are shown", ""),
        ("1 or 2", ""),
        ("B", ""),
        ("The answer is C.", ""),
        ("", ""),
    ],
)
def test_extract_number_answer(reply, expected):
    assert extract_number_answer(reply, TEXTS[0]) == expected
