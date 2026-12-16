from pathlib import Path

import datasets
import pytest

from lmms_eval.tasks.aime.utils import (
    doc_to_text,
    process_docs_aime_2024,
    process_results,
)
from lmms_eval.utils import load_yaml_config

AIME_DIR = Path(__file__).resolve().parents[2] / "lmms_eval" / "tasks" / "aime"

# One row in the shape Maxwell-Jia/AIME_2024 serves it: capitalised columns, integer answer.
HUB_ROW = {
    "ID": ["2024-II-4"],
    "Problem": ["Let $x,y$ and $z$ be positive real numbers. Find $m+n$."],
    "Solution": ["Denote $\\log_2(x) = a$ ..."],
    "Answer": [33],
}


@pytest.mark.parametrize("yaml_name", ["aime_2024_rebase.yaml", "aime_2024_agg8.yaml"])
def test_aime_2024_yaml_loads_its_functions(yaml_name):
    config = load_yaml_config(yaml_path=str(AIME_DIR / yaml_name), mode="full")
    assert config["process_docs"].__name__ == "process_docs_aime_2024"
    assert config["doc_to_text"].__name__ == "doc_to_text"


def test_process_docs_gives_the_fields_prompt_and_scorer_read():
    doc = process_docs_aime_2024(datasets.Dataset.from_dict(HUB_ROW))[0]
    assert doc_to_text(doc) == HUB_ROW["Problem"][0]
    assert process_results(doc, ["So the answer is $\\boxed{33}$."])["exact_match"] == 1
    assert process_results(doc, ["So the answer is $\\boxed{34}$."])["exact_match"] == 0
