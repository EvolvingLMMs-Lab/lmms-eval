"""CharXiv descriptive evaluation asks all four questions for each figure."""

from collections import Counter, defaultdict

import pytest
from datasets import Dataset

from lmms_eval.tasks.charxiv import utils
from lmms_eval.tasks.charxiv.reasoning import utils as cot_utils


@pytest.mark.parametrize("module", [utils, cot_utils], ids=["standard", "cot"])
@pytest.mark.parametrize("n", [8, 6])
def test_descriptive_process_docs_asks_each_question_once_per_figure(module, n):
    rows = []
    for i in range(n):
        row = {
            "figure_path": f"images/{i}.jpg",
            "subplot_loc": None if i % 2 == 0 else "the left plot",
            "subplot_row": 1,
            "subplot_col": 2,
        }
        for slot in range(1, 5):
            row[f"descriptive_q{slot}"] = slot
            row[f"descriptive_a{slot}"] = f"figure {i}, answer {slot}"
        rows.append(row)

    processed = module.charxiv_descriptive_process_docs(Dataset.from_list(rows))

    assert len(processed) == 4 * n
    has_qid = "qid" in processed.column_names
    questions = defaultdict(Counter)
    for doc in processed:
        qid = doc["qid"] if has_qid else None
        questions[doc["figure_path"]][qid, doc["descriptive_q"], doc["descriptive_a"]] += 1
    for i, row in enumerate(rows):
        subplot_loc = [1, 2] if row["subplot_loc"] is None else row["subplot_loc"]
        expected = Counter((slot if has_qid else None, module.descriptive_query_helper(slot, subplot_loc), f"figure {i}, answer {slot}") for slot in range(1, 5))
        assert questions[row["figure_path"]] == expected
