import pytest

from lmms_eval.tasks.tabverse.qa_suc import score_qa, score_suc


@pytest.mark.parametrize(
    "category, labels, response, exact, relaxed",
    [
        ("Simple Lookup", ["ice", "snow"], "notes</THINK> SNOW. It fell.", 1, 1),
        ("Simple Lookup", ["ice"], "iceman", 0, 0),
        ("Simple Lookup", ["ice"], "thin ice today", 0, 1),
        ("Simple Lookup", ["ice"], "notes</think>find ice</think>fire", 0, 0),
        ("Simple Lookup", ["1200"], "There were 1,200.", 0, 1),
        ("Simple Lookup", ["20"], "120 and 20%", 0, 0),
        ("Single-step Binary Verification", ["yes"], "either yes or no", 0, 0),
        ("Single-step Binary Verification", ["yes"], "yes or no", 1, 1),
        ("Simple Lookup", ["blue"], "Error: blue", 0, 0),
        ("Multi-Item Lookup", ["a", "b", "b"], "B; a\n b", 1, 1),
        ("Multi-Item Lookup", ["a", "b", "b"], "a,b", 0, 1),
        ("Multi-Item Lookup", ["a", "b"], "a only", 0, 0),
        ("Multi-Item Lookup", ["a", "b"], "a\nthinking</think>b", 1, 0),
        ("Multi-Item Lookup", ["a", "b"], "notes</think>more notes</think>error: a, b", 0, 0),
    ],
)
def test_qa(category, labels, response, exact, relaxed):
    assert score_qa({"question_category": category, "label": labels}, response) == {
        "exact_match": exact,
        "relaxed_accuracy": relaxed,
    }


@pytest.mark.parametrize(
    "subtask, gold, response, exact, field, relaxed",
    [
        ("table_partition", "x|y", 'draft</Think> Answer: "X" | \\y', 1, 1, 1),
        ("table_partition", "x|", "X", 0, 1, 1),
        ("table_first_cell", "ab", "table", 0, 0, 1),
        ("table_last_cell", "", "", 1, 0, 0),
        ("size_detection", "12|4", "4|12", 0, 0, 1),
        ("number_of_rows", 14, "114", 0, 0, 0),
        ("number_of_columns", 2, "2 | 9", 0, 1, 1),
        ("cell_lookup", "4|3", "column 3, row 4", 0, 0, 1),
        ("cell_lookup", "4|3", "row 4, column 6", 0, 0, 0.5),
        ("cell_lookup", "4|3", "(3, 4)", 0, 0, 0),
        ("cell_lookup", "4|3", "a</think>3|4</think>4|3", 0, 0, 1),
        ("cell_lookup", "4|3", "4", 0, 0.5, 0),
        ("reverse_lookup", "a", "error: a", 0, 0, 0),
        ("column_retrieval", "north", "NORTH", 1, 1, 1),
        ("column_retrieval", "north", "a</think>b</think>north</think>south", 0, 0, 0),
        ("row_retrieval", "100|3|hello", "100 | 32 | say hello", 0, 1 / 3, 2 / 3),
    ],
)
def test_suc(subtask, gold, response, exact, field, relaxed):
    assert score_suc({subtask: gold}, response, subtask) == {
        "exact_match": exact,
        "field_accuracy": field,
        "relaxed_accuracy": relaxed,
    }
