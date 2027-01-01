"""VLMs Are Blind: score the answer in curly brackets that the prompts ask for.

The prompts end with "Please provide your answer in curly brackets, e.g. {a}" or
"Answer with a number in curly brackets, e.g., {5}". A reply that states the
answer after some words must be read from the brackets, not from the first letter
or number of the reply.
"""

import pytest

from lmms_eval.tasks.vlmsareblind import utils


def score(task, groundtruth, response):
    return utils.vlmsareblind_process_results({"task": task, "groundtruth": groundtruth}, [response])["accuracy"]


@pytest.mark.parametrize(
    "response, expected",
    [
        ("{S}", "s"),
        ("S", "s"),
        ("S.", "s"),
        ("**{s}**", "s"),
        ("The letter being circled is {S}.", "s"),
        ("In the word 'Subdermatoglyphic', the circled letter is {d}.", "d"),
    ],
)
def test_circled_letter_reads_the_letter_in_brackets(response, expected):
    assert utils.parse_response(response, "Circled Letter") == expected


def test_circled_letter_is_not_the_first_letter_of_a_sentence():
    assert utils.parse_response("The circled letter is S.", "Circled Letter") is None


@pytest.mark.parametrize("response", ["{subdermatoglyphic}", "{ubdermatoglyphic}", "{red}", "{}"])
def test_circled_letter_word_in_brackets_is_not_a_letter(response):
    # Replies of LiquidAI/LFM2-VL-450M on the "Subdermatoglyphic" rows.
    assert utils.parse_response(response, "Circled Letter") is None


@pytest.mark.parametrize("task", ["Line Plot Intersections", "Subway Connections", "Nested Squares"])
@pytest.mark.parametrize(
    "response, expected",
    [
        ("{2}", "2"),
        ("2", "2"),
        ("The 2 lines touch each other {3} times.", "3"),
        ("Counting from 1 to 4, the answer is {4}.", "4"),
    ],
)
def test_count_reads_the_number_in_brackets(task, response, expected):
    assert utils.parse_response(response, task) == expected


@pytest.mark.parametrize("task", ["Olympic Counting - Circles", "Olympic Counting - Pentagons"])
def test_count_without_brackets_reads_the_number(task):
    # These two prompts ask for the bare number.
    assert utils.parse_response("There are 5 circles.", task) == "5"


@pytest.mark.parametrize("task", ["Counting Grid - Blank Grids", "Counting Grid - Word Grids"])
@pytest.mark.parametrize(
    "response",
    [
        # The formats the two prompts ask for.
        "rows={4} columns={3}",
        "(4,3)",
        # Replies of Qwen/Qwen3.5-0.8B to these prompts.
        "4,3",
        "There are 4 rows and 3 columns.\n\n{4,3}",
        "There are 4 rows and 3 columns.\n\\boxed{[4, 3]}",
        "There are 4 rows and 3 columns.\nAnswer: rows={4} columns={3}",
        # The same answer with other brackets or separators.
        "**4, 3**",
        "{4}{3}",
        "{4}, {3}",
        "rows={4}, columns={3}",
        "rows = 4\ncolumns = 3",
    ],
)
def test_grid_reads_rows_and_columns(task, response):
    assert score(task, "4,3", response) == 1.0
    assert score(task, "3,4", response) == 0.0


def test_grid_prefers_the_requested_format():
    response = "The last cell is [2, 2], so rows={4} columns={3}"
    assert score("Counting Grid - Blank Grids", "4,3", response) == 1.0


@pytest.mark.parametrize("response", ["4", "{4}", "The grid has 4,3 or more cells.", "[4, 3, 5]", ""])
def test_grid_without_one_pair_is_not_an_answer(response):
    assert utils.parse_response(response, "Counting Grid - Blank Grids") is None


def test_score():
    assert score("Circled Letter", "S", "The letter being circled is {S}.") == 1.0
    assert score("Circled Letter", "T", "The letter being circled is {S}.") == 0.0
    assert score("Circled Letter", "S", "{subdermatoglyphic}") == 0.0
    assert score("Line Plot Intersections", "3", "The 2 lines touch each other {3} times.") == 1.0
