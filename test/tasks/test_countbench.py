import pytest

from lmms_eval.tasks.countbench import utils


@pytest.mark.parametrize(
    "response, number, expected",
    [
        ("3", 3, 1.0),
        ("3.", 3, 1.0),
        (" 10.\n", 10, 1.0),
        ("There are 4 dogs.", 4, 1.0),
        ("seven", 7, 1.0),
        ("Seven.", 7, 1.0),
        ("13.", 10, 0.0),
        ("13", 3, 0.0),
        ("3", 13, 0.0),
        ("0", 3, 0.0),
        ("The answer is three.", 3, 1.0),
        ("<think>2 dogs? maybe 5</think>\n3.", 3, 1.0),
        ("I cannot tell.", 3, 0.0),
        ("", 3, 0.0),
        ("3 or 4", 3, 0.0),
        ("3-4", 3, 0.0),
        ("-3", 3, 0.0),
        ("25.0", 2, 0.0),
        ("20.5 kg, 7 pears", 7, 1.0),
    ],
)
def test_process_results_compares_the_parsed_count(response, number, expected):
    assert utils.countbench_process_results({"number": number}, [response]) == {"acc": expected}


def test_process_results_without_a_response_scores_zero():
    assert utils.countbench_process_results({"number": 3}, []) == {"acc": 0.0}
