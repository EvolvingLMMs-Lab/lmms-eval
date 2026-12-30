"""Count benchmarks must read a number in full, not a part of it or several numbers joined."""

import pytest

from lmms_eval.tasks.pixmo_count.utils import pixmo_count_process_results
from lmms_eval.tasks.vlms_are_biased.utils import vlms_are_biased_process_results


@pytest.mark.parametrize(
    "response, answer, expected",
    [
        ("3", "3", 1.0),
        ("There are 3 cats.", "3", 1.0),
        ("3.0", "3", 1.0),
        ("2.5", "2", 0.0),
        ("0.5", "0", 0.0),
        ("1,200", "1", 0.0),
        ("three", "3", 0.0),
        ("", "3", 0.0),
    ],
)
def test_pixmo_count_reads_the_whole_number(response, answer, expected):
    assert pixmo_count_process_results({"answer": answer}, [response]) == {"acc": expected, "exact_match": expected}


@pytest.mark.parametrize(
    "response, truth, bias, accuracy, bias_ratio",
    [
        ("{5}", "5", "4", 1.0, 0.0),
        ("The dog has 5 legs.", "5", "4", 1.0, 0.0),
        ("The dog has 4 legs.", "5", "4", 0.0, 1.0),
        ("5.0", "5", "4", 1.0, 0.0),
        # Digits of different numbers, or of a decimal, are not one count.
        ("1 row and 0 columns", "10", "9", 0.0, 0.0),
        ("4.5", "45", "4", 0.0, 0.0),
        ("4.0", "5", "40", 0.0, 0.0),
        ("no idea", "5", "4", 0.0, 0.0),
    ],
)
def test_vlms_are_biased_does_not_join_digits(response, truth, bias, accuracy, bias_ratio):
    result = vlms_are_biased_process_results({"ground_truth": truth, "expected_bias": bias, "topic": "Animals"}, [response])
    assert (result["accuracy"]["score"], result["bias_ratio"]["score"]) == (accuracy, bias_ratio)
