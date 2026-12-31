"""realworldqa scores the number that an open reply states, also when it is a word or in a sentence."""

import pytest

from lmms_eval.tasks.realworldqa.utils import realworldqa_process_results


def _score(answer, reply):
    return realworldqa_process_results({"answer": answer}, [reply])["exact_match"]


@pytest.mark.parametrize("reply", ["2", "2.", "Two", "two.", "**2**", "There are 2 cars.", "There are two cars."])
def test_stated_number_is_credited(reply):
    assert _score("2", reply) == 1.0


@pytest.mark.parametrize("reply", ["3", "Three", "12", "2.5", "2 or 3", "There are three cars.", "Several", "Yes", ""])
def test_other_number_is_not_credited(reply):
    assert _score("2", reply) == 0.0


def test_number_with_a_unit_is_credited():
    assert _score("35", "35 mph") == 1.0


@pytest.mark.parametrize(("answer", "reply", "score"), [("Red", "red.", 1.0), ("Red", "Green", 0.0), ("Downhill", "Downhill", 1.0), ("Bus", "One", 0.0)])
def test_other_words_are_compared_as_before(answer, reply, score):
    assert _score(answer, reply) == score
