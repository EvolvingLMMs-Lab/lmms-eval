import random

import pytest

from lmms_eval.tasks.voicebench.utils import voicebench_process_results_mcq


@pytest.mark.parametrize(
    ("prompt", "response", "accuracy"),
    [
        ("First question", "That's a great start. Here's a revised version", 100.0),
        ("Second question", "E", 0.0),
    ],
)
def test_unparseable_response_counts_as_failure_and_gets_a_stable_guess(prompt: str, response: str, accuracy: float) -> None:
    doc = {"prompt": prompt, "reference": "D"}
    responses = [response]
    state = random.getstate()

    assert voicebench_process_results_mcq(doc, responses) == {"accuracy": accuracy, "failure rate": 100.0}
    assert voicebench_process_results_mcq(doc, responses) == {"accuracy": accuracy, "failure rate": 100.0}
    assert voicebench_process_results_mcq(doc, ["d"]) == {"accuracy": 100.0, "failure rate": 0.0}
    assert responses == [response]
    assert random.getstate() == state
