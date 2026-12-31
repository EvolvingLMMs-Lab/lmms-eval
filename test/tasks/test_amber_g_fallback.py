"""The AMBER discriminative scorer's fallback reads yes/no as whole words only."""

import collections

import pytest

utils = pytest.importorskip("lmms_eval.tasks.amber_g.utils")


def _score(response, truth):
    metrics = collections.defaultdict(int)
    utils.process_discriminative_task({"question_id": 0, "text": response}, {"type": "discriminative-hallucination", "truth": truth}, metrics)
    return metrics["qa_correct_score"]


@pytest.mark.parametrize(
    "response",
    ["I see eyes in the image.", "Yesterday it rained.", "I know nothing about it.", "The dog is not visible."],
)
def test_words_containing_yes_or_no_are_not_answers(response):
    assert _score(response, "yes") == 0
    assert _score(response, "no") == 0


@pytest.mark.parametrize(
    ("response", "truth"),
    [
        ("Yes, there is a dog.", "yes"),
        ("No, there is no dog.", "no"),
        ("The answer is yes", "yes"),
        ("I think yes, it is there", "yes"),
        ("I would say no here", "no"),
    ],
)
def test_whole_word_answers_are_still_read(response, truth):
    assert _score(response, truth) == 1
