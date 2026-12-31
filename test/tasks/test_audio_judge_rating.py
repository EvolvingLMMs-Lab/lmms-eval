"""alpaca_audio, openhermes and clotho_asqa_test_v2 score the judge's "Rating:" line, not a digit in its explanation."""

import importlib

import pytest

AGGREGATES = [
    ("alpaca_audio", "alpaca_audio_aggregate_results"),
    ("openhermes", "openhermes_aggregate_results"),
    ("clotho_aqa", "clotho_aqa_v2_aggregate_results"),
]

# The judge prompt asks for "Explanation: ..." and then "Rating: (int)".
REPLIES = [
    # Shortened from gpt-4o replies in AudioBench's published logs.
    ('Explanation: The reference answer is "1775," while the model\'s answer is "The American Revolution started in 1775." I think the model\'s answer is highly accurate.\n\nRating: 5', 5),
    ("Explanation: The reference answer states that the lowest integer that cannot be represented as the sum of two prime numbers is 1. The model's answer does not address the question.\n\nRating: 0", 0),
    ("Explanation: The model's answer matches the reference answer.\n\nRating: 4", 4),
    ("**Explanation:** The reference answer is 2 dogs, while the model's answer is 3 dogs.\n\n**Rating:** 1", 1),
    ("4", 4),
    # No rating to read.
    ("Explanation: The reference answer is 5, while the model's answer is 5.", 0),
    ("I cannot rate this answer.", 0),
]


@pytest.mark.parametrize("task, aggregate", AGGREGATES)
@pytest.mark.parametrize("reply, rating", REPLIES)
def test_judge_rating_is_read_from_the_rating_line(task, aggregate, reply, rating):
    score = getattr(importlib.import_module(f"lmms_eval.tasks.{task}.utils"), aggregate)
    assert score([{"eval_answer": reply, "model_name": "gpt-4o"}]) == rating * 20
