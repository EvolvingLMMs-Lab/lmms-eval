"""MMAU scoring on rows with two or five options, and on replies that restate an option.

The docs copy rows of the released dataset without the audio.
"""

import json
import random

import pytest

from lmms_eval.tasks.mmau.utils import mmau_process_results

# test_mini, id 81081c88-b914-46aa-8c47-0024c09fa99e
TWO_OPTIONS = {"question": "Which word appears first", "choices": json.dumps(["hammer", "Hannah"]), "answer": "Hannah", "task": "speech"}
# test_mini, id 3fe64f3d-282c-4bc8-a753-68f8f6c35652
FOUR_OPTIONS = {"question": "Based on the given audio, identify the source of the speaking voice.", "choices": json.dumps(["Man", "Woman", "Child", "Robot"]), "answer": "Man", "task": "sound"}
# test, id ac4b5375-4d80-43b7-a212-5a597b94942e; the answers of this split are not public
FIVE_OPTIONS = {"question": "Which of the following chords is augmented in the audio?", "choices": json.dumps(["A/E", "Em", "A", "Aaug", "C7/E"]), "answer": "NA", "task": "music"}
# test_mini, id 56c7b462-6f24-4572-ba96-21731f1c3d67
CHORDS = {"question": "Which chord in the audio serves as the tonic in the E minor key?", "choices": json.dumps(["G", "D", "E", "C"]), "answer": "E", "task": "music"}


def _score(doc, response):
    result = mmau_process_results(dict(doc), [response])
    return result["accuracy"]["overall"], result["submission"]["model_prediction"]


@pytest.mark.parametrize("response", ["", "I cannot tell from the audio", "C", "D"])
def test_unusable_reply_picks_one_of_the_two_options(response):
    random.seed(0)
    predictions = {_score(TWO_OPTIONS, response)[1] for _ in range(50)}
    assert predictions == {"hammer", "Hannah"}


def test_fifth_option_can_be_chosen():
    assert _score(FIVE_OPTIONS, "E")[1] == "C7/E"


@pytest.mark.parametrize("response", ["Hannah", "hannah.", " Hannah\n"])
def test_option_text_is_credited(response):
    assert {_score(TWO_OPTIONS, response) for _ in range(20)} == {(1.0, "Hannah")}


def test_text_of_a_wrong_option_scores_zero():
    assert {_score(TWO_OPTIONS, "hammer") for _ in range(20)} == {(0.0, "hammer")}


@pytest.mark.parametrize("response", ["A", "(A)", "A. Man", "The answer is A."])
def test_stated_letter_is_credited(response):
    assert _score(FOUR_OPTIONS, response) == (1.0, "Man")


def test_letter_wins_over_an_option_with_the_same_text():
    """The prompt asks for the letter, so "C" means the third option although the fourth one is the chord C."""
    assert _score(CHORDS, "C") == (1.0, "E")
