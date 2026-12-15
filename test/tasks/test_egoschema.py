"""EgoSchema scoring reads a reply that restates an option's text.

In EgoSchema "C" is the camera wearer, so most options start with "C ".
The doc below copies the first row of the Subset test split; no data or video is loaded.
"""

import pytest

from lmms_eval.tasks.egoschema.utils import egoschema_process_results_generation

DOC = {
    "question_idx": "00000",
    "question": "Taking into account all the actions performed by c, what can you deduce about the primary objective and focus within the video content?",
    "video_idx": "0074f737-11cb-497d-8d07-77c3a8127391",
    "option": ["A. C is cooking.", "B. C is doing laundry.", "C. C is cleaning the kitchen.", "D. C is cleaning dishes.", "E. C is cleaning the bathroom."],
    "answer": "3",
}


def _pred(response):
    return egoschema_process_results_generation(DOC, [response])["score"]["pred"]


@pytest.mark.parametrize("response", ["D", "The answer is D.", "D. C is cleaning dishes."])
def test_stated_letter_is_credited(response):
    assert _pred(response) == 3


@pytest.mark.parametrize("response", ["C is cleaning dishes.", "c is cleaning dishes", "C is cleaning dishes after the meal."])
def test_option_text_is_credited_instead_of_camera_wearer_c(response):
    assert _pred(response) == 3


def test_option_text_of_option_c_is_still_read_as_c():
    assert _pred("C is cleaning the kitchen.") == 2


# Real Subset rows hold options such as "C scoops clay into the brick mold." next to a longer option that starts the same way.
NESTED_DOC = {
    "question_idx": "00001",
    "question": "What is the key step that c repeats in the video?",
    "video_idx": "nested",
    "option": ["A. C cleans the brick mold.", "B. C mixes mortar.", "C. C pours water into the brick mold.", "D. C scoops clay into the brick mold.", "E. C scoops clay into the brick mold, then removes clay from it."],
    "answer": "4",
}


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("C scoops clay into the brick mold, then removes clay from it.", 4),
        ("c scoops clay into the brick mold, then removes clay from it", 4),
        ("C scoops clay into the brick mold.", 3),
        ("c scoops clay into the brick mold", 3),
    ],
)
def test_option_text_contained_in_a_longer_option_text(response, expected):
    # Without a unique text match the parser falls back to random.choice, so repeat the call.
    assert {egoschema_process_results_generation(NESTED_DOC, [response])["score"]["pred"] for _ in range(40)} == {expected}
