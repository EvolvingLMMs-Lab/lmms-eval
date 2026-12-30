"""The letter fallback picks the choice written last, in the form that matched it."""

import importlib

import pytest

TASKS = ["air_bench", "csbench", "mmau", "muchomusic", "sitebench", "super_gpqa"]
CHOICES = ["A", "B", "C", "D"]


@pytest.fixture(params=TASKS)
def parse(request):
    return importlib.import_module(f"lmms_eval.tasks.{request.param}.utils").parse_multi_choice_response


@pytest.mark.parametrize(
    "reply, expected",
    [
        # parenthesized
        ("I first leaned to (B), but on reflection (D) fits.", "D"),
        ("Not (D) but (B).", "B"),
        ("(A) is tempting, (C) is close, but (B) is what the image shows.", "B"),
        # letter with a period
        ("B. looked right, D. is right", "D"),
        ("D. looked right, B. is right", "B"),
        # bare letter, already worked
        ("not A but C", "C"),
        # one candidate, unchanged
        ("(C)", "C"),
    ],
)
def test_fallback_picks_the_last_choice(parse, reply, expected):
    assert parse(reply, CHOICES) == expected


def test_sitebench_colon_form_picks_the_last_choice():
    from lmms_eval.tasks.sitebench.utils import parse_multi_choice_response

    assert parse_multi_choice_response("B: no, D: yes", CHOICES) == "D"
    assert parse_multi_choice_response("D: no, B: yes", CHOICES) == "B"
