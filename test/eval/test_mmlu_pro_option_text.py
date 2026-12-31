"""Test the option-text fallback used by the MMLU-Pro group metric."""

from pathlib import Path

import pytest

from lmms_eval.tasks.mmlu_pro import utils
from lmms_eval.utils import load_yaml_config


def flexible_filter(**overrides):
    template = Path(utils.__file__).with_name("_default_template_yaml")
    filters = load_yaml_config(str(template))["filter_list"]
    config = next(f for f in filters if f["name"] == "flexible-extract")["filter"][0].copy()
    filter_cls = config.pop("function")
    return filter_cls(**{**config, **overrides})


def test_health_option_text_can_start_with_another_choice():
    # Health 6475: F is the key, but the model selected J.
    doc = {"options": ["3 in 4", "1 in 3", "2 in 3", "2 in 4", "1 in 10", "1", "3 in 3", "4 in 4", "1 in 4", "1 in 2"]}
    replies = [" 1 in 2.", "1 in 2", "1", "1 in 4", "the answer is (J)"]
    assert flexible_filter().apply([replies], [doc]) == [["(J)", "(J)", "(F)", "(I)", "(J)"]]


def test_full_option_preserves_decimal_points_and_matches_per_document():
    docs = [{"options": ["1.92", "19.2"]}, {"options": ["19.2", "1.92"]}]
    replies = ["1.92", "19.2", "1.92."]
    assert flexible_filter().apply([replies, replies], docs) == [["(A)", "(B)", "(A)"], ["(B)", "(A)", "(B)"]]


@pytest.mark.parametrize(
    ("options", "reply", "expected"),
    [
        (["3%", "32%"], "32%", "(B)"),
        (["Lamina I.", "Lamina IX"], "  lamina ix  ", "(B)"),
        (["low", "low density"], "low density", "(B)"),
        (["low", "low."], "low.", "(B)"),
        (["low", "low."], "low", "(A)"),
        (["low", "low density", "LOW DENSITY"], "low density", "(A)"),  # Ambiguous text keeps the existing fallback.
        (["one (B)", "two"], "one (B)", "(B)"),  # The primary regex still takes precedence.
        (["low", "low density"], "low density, so the answer is (A)", "(A)"),
        (["low", "low density"], "Answer: B", "(B)"),
        (["low", "high"], "I picked high", "(B)"),
        (["low", "high"], "", "[invalid]"),
        (["low", "high"], "unsure", "[invalid]"),
    ],
)
def test_flexible_extraction(options, reply, expected):
    assert flexible_filter().apply([[reply]], [{"options": options}]) == [[expected]]


def test_text_matching_respects_filter_settings():
    doc = {"options": ["red", "red apple"]}
    f = flexible_filter(ignore_case=False, ignore_punctuation=False)
    assert f.apply([["RED APPLE", "red apple", "red apple."]], [doc]) == [["[invalid]", "(B)", "(A)"]]
