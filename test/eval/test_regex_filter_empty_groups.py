"""A pattern can match while none of its groups captures text; that reply is unreadable, not an error."""

from pathlib import Path

import pytest

import lmms_eval
from lmms_eval.filters.extraction import ExtendedRegexFilter, MultiChoiceRegexFilter, RegexFilter
from lmms_eval.utils import load_yaml_config

TASKS = Path(lmms_eval.__file__).parent / "tasks"
TEMPLATES = ["mmlu_pro/_default_template_yaml", "mmlu/flan_cot_zeroshot/_mmlu_flan_cot_zeroshot_template_yaml"]
DOC = {"choices": ["red", "green"]}


@pytest.mark.parametrize("template", TEMPLATES)
@pytest.mark.parametrize(
    ("reply", "expected"),
    [("The answer is A.", "A"), ("The answer is B.", "B"), ("The answer is A", "[invalid]"), ("I do not know", "[invalid]")],
)
def test_strict_match_reads_or_rejects_every_reply(template: str, reply: str, expected: str) -> None:
    filters = load_yaml_config(str(TASKS / template))["filter_list"]
    pattern = next(f for f in filters if f["name"] == "strict-match")["filter"][0]["regex_pattern"]
    assert RegexFilter(pattern).apply([[reply]], [DOC]) == [[expected]]


def test_multi_choice_filter_tries_its_fallbacks_after_empty_groups() -> None:
    pattern = r"answer is (?:(A)|(B))?"
    replies = [["answer is A", "answer is red", "answer is unclear"]]
    assert MultiChoiceRegexFilter(pattern).apply(replies, [DOC]) == [["A", "(A)", "[invalid]"]]


def test_extended_filter_returns_an_empty_match() -> None:
    regex_filter = ExtendedRegexFilter(r"(A)?(B)?")
    assert regex_filter.find_match(regex_filter.regex, "none") == ""
