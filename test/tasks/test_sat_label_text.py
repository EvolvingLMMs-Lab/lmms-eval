import pytest

from lmms_eval.tasks.sat.utils import MultiChoiceRegexFilter

OPTIONS = {"A": "a red car", "B": "a blue bike"}


def _read(response):
    regex_filter = MultiChoiceRegexFilter(regex_pattern=r"(\([A-Z]\))", group_select=0, ignore_case=True, ignore_punctuation=True)
    return regex_filter.apply([[response]], [{"question": "Which way did the camera turn?", "answers": list(OPTIONS.values())}])[0]


@pytest.mark.parametrize("response_format", ["{x} - {t}", "{x} – {t}", "{x}: {t}", "{x}. {t}", "{x}) {t}", "({x}) {t}", "{x} {t}", "{x}, {t}", "**{x}. {t}**"])
@pytest.mark.parametrize("letter", "AB")
def test_sat_keeps_reading_a_label_followed_by_its_option_text(letter, response_format):
    # The filter used to keep the first word of the reply, which is the letter here; the final-answer step must not lose it.
    assert _read(response_format.format(x=letter, t=OPTIONS[letter])) == letter
