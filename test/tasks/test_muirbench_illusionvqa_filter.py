import pytest

from lmms_eval.tasks.illusionvqa.utils import MultiChoiceRegexFilter as IllusionVQAFilter
from lmms_eval.tasks.muirbench.utils import MultiChoiceRegexFilter as MuirBenchFilter

DOC = {"options": ["A red car", "Two dogs", "A green tree", "None of the choices provided"]}


@pytest.mark.parametrize("filter_class", [MuirBenchFilter, IllusionVQAFilter])
@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("B. Two dogs", "B"),
        ("B - Two dogs", "B"),
        ("B – Two dogs", "B"),
        ("Answer. B. Two dogs", "B"),
        ("Answer B", "B"),
        # No stated letter: the reply is kept as it is.
        ("Two dogs", "Two dogs"),
        ("A dog - and a car", "A dog - and a car"),
        ("A-frame house", "A-frame house"),
        ("Answer A dog", "Answer A dog"),
    ],
)
def test_leading_option_label(filter_class, reply, expected):
    assert filter_class(regex_pattern="([A-Z])\\.").apply([[reply]], [DOC]) == [expected]
