"""HiPhO prompt: the model sees the exam question, not the examiners' marking scheme."""

import pytest

from lmms_eval.tasks.hipho import utils

# Shortened from IPhO_2025_1_A_1 of HY-Wan/HiPhO.
DOC = {
    "context": "We assume that the hydrogen atom consists of a non-relativistic electron orbiting a fixed proton.",
    "question": "Determine the electron's velocity $v$ in a circular orbit of radius $r$.",
    "marking": [["Award 0.1 pt if the answer gives the correct expression for the electron's velocity: $v = \\sqrt{\\frac{e^2}{4\\pi\\varepsilon_0 m_e r}}$. Otherwise, award 0 pt."]],
    "information": "Speed of light in vacuum: $c = 2.99792458 \\times 10^8$",
    "answer": ["\\boxed{$v = \\sqrt{\\frac{e^2}{4 \\pi \\varepsilon_0 m_e r}}$}"],
}


def test_marking_scheme_is_not_sent_to_the_model():
    prompt = utils.hipho_doc_to_text(DOC)
    assert "Award" not in prompt
    assert "\\sqrt" not in prompt


@pytest.mark.parametrize("marking", ["", "None", None, []])
def test_prompt_does_not_depend_on_the_marking_scheme(marking):
    assert utils.hipho_doc_to_text({**DOC, "marking": marking}) == utils.hipho_doc_to_text(DOC)


def test_context_question_and_information_are_sent_in_order():
    prompt = utils.hipho_doc_to_text(DOC)
    positions = [prompt.index(DOC[key]) for key in ("context", "question", "information")]
    assert positions == sorted(positions)
