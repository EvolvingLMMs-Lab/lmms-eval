from lmms_eval.tasks.csbench import utils

# lmms-lab-encoder/CSBench_MCQ row ID 5 and lmms-lab-encoder/CSBench_Assertion row ID 383, unchanged.
MCQ_DOC = {
    "Format": "Multiple-choice",
    "Question": "What categories are typically included in data types?",
    "A": "Structural type, atomic type, abstract data type",
    "B": "Atomic types, numeric types, character types",
    "C": "Boolean type, composite type, interface type",
    "D": "Character type, numeric type, enumeration type",
    "Answer": "C",
}
ASSERTION_DOC = {
    "Format": "Assertion",
    "Question": "In data structures, the logical structure can be divided into linear and non-linear structures.",
    "Answer": "True",
}


def test_mcq_prompt_asks_for_one_of_four_letters():
    prompt = utils.csbench_mcq_doc_to_text(MCQ_DOC, {})
    assert "where LETTER is one of A, B, C, or D." in prompt
    assert "one of A or B" not in prompt
    assert "\nC: Boolean type, composite type, interface type\nD: " in prompt


def test_assertion_prompt_still_asks_for_a_or_b():
    prompt = utils.csbench_assertion_doc_to_text(ASSERTION_DOC, {})
    assert "where LETTER is one of A or B." in prompt
