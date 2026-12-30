import pytest

from lmms_eval.tasks.medqa import utils


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("We rule out (A) and (B), leaving (D) as the best fit.", "D"),
        ("A. is excluded by normal labs. D. explains the biopsy findings.", "D"),
        ("Comparing A and B with E in this presentation.", "E"),
    ],
)
def test_medqa_parse_multi_choice_picks_last_occurrence_for_each_style(response, expected):
    assert utils._parse_multi_choice_response(response, ["A", "B", "C", "D", "E"]) == expected


def test_medqa_process_results_scores_last_parenthesized_option():
    doc = {
        "question": "Which drug is first-line?",
        "options": {"A": "Drug A", "B": "Drug B", "C": "Drug C", "D": "Drug D"},
        "answer_idx": "D",
    }
    response = "We rule out (A) and (B), leaving (D) as the most likely option."
    assert utils.medqa_process_results(doc, [response]) == {"accuracy": 1.0}


def test_medqa_doc_to_target_maps_list_options_and_normalizes_answer_idx():
    doc_list = {
        "options": ["Aspirin", "Ibuprofen", "Acetaminophen", "Naproxen"],
        "answer": "Acetaminophen",
    }
    assert utils.medqa_doc_to_target(doc_list) == "C"

    assert utils.medqa_doc_to_target({"answer_idx": " c "}) == "C"
    assert utils.medqa_doc_to_target({"answer_idx": "b"}) == "B"
    assert utils.medqa_doc_to_target({"options": {"A": "First", "B": "Second"}, "answer": "Second"}) == "B"
