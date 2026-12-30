"""MMVU rule-layer scoring: only replies that really state the reference are credited.

Before this check, an empty reply was a "substring" of every reference and a one-letter reply was a
substring of most of them, so both were scored correct and never reached the GPT judge.
"""

from types import SimpleNamespace

import pytest

from lmms_eval.tasks.mmvu import utils


def open_ended(answer):
    return {"id": "q1", "question_type": "open-ended", "question": "Which one?", "answer": answer, "video_path": "videos/Computer_Science/q1.mp4"}


def rule_based(answer, reply):
    return utils.evaluate_with_rule_based(open_ended(answer), reply)


class StubJudge:
    """Stands in for the GPT judge and records what it was asked to grade."""

    def __init__(self, verdict):
        self.verdict = verdict
        self.predictions = []

    def __call__(self, question, prediction, ground_truth):
        self.predictions.append(prediction)
        return SimpleNamespace(is_correct=self.verdict)


@pytest.fixture
def judge(monkeypatch):
    stub = StubJudge(verdict=False)
    monkeypatch.setattr(utils, "_get_pipeline", lambda: stub)
    return stub


@pytest.mark.parametrize("reply", ["", " ", "\n\t "])
@pytest.mark.parametrize("answer", ["Depth-First Search (DFS)", "capacitor", "2.4", "n + k"])
def test_empty_reply_is_not_accepted_by_the_rule_layer(answer, reply):
    assert rule_based(answer, reply) is False


@pytest.mark.parametrize(
    "answer, reply",
    [
        ("Depth-First Search (DFS)", "a"),
        ("Depth-First Search (DFS)", "-"),
        ("Depth-First Search (DFS)", "first"),
        ("High-pass filter", "a"),
        ("High-pass filter", "filter"),
        ("capacitor", "cap"),
        ("capacitor", "t"),
        ("lunar eclipse", "e"),
        ("Gastro-Oesophageal Reflux Disease (GORD)", "gord"),
    ],
)
def test_fragment_of_the_reference_is_not_accepted_by_the_rule_layer(answer, reply):
    assert rule_based(answer, reply) is False


@pytest.mark.parametrize("reply", ["qwerty nonsense", "a", "k = n"])
def test_answer_made_only_of_short_words_is_not_matched_vacuously(reply):
    # Every word of "n + k" is 2 characters or fewer, so the word-level check had nothing to compare.
    assert rule_based("n + k", reply) is False


@pytest.mark.parametrize(
    "answer, reply",
    [
        ("Depth-First Search (DFS)", "Depth-First Search (DFS)"),
        ("Depth-First Search (DFS)", "  depth-first   SEARCH (dfs) "),
        ("Depth-First Search (DFS)", "The algorithm is depth-first search (DFS)."),
        ("capacitor", "It is a capacitor."),
        ("2.4 m/s", "2.40 m/s"),
        ("lunar eclipse", "an eclipse of the lunar kind"),
        ("O(n²)", "The complexity is O(n^2)"),
        ("n + k", "n + k"),
    ],
)
def test_correct_replies_are_still_accepted(answer, reply):
    assert rule_based(answer, reply) is True


def test_empty_reply_is_left_to_the_judge(judge):
    correct, method = utils.evaluate_with_llm_judge(open_ended("Depth-First Search (DFS)"), "")
    assert (correct, method) == (False, "gpt-based")
    assert judge.predictions == [""]


def test_fragment_is_left_to_the_judge_which_can_still_accept_it(judge):
    judge.verdict = True
    correct, method = utils.evaluate_with_llm_judge(open_ended("Gastro-Oesophageal Reflux Disease (GORD)"), "GORD")
    assert (correct, method) == (True, "gpt-based")
    assert judge.predictions == ["GORD"]


def test_exact_answer_is_accepted_without_calling_the_judge(judge):
    correct, method = utils.evaluate_with_llm_judge(open_ended("Depth-First Search (DFS)"), "Depth-First Search (DFS)")
    assert (correct, method) == (True, "rule-based")
    assert judge.predictions == []


def test_process_results_scores_an_empty_reply_as_incorrect(judge):
    result = utils.mmvu_process_results(open_ended("capacitor"), [""])["accuracy"]
    assert result["correct"] == 0
    assert result["eval_method"] == "gpt-based"


CHOICES = {"A": "mitosis", "B": "meiosis", "C": "binary fission", "D": "budding", "E": "fragmentation"}


def score_choice(reply, gold):
    doc = {"id": "q1", "video_path": "videos/Biology/q1.mp4", "question_type": "multiple-choice", "answer": gold, "choices": CHOICES}
    return utils.mmvu_process_results(doc, [reply])["accuracy"]


@pytest.mark.parametrize(
    "reply, stated",
    [
        ("C", "C"),
        ("(C) binary fission", "C"),
        ("binary fission.", "C"),
        ("Option B (meiosis) and option D are wrong; the answer is C.", "C"),
        ("The answer is C. The cell divides by binary fission, not as a result of mitosis.", "C"),
        ("First I guess A.\n\nBut the video shows splitting.\n\nTherefore, the final answer is: C", "C"),
        ("N/A", "N/A"),
        ("It is not mitosis.", "N/A"),
    ],
)
def test_only_the_stated_option_is_credited(reply, stated):
    assert [gold for gold in CHOICES if score_choice(reply, gold)["correct"]] == ([stated] if stated in CHOICES else [])
    assert score_choice(reply, "A")["pred_answer"] == stated


# Option shapes from the validation split: validation_158 ends in " .", validation_552 is wrapped in "( ... )".
PADDED_CHOICES = {
    "A": "Users of this language may form a stronger spatial perception of absolute directions .",
    "B": "( omega_f = omega_0 )",
    "C": "( omega_f = dfrac{I_0}{I_0 + 2mL^2} omega_0 )",
    "D": "budding",
    "E": "fragmentation",
}


@pytest.mark.parametrize(
    "reply, stated",
    [
        ("Users of this language may form a stronger spatial perception of absolute directions", "A"),
        ("Users of this language may form a stronger spatial perception of absolute directions .", "A"),
        ("omega_f = omega_0", "B"),
        ("( omega_f = omega_0 )", "B"),
        ("omega_f = dfrac{I_0}{I_0 + 2mL^2} omega_0", "C"),
    ],
)
def test_option_text_with_padded_punctuation_is_matched(reply, stated):
    doc = {"id": "q1", "video_path": "videos/Biology/q1.mp4", "question_type": "multiple-choice", "answer": stated, "choices": PADDED_CHOICES}
    assert utils.mmvu_process_results(doc, [reply])["accuracy"]["pred_answer"] == stated
    assert [g for g in PADDED_CHOICES if utils.mmvu_process_results({**doc, "answer": g}, [reply])["accuracy"]["correct"]] == [stated]


@pytest.mark.parametrize(
    "answer, reply",
    [
        ("mitosis", "It is not mitosis, it is meiosis."),
        ("5", "15"),
        ("17 bits", "16 bits"),
        ("1/2", "1/3"),
        ("10^5", "10^2"),
        ("capacitor", "A capacitor would store charge.\n\nFinal Answer: resistor"),
        ("mitosis", "It is not mitosis."),
        ("mitosis", "mitosis or something else."),
        ("mitosis", "Could it be mitosis? Final Answer: unknown"),
    ],
)
def test_partial_negated_or_alternative_answers_are_not_accepted_by_rules(answer, reply):
    assert rule_based(answer, reply) is False


@pytest.mark.parametrize(
    "answer",
    [
        "mitosis",
        "5",
        "17 bits",
        "1/2",
        "10^5",
        "capacitor",
        "Depth-First Search (DFS)",
        "n + k",
        "O(n²)",
        "lunar eclipse",
    ],
)
def test_the_answer_is_the_reference_is_accepted(answer):
    assert rule_based(answer, f"The answer is {answer}.") is True


def test_explicit_final_answer_is_used_for_reasoning_replies():
    assert rule_based("5", "First I thought 15, but the cell count is clear.\n\nFinal Answer: 5") is True
    assert rule_based("capacitor", "A capacitor would store charge.\n\nFinal Answer: resistor") is False
