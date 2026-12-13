"""Regression tests for JMMMU-Pro multiple-choice answer parsing."""

import pytest

from lmms_eval.tasks._task_utils.mmmu_mcq_utils import parse_jmmmu_pro_multi_choice_response
from lmms_eval.tasks.jmmmu_pro.utils import jmmmu_pro_process_results

TEN_CHOICES = list("ABCDEFGHIJ")


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        # Japanese explicit answers followed directly by Japanese characters (no ASCII word boundary).
        ("答えはBです。", "B"),
        ("正解はCである。", "C"),
        ("解答はDとなります。", "D"),
        ("したがって、答えはEです。", "E"),
        ("A. 選択肢1\nB. 選択肢2\n答えはBです。", "B"),
        ("選択肢Aを検討します。正解はCです。", "C"),
        ("答えは選択肢Fです。", "F"),
        ("答え: 【Ｇ】", "G"),
        # Final explicit answer wins over earlier mentions or English prose.
        ("答え: A ではなく、答え: C", "C"),
        ("We can answer a question about the scan.\n答え: D", "D"),
        ("The answer is C because the image is valid.", "C"),
        # Standard container and formatting variants.
        ("答え: B", "B"),
        ("**Answer: C**", "C"),
        ("\\boxed{C}", "C"),
        ("<answer>C</answer>", "C"),
        ("The answer is C.", "C"),
        # Standalone Japanese fallback without an explicit keyword.
        ("以上より、選択肢Bが正しい。", "B"),
        ("図からCとわかる。", "C"),
        ("Ｂ", "B"),
    ],
)
def test_jmmmu_pro_reads_stated_japanese_and_english_answers(response: str, expected: str) -> None:
    assert parse_jmmmu_pro_multi_choice_response(response, TEN_CHOICES) == expected


@pytest.mark.parametrize(
    "response",
    [
        "",
        "   ",
        "This is a normal ECG.",
        "The patient has anemia.",
        "The lesion appears benign and valid.",
        "A patient presents with fever.",
        "I think the scan shows swelling.",
        "Elevated D-dimer and B-cell counts.",
        "The answer is a normal lung.",
    ],
)
def test_jmmmu_pro_does_not_read_word_letters_or_articles_as_options(response: str) -> None:
    assert parse_jmmmu_pro_multi_choice_response(response, TEN_CHOICES) == "X"


def test_jmmmu_pro_rejects_unoffered_letter() -> None:
    assert parse_jmmmu_pro_multi_choice_response("答えはEです。", list("ABCD")) == "X"


def test_jmmmu_pro_process_results_scores_japanese_reply_and_rejects_prose() -> None:
    doc = {
        "id": "test_Clinical_Medicine_1",
        "options": str([f"選択肢{i}" for i in range(1, 11)]),
        "answer": "G",
        "question_type": "multiple-choice",
    }
    assert jmmmu_pro_process_results(doc, ["答えはGです。"])["correct"] is True
    assert jmmmu_pro_process_results(doc, ["This is a normal ECG."])["correct"] is False


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        # Forms the previous parser read; the rewrite must keep reading them.
        ("Answer C", "C"),
        ("答え C", "C"),
        ("Final: B", "B"),
        ("ans: B", "B"),
        ("答え：【C】", "C"),
        ("答え: b", "B"),
        ("**答え:** E", "E"),
        # The Japanese copula may follow a space.
        ("答えは B です。", "B"),
        # A later explicit answer replaces an earlier one, also across lines.
        ("答え: A\n再検討すると\n答え: B", "B"),
    ],
)
def test_jmmmu_pro_keeps_reading_the_forms_the_old_parser_read(response: str, expected: str) -> None:
    assert parse_jmmmu_pro_multi_choice_response(response, TEN_CHOICES) == expected
