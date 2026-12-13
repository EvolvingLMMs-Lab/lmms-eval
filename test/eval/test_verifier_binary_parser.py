import pytest

from lmms_eval.verifiers.base import parse_binary_response
from lmms_eval.verifiers.gemini import GeminiVerifier
from lmms_eval.verifiers.openai import OpenAIVerifier


@pytest.mark.parametrize(
    "reply",
    [
        "Wrong; the correct answer is 42.",
        "The model's prediction is not correct.",
        "That isn't correct.",
        "0 - does not match the correct answer 12.",
        "0\n\nThe prediction says 12, but the reference answer is 21.",
        "0 / 1",
        "Score: 0 (the answer is 1.5).",
        "No, yesterday was Monday.",
        "The claim is not true.",
        "False; this statement is not true.",
        "10",
        "0.1",
        "v1",
        "INCORRECT",
        "NOT_ATTEMPTED",
        "Not attempted",
        "0",
        "[0]",
        "0分，答案是12",
        "No",
        "",
        "1 error found. Verdict: Wrong",
        "Yes, I checked it. Verdict: Incorrect",
        "Correct_or_not: Incorrect",
        "The prediction does not provide the correct number.\n0",
        "0\n\nCorrect answer: 1",
        "The prediction does not match the correct answer.",
    ],
)
def test_negative_and_non_verdict_replies_return_false(reply):
    assert parse_binary_response(reply) is False


@pytest.mark.parametrize(
    "reply",
    [
        "CORRECT",
        "Correct.",
        "**Correct**",
        "Verdict: Correct",
        "Correct_or_not: Correct",
        "1",
        " 1\n",
        "[1]",
        "**1**",
        "1.",
        "1.0",
        "Score: 1",
        "Score: 1. The model's 12 equals the reference 12.",
        "得分1",
        "1分",
        "Yes",
        "yes, it matches",
        "True",
        "No errors found. Verdict: Correct",
        "The incorrect option is B. Verdict: Correct",
        "0 mistakes.\nVerdict: **Correct**",
        'The response says "No," which matches the provided answer "No".\n\nCorrect',
        "Both values are 0.\n\n**Verdict:** 1",
        "The model prediction matches the correct answer exactly.",
    ],
)
def test_positive_verdicts_return_true(reply):
    assert parse_binary_response(reply) is True


def test_openai_and_gemini_verifiers_use_word_bounded_binary_parsing(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    openai_verifier = OpenAIVerifier(model="dummy", response_format="binary")
    gemini_verifier = GeminiVerifier(model="dummy", api_key="test-key", response_format="binary")

    for verifier in (openai_verifier, gemini_verifier):
        neg = verifier._parse("Wrong; the correct answer is 42.")
        assert neg.is_correct is False
        assert neg.score == 0.0

        pos = verifier._parse("CORRECT")
        assert pos.is_correct is True
        assert pos.score == 1.0
