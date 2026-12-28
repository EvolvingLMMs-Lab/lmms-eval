"""MM-Vet v2 LLM-judge scoring when the judge fails or replies without a score.

The task's real ``mmvet_process_results`` and ``get_chat_response`` run; only the
judge call itself (``server.evaluate``) is replaced.
"""

import importlib.util

import pytest

from lmms_eval.llm_judge.protocol import Response

# Row 0 of whyu/mm-vet-v2 (split test). The dataset names its row id ``id``; it has no ``question_id``.
DOC = {"id": "v2_0", "question": "What is x in the equation?<IMG><image_0>", "answer": "-1<AND>-5", "capability": ["ocr", "math"]}
PREDICTION = "Factoring gives (x + 1)(x + 5) = 0, so x = -1 or x = -5."


class _Judge:
    """Stands in for the judge model: answers every request with a fixed reply, or raises it."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    def evaluate(self, request):
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return Response(content=self.reply, model_used="judge")


@pytest.fixture(scope="module")
def mmvetv2_module():
    """The task module, built once from a test environment without touching the cached import."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("API_TYPE", "openai")
        patch.setenv("OPENAI_API_KEY", "test-key")
        patch.delenv("OPENAI_API_URL", raising=False)
        patch.delenv("OPENAI_API_BASE", raising=False)
        spec = importlib.util.find_spec("lmms_eval.tasks.mmvetv2.utils")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


@pytest.fixture
def mmvetv2(mmvetv2_module, monkeypatch):
    """The task module with its retry sleeps skipped."""
    monkeypatch.setattr(mmvetv2_module.time, "sleep", lambda seconds: None)
    return mmvetv2_module


def _score(module, monkeypatch, reply):
    judge = _Judge(reply)
    monkeypatch.setattr(module, "server", judge)
    return module.mmvet_process_results(DOC, [PREDICTION])["gpt_eval_score"], judge


def test_a_numeric_judge_reply_is_the_score(mmvetv2, monkeypatch):
    result, judge = _score(mmvetv2, monkeypatch, "1.0")

    assert result["score"] == 1.0
    assert result["question_id"] == "v2_0"
    assert judge.calls == 1


@pytest.mark.parametrize("reply", ["", ConnectionError("judge unreachable")], ids=["empty-reply", "judge-error"])
def test_a_judge_that_returns_nothing_scores_zero_instead_of_crashing(mmvetv2, monkeypatch, reply):
    """``get_chat_response`` returns "" after its retries; the sample scores 0 and the run goes on."""
    result, judge = _score(mmvetv2, monkeypatch, reply)

    assert result["score"] == 0.0
    assert result["question_id"] == "v2_0"
    assert judge.calls == 3


def test_a_reply_without_a_leading_number_scores_zero_after_the_retries(mmvetv2, monkeypatch):
    """The parser reads the first word; "Score: 0.5" never parses, so each retry raises the temperature until it gives up."""
    result, judge = _score(mmvetv2, monkeypatch, "Score: 0.5")

    assert result["score"] == 0.0
    assert result["question_id"] == "v2_0"
    assert judge.calls > 1
