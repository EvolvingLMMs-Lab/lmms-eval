"""MathVista float answers are rounded with the row's ``precision``.

AI4Math/MathVista stores ``precision`` as float64 (1.0 or 2.0 on float rows,
NaN elsewhere), and ``round(x, 1.0)`` raises TypeError. The rows below are
copied from the testmini split. Replies that are plain numbers are parsed
without the GPT extractor, so these tests make no network calls.
"""

import pytest


def _doc(pid, answer, answer_type, precision, question_type="free_form", choices=None):
    return {
        "pid": pid,
        "query": f"question {pid}",
        "question_type": question_type,
        "answer_type": answer_type,
        "choices": choices,
        "answer": answer,
        "precision": precision,
        "metadata": {
            "split": "testmini",
            "language": "english",
            "source": "src",
            "category": "math-targeted-vqa",
            "task": "geometry problem solving",
            "context": "geometry diagram",
            "grade": "high school",
            "skills": ["geometry reasoning", "algebraic reasoning"],
        },
    }


FLOAT_DOCS = [_doc("1", "1.2", "float", 1.0), _doc("108", "51.04", "float", 2.0), _doc("833", "-4.3", "float", 1.0)]
NAN = float("nan")
OTHER_DOCS = [
    _doc("2", "1000", "integer", NAN),
    _doc("3", "145°", "text", NAN, question_type="multi_choice", choices=["35°", "55°", "125°", "145°"]),
]


@pytest.fixture
def utils(monkeypatch):
    # The evaluator builds its judge client at import time and needs a key.
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test")
    from lmms_eval.tasks.mathvista import utils

    def no_judge(*args, **kwargs):
        raise AssertionError("plain numeric replies must not reach the GPT extractor")

    monkeypatch.setattr(utils.mathvista_evaluator, "get_chat_response", no_judge)
    return utils


def _score(utils, doc, reply):
    return utils.mathvista_process_results(doc, [reply])["llm_as_judge_eval"]


@pytest.mark.parametrize(("doc", "reply"), [(FLOAT_DOCS[0], "1.2"), (FLOAT_DOCS[1], "51.04"), (FLOAT_DOCS[2], "-4.30")])
def test_correct_float_reply_is_scored_correct(utils, doc, reply):
    result = _score(utils, doc, reply)
    assert result["prediction"] == doc["answer"]
    assert result["true_false"] is True


def test_float_reply_is_rounded_to_the_row_precision(utils):
    assert _score(utils, FLOAT_DOCS[0], "1.23")["prediction"] == "1.2"
    assert _score(utils, FLOAT_DOCS[1], "51.0449")["prediction"] == "51.04"


def test_wrong_float_reply_is_still_wrong(utils):
    result = _score(utils, FLOAT_DOCS[0], "1.3")
    assert result["prediction"] == "1.3"
    assert result["true_false"] is False


@pytest.mark.parametrize(("doc", "reply"), [(OTHER_DOCS[0], "1000"), (OTHER_DOCS[1], "145°")])
def test_integer_and_multi_choice_replies_keep_their_score(utils, doc, reply):
    result = _score(utils, doc, reply)
    assert result["prediction"] == doc["answer"]
    assert result["true_false"] is True


def test_aggregate_counts_float_questions(utils):
    docs = FLOAT_DOCS + OTHER_DOCS
    replies = ["1.2", "51.04", "-4.3", "1000", "35°"]
    results = [_score(utils, doc, reply) for doc, reply in zip(docs, replies)]
    assert utils.mathvista_aggregate_results(results, None) == 80.0
