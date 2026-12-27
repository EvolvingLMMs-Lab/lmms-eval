"""HR-Bench answer matching when the judge cannot name an option.

The task's real ``hrbench_process_results`` and ``HRBenchEval.get_chat_response`` run;
only the judge's HTTP call (``_post_request``) is replaced.
"""

import pytest
import requests

from lmms_eval.tasks.hrbench import utils

# Row 0 of DreamMr/HR-Bench (hr_bench_4k.parquet), without its image.
DOC = {"index": 0, "answer": "A", "question": "What is the number displayed above the entrance where the woman is standing?", "A": "27B", "B": "37B", "C": "27D", "D": "27E", "category": "single", "cycle_category": 0}
# A reply the local rules cannot map to an option, so the judge is asked.
REPLY = "The woman is standing under a sign above the door."


class _Judge:
    """Stands in for the judge endpoint: answers with a fixed reply, or raises it."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    def __call__(self, payload):
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return {"choices": [{"message": {"role": "assistant", "content": self.reply}}]}


def _score(monkeypatch, judge_reply, model_reply=REPLY):
    judge = _Judge(judge_reply)
    monkeypatch.setattr(utils.hrbench_evaluator, "_post_request", judge)
    return utils.hrbench_process_results(DOC, [model_reply]), judge


def test_a_reply_the_rules_can_read_is_scored_without_the_judge(monkeypatch):
    result, judge = _score(monkeypatch, "B", model_reply="The number above the entrance is 27B.")

    assert result["single"]["gpt_score"] == 1
    assert judge.calls == 0


@pytest.mark.parametrize(("judge_reply", "score"), [("A", 1), ("B", 0)])
def test_the_judge_letter_is_scored(monkeypatch, judge_reply, score):
    result, judge = _score(monkeypatch, judge_reply)

    assert result["single"]["gpt_score"] == score
    assert result["average"]["gpt_score"] == score
    assert judge.calls == 1


@pytest.mark.parametrize("judge_reply", ["A or B", "It matches none of the listed numbers."])
def test_a_judge_reply_without_a_single_option_counts_as_wrong(monkeypatch, judge_reply):
    """The rules return False for such a reply; it used to be stored and then crash on ``.lower()``."""
    result, judge = _score(monkeypatch, judge_reply)

    assert result["single"]["gpt_score"] == 0
    assert judge.calls == 1


@pytest.mark.parametrize(
    ("failure", "cause"),
    [
        (requests.HTTPError("503 Server Error: Service Unavailable"), "503 Server Error"),
        (requests.ConnectionError("Connection refused"), "Connection refused"),
        ("", "empty or filtered response"),
        ("Failed to obtain answer via API.", "unusable judge reply"),
    ],
    ids=["http-error", "unreachable", "blank-reply", "api-failure-text"],
)
def test_a_judge_that_keeps_failing_stops_the_run(monkeypatch, failure, cause):
    """A sample without a judge verdict has no score, so the last error is raised instead of counting it as wrong."""
    judge = _Judge(failure)
    monkeypatch.setattr(utils.hrbench_evaluator, "_post_request", judge)

    with pytest.raises(RuntimeError, match=f"HR-Bench judge failed after 10 attempts: .*{cause}") as error:
        utils.hrbench_process_results(DOC, [REPLY])
    assert error.value.__cause__ is not None
    assert judge.calls == 10
