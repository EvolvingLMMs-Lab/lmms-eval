"""The internal_eval tasks must record the judge's verdict, whatever the judge backend."""

import pytest
from PIL import Image

from lmms_eval.llm_judge.base import ServerInterface
from lmms_eval.llm_judge.protocol import Response, ServerConfig
from lmms_eval.tasks.internal_eval import d170_cn_utils, d170_en_utils, dc100_en_utils, dc200_cn_utils

IMAGE = Image.new("RGB", (8, 8), "red")


class FakeJudge(ServerInterface):
    def __init__(self, reply):
        super().__init__(ServerConfig(model_name="fake"))
        self.reply = reply
        self.requests = []

    def is_available(self):
        return True

    def evaluate(self, request):
        self.requests.append(request)
        if isinstance(self.reply, Exception):
            raise self.reply
        return Response(content=self.reply, model_used="fake")


@pytest.mark.parametrize("task", [d170_en_utils, d170_cn_utils])
@pytest.mark.parametrize("reply, score", [("1", 1), ("0", 0)])
def test_d170_records_the_binary_verdict(monkeypatch, task, reply, score):
    judge = FakeJudge(reply)
    monkeypatch.setattr(task, "server", judge)

    doc = {"question": "What is shown?", "annotation": "a red square"}

    assert task.process_results(doc, ["one {red} square"]) == {"llm_as_judge_eval": score}
    prompt = judge.requests[0].messages[0]["content"]
    assert prompt.endswith("Question: What is shown?\n\nGround truth: a red square\n\nModel response: one {red} square")


@pytest.mark.parametrize("task", [dc100_en_utils, dc200_cn_utils])
@pytest.mark.parametrize(
    "reply, score",
    [
        ("The colour is right.\nFinal Score: 85", 85),
        ("The colour is right.\n\n**Final Score:** 85/100", 85),
        ("Final Score (0-100): 85", 85),
        ("I will end with a final score.\nFinal Score: 0", 0),
        ("Final Score: 850", 100),
        ("I cannot rate this.", 0),
        ("", 0),
    ],
)
def test_description_is_rated_against_the_image(monkeypatch, task, reply, score):
    judge = FakeJudge(reply)
    monkeypatch.setattr(task, "server", judge)

    # DC100_EN and DC200_CN have these columns only: there is no reference answer.
    doc = {"question_id": 0, "question": "Please describe the image.", "image": IMAGE, "category": "conv"}

    assert task.process_results(doc, ["A red square."]) == {"llm_as_judge_eval": score}
    assert judge.requests[0].images == [IMAGE]
    assert "A red square." in judge.requests[0].messages[0]["content"]
