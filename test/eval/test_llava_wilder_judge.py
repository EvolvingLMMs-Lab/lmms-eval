import base64
from copy import deepcopy
from io import BytesIO
from unittest.mock import Mock

import pytest
from PIL import Image


@pytest.fixture
def judge(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test")
    from lmms_eval.tasks.llava_wilder import utils

    post = Mock()
    monkeypatch.setattr(utils.server, "api_key", "offline-test")
    monkeypatch.setattr(utils.server, "use_client", False)
    monkeypatch.setattr(utils.server, "_make_request", post)
    monkeypatch.setattr(utils.time, "sleep", lambda _: None)
    return utils, post


def _reply(content):
    return {"model": "fake-judge", "choices": [{"message": {"content": content}}]}


def _score(utils):
    # Real pixels expose the old provider path that opened base64 as a filename.
    doc = {"Question": "What color is it?", "Answer": "Solid red.", "image": Image.new("RGB", (256, 256), "red")}
    return utils.llava_process_results(doc, ["Red."])["gpt_eval_llava_all"]


def _check_payload(payload, score):
    [message] = payload["messages"]
    assert message["role"] == "user"
    text, image = message["content"]
    assert text == {"type": "text", "text": score["content"]}
    assert "What color is it?" in text["text"]
    assert "Solid red." in text["text"]
    assert "\nRed.\n" in text["text"]
    assert image["type"] == "image_url"
    header, encoded = image["image_url"]["url"].split(",", 1)
    assert header == "data:image/jpeg;base64"
    with Image.open(BytesIO(base64.b64decode(encoded, validate=True))) as decoded:
        assert decoded.format == "JPEG"
        assert decoded.size == (256, 256)
        assert decoded.getpixel((0, 0))[0] >= 250


def test_image_reaches_judge_and_well_formed_reply_keeps_its_score(judge):
    utils, post = judge
    post.return_value = _reply("8 6\nThe answer is correct but less detailed.")

    score = _score(utils)

    post.assert_called_once()
    _check_payload(post.call_args.args[0], score)
    assert score["scores"] == [8, 6]
    assert score["eval_model"] == "fake-judge"
    assert utils.llava_all_aggregation([score]) == 75.0


def test_task_retry_sends_exactly_one_image(judge):
    utils, post = judge
    payloads = []

    def fail_then_reply(payload, timeout):
        payloads.append(deepcopy(payload))
        # Exhaust the provider retries once, so the task also retries.
        if len(payloads) <= utils.server_config.num_retries:
            raise ConnectionError("judge temporarily unavailable")
        return _reply("8 6")

    post.side_effect = fail_then_reply
    score = _score(utils)

    assert len(payloads) == utils.server_config.num_retries + 1
    for payload in payloads:
        _check_payload(payload, score)
    assert utils.llava_all_aggregation([score]) == 75.0


def test_failed_judgments_do_not_count_in_the_ratio(judge):
    utils, post = judge
    post.side_effect = ConnectionError("judge unavailable")
    failed = _score(utils)

    assert failed["scores"] == [-1, -1]
    assert utils.llava_all_aggregation([failed]) is None
    assert utils.llava_all_aggregation([failed, {"scores": [8, 6]}, {"scores": [-999, -999]}]) == 75.0


@pytest.mark.parametrize("review", ["8 6", "8\t6\nThe answer is fine.", "8  6", "8, 6", " 8 6 \nReason"])
def test_parse_score_accepts_any_whitespace_between_the_two_scores(judge, review):
    utils, _ = judge
    assert utils.parse_score(review) == [8.0, 6.0]


def test_aggregation_logs_how_many_judgments_were_excluded(judge):
    utils, _ = judge
    messages = []
    sink = utils.eval_logger.add(messages.append, level="WARNING", format="{message}")
    try:
        assert utils.llava_all_aggregation([{"scores": [-1, -1]}, {"scores": [8, 6]}, {"scores": [8, 6]}]) == 75.0
    finally:
        utils.eval_logger.remove(sink)
    assert any("1/3 judgments failed or could not be parsed" in m for m in messages)
