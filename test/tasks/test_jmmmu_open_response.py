import pytest

from lmms_eval.tasks.jmmmu.utils import eval_open, parse_open_response

# 回答は ("the answer is") ends the reasoning, so only what follows it is the
# prediction. When it was not an indicator, every number in the whole reply was a
# candidate, and a reply that only mentioned the gold value was scored correct.
REPLY = "底辺10、高さ6で面積30と考えがちですが、回答は15です"


def test_kaitou_wa_marks_the_answer():
    numbers = [pred for pred in parse_open_response(REPLY) if isinstance(pred, float)]
    assert numbers == [15.0]


def test_a_number_mentioned_before_the_answer_is_not_the_prediction():
    assert eval_open("30", parse_open_response(REPLY)) is False
    assert eval_open("15", parse_open_response(REPLY)) is True


def test_kaitou_wa_in_a_later_sentence():
    reply = "選択肢には20と30があります。回答は20"
    assert eval_open("20", parse_open_response(reply)) is True
    assert eval_open("30", parse_open_response(reply)) is False


def test_reply_without_an_indicator_still_uses_every_number():
    assert eval_open("30", parse_open_response("面積は底辺と高さから30")) is True


def test_comma_forms_of_the_indicators_mark_the_answer():
    # ``解答は、`` and ``回答は、`` were separate list entries before this change too; they must stay readable.
    for reply in ("途中式 3*5=15、解答は、15", "途中式 3*5=15、回答は、15"):
        numbers = [pred for pred in parse_open_response(reply) if isinstance(pred, float)]
        assert numbers == [15.0], reply


def test_an_indicator_is_matched_inside_the_sentence_like_the_other_indicators():
    # The check is a substring match, as for 答えは and the English MMMU indicators.
    assert eval_open("15", parse_open_response("ご回答は 15 です")) is True
    assert eval_open("15", parse_open_response("ご解答は 15 です")) is True


def test_a_decimal_point_does_not_end_the_sentence():
    # The reply was cut at the "." of 24.32, so the prediction was 24 and the correct answer scored wrong.
    assert eval_open("24.32", parse_open_response("回答は24.32です")) is True
    assert eval_open("0.10", parse_open_response("計算すると0.10になります。回答は0.10です")) is True
    assert eval_open("24", parse_open_response("回答は24.32です")) is False


@pytest.mark.parametrize("response, gold", [("回答は6,500円です", "6500"), ("回答は296,000円の不利差です", "296000"), ("答えは約1,234,567人です", "1234567")])
def test_a_comma_number_before_a_japanese_unit_is_read_whole(response, gold):
    assert eval_open(gold, parse_open_response(response)) is True
