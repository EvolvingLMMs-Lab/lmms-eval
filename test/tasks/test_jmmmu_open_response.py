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
