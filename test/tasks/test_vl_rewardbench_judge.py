"""VL-RewardBench scoring when the answer-parsing judge call fails.

The task's real ``vlrewardbench_process_results`` runs and posts to a local
chat-completions server that stands in for the judge.
"""

import json
import random
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from lmms_eval.tasks.vl_rewardbench import utils

# Row 0 of MMInstruction/VL-RewardBench (split test), without its image.
DOC = {
    "id": "LRVInstruction-000000007746",
    "query": "The dog has one floppy ear and one straight ear.",
    "response": [
        "The dog is brown, white, and black in color with a blue background on its face. It lies down next to the mirror, looking at itself from above or below it. Its ears are both floppy and straight.",
        "There is no existence of the dog's ear shape in the image description.",
    ],
    "human_ranking": [1, 0],
}
# A judgement the regex cannot read ("Overall Judgment ... Answer N is better" is missing), so the judge is asked.
JUDGEMENT = "Both answers describe the dog, but the second one is more careful about what the image shows."


UNAUTHORIZED = (401, {"error": {"message": "Incorrect API key provided", "type": "invalid_request_error"}})
RATE_LIMITED = (429, {"error": {"message": "Rate limit reached", "type": "requests"}})
UNAVAILABLE = (503, {"error": {"message": "The server is overloaded", "type": "server_error"}})


def _completion(content):
    return {"id": "judge", "object": "chat.completion", "model": "judge", "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}]}


class _JudgeServer:
    """Local endpoint that answers with a fixed HTTP status and JSON body, after any ``first`` (status, body) pairs."""

    def __init__(self):
        self.status, self.body, self.requests, self.first = 200, {}, 0, []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                owner.requests += 1
                status, body = owner.first.pop(0) if owner.first else (owner.status, owner.body)
                payload = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1/chat/completions"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def reply(self, content):
        self.status, self.body = 200, _completion(content)

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def judge(monkeypatch):
    server = _JudgeServer()
    monkeypatch.setattr(utils, "API_URL", server.url)
    monkeypatch.setattr(utils.time, "sleep", lambda _: None)
    yield server
    server.close()


def _score():
    return utils.vlrewardbench_process_results(DOC, [JUDGEMENT])["vlreward_score"]["score"]


def test_the_judge_choice_is_scored(judge):
    # The answer order is fixed by the response lengths (odd total here, so the order is swapped) and Answer 1 is the human-preferred one.
    judge.reply("Answer 1")

    assert _score() == 1.0
    assert judge.requests == 1


@pytest.mark.parametrize("failure", [RATE_LIMITED, UNAVAILABLE, (200, _completion(""))], ids=["rate-limited", "unavailable", "blank-reply"])
def test_a_judge_that_recovers_is_scored(judge, failure):
    judge.first = [failure, failure]
    judge.reply("Answer 1")

    assert _score() == 1.0
    assert judge.requests == 3


@pytest.mark.parametrize(
    ("failure", "requests", "cause"),
    [
        (UNAUTHORIZED, 1, "401 Client Error"),
        (RATE_LIMITED, 3, "429 Client Error"),
        (UNAVAILABLE, 3, "503 Server Error"),
        ((200, _completion("")), 3, "empty"),
    ],
    ids=["unauthorized", "rate-limited", "unavailable", "blank-reply"],
)
def test_a_judge_that_keeps_failing_stops_the_run(judge, failure, requests, cause):
    judge.status, judge.body = failure

    with pytest.raises(RuntimeError, match=rf"judge call failed after {requests} attempt\(s\): .*{cause}"):
        _score()
    assert judge.requests == requests


def test_an_unreachable_judge_stops_the_run(monkeypatch):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    monkeypatch.setattr(utils, "API_URL", f"http://127.0.0.1:{port}/v1/chat/completions")
    monkeypatch.setattr(utils.time, "sleep", lambda _: None)

    with pytest.raises(RuntimeError, match="judge call failed after 3 attempt") as error:
        _score()
    assert isinstance(error.value.__cause__, utils.requests.ConnectionError)


@pytest.mark.parametrize(("pick", "score"), [(1, 1.0), (2, 0.0)])
def test_a_reply_that_names_neither_answer_keeps_the_random_pick(judge, monkeypatch, pick, score):
    monkeypatch.setattr(random, "choice", lambda options: pick)
    judge.reply("Both are equally good.")

    assert _score() == score
    assert judge.requests == 1
