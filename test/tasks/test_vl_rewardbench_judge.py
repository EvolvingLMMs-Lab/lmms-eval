"""VL-RewardBench scoring when the answer-parsing judge call fails.

The task's real ``vlrewardbench_process_results`` runs and posts to a local
chat-completions server that stands in for the judge.
"""

import json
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


class _JudgeServer:
    """Local endpoint that answers every request with a fixed HTTP status and JSON body."""

    def __init__(self):
        self.status, self.body, self.requests = 200, {}, 0
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                owner.requests += 1
                payload = json.dumps(owner.body).encode()
                self.send_response(owner.status)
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
        self.status, self.body = 200, {"id": "judge", "object": "chat.completion", "model": "judge", "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}]}

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def judge(monkeypatch):
    server = _JudgeServer()
    monkeypatch.setattr(utils, "API_URL", server.url)
    yield server
    server.close()


def _score():
    return utils.vlrewardbench_process_results(DOC, [JUDGEMENT])["vlreward_score"]["score"]


def test_the_judge_choice_is_scored(judge):
    # The answer order is fixed by the response lengths (odd total here, so the order is swapped) and Answer 1 is the human-preferred one.
    judge.reply("Answer 1")

    assert _score() == 1.0
    assert judge.requests == 1


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (401, {"error": {"message": "Incorrect API key provided", "type": "invalid_request_error"}}),
        (429, {"error": {"message": "Rate limit reached", "type": "requests"}}),
        (200, {"id": "judge", "object": "chat.completion", "model": "judge", "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": ""}}]}),
    ],
    ids=["unauthorized", "rate-limited", "blank-reply"],
)
def test_a_failed_judge_call_falls_back_to_a_random_choice(judge, status, body):
    judge.status, judge.body = status, body

    assert _score() in (0.0, 1.0)
    assert judge.requests == 1


def test_an_unreachable_judge_falls_back_to_a_random_choice(monkeypatch):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    monkeypatch.setattr(utils, "API_URL", f"http://127.0.0.1:{port}/v1/chat/completions")

    assert _score() in (0.0, 1.0)
