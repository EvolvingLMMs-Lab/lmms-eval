"""MME-CoT LLM-judge scoring.

The task's real ``mmecot_process_results`` runs through the real ``evaluate_binary``,
prompt builder and yes/no parser; only the judge call itself is replaced, either at
``server.evaluate`` (the provider boundary) or by a local chat-completions server
that the real OpenAI provider talks to.
"""

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from lmms_eval.api.metrics import mean
from lmms_eval.llm_judge.protocol import Response, ServerConfig
from lmms_eval.llm_judge.providers.openai import OpenAIProvider

DOC = {"index": 7, "question": "What is the area of the shaded triangle?", "answer": "12"}
PREDICTION = "The base is 6 and the height is 4, so the area is \\boxed{12}."

# Rows 94 and 557 of CaraJ/MME-CoT: same question and gold letter, different options.
# The dataset stores unused option columns as the string "nan".
NEXT_ACTION = "<image> <image> <image> <image>These images are consecutive frames from a video clip. What will the person do next?"
UNUSED = {letter: "nan" for letter in "EFGHIJKL"}
LAPTOP = {"index": 94, "question": NEXT_ACTION, "answer": "A", "A": "Open the laptop.", "B": "Close the laptop", "C": "Turn on the TV", "D": "Check the phone", **UNUSED}
BOOK = {"index": 557, "question": NEXT_ACTION, "answer": "A", "A": "Open the book.", "B": "Close the book", "C": "Throw away the book", "D": "Read the book", **UNUSED}
FREE_FORM = {**DOC, **{letter: "nan" for letter in "ABCDEFGHIJKL"}}


class _Judge:
    """Stands in for the judge model: records each prompt and answers with a fixed reply."""

    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    def evaluate(self, request):
        self.prompts.append(request.messages[0]["content"])
        if isinstance(self.reply, Exception):
            raise self.reply
        return Response(content=self.reply, model_used="judge")


@pytest.fixture
def mmecot(monkeypatch):
    """The task module, built from a test environment without touching the cached import."""
    monkeypatch.setenv("API_TYPE", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_API_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    spec = importlib.util.find_spec("lmms_eval.tasks.mme_cot.utils")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def judge(mmecot, monkeypatch):
    def install(reply):
        fake = _Judge(reply)
        monkeypatch.setattr(mmecot.server, "evaluate", fake.evaluate)
        return fake

    return install


@pytest.mark.parametrize("reply", ["Yes", "yes", "YES", "Yes.", "Yes, the solution matches."])
def test_yes_verdict_scores_one(mmecot, judge, reply):
    judge(reply)
    assert mmecot.mmecot_process_results(DOC, [PREDICTION])["llm_as_judge_eval"] == 1


@pytest.mark.parametrize("reply", ["No", "no", "No.", "No, the area is 24.", ""])
def test_no_verdict_scores_zero(mmecot, judge, reply):
    judge(reply)
    assert mmecot.mmecot_process_results(DOC, [PREDICTION])["llm_as_judge_eval"] == 0


def test_judge_sees_question_prediction_and_answer(mmecot, judge):
    fake = judge("Yes")
    mmecot.mmecot_process_results(DOC, [f"  {PREDICTION}\n"])

    (prompt,) = fake.prompts
    assert prompt.startswith("You are given a question, the solution and the correct answer.")
    assert f"Question: {DOC['question']}" in prompt
    # The LaTeX braces of the prediction reach the judge unchanged.
    assert f"Solution: {PREDICTION}\n" in prompt
    assert prompt.endswith(f"Correct answer: {DOC['answer']}")


def _judge_prompt(mmecot, judge, doc, prediction):
    fake = judge("Yes")
    mmecot.mmecot_process_results(doc, [prediction])
    (prompt,) = fake.prompts
    return prompt


def test_judge_sees_the_options_of_a_multiple_choice_row(mmecot, judge):
    laptop = _judge_prompt(mmecot, judge, LAPTOP, "The person will open it.")
    book = _judge_prompt(mmecot, judge, BOOK, "The person will open it.")

    assert f"Question: {NEXT_ACTION}\nA. Open the laptop.\nB. Close the laptop\nC. Turn on the TV\nD. Check the phone\n\nSolution: " in laptop
    assert f"Question: {NEXT_ACTION}\nA. Open the book.\nB. Close the book\nC. Throw away the book\nD. Read the book\n\nSolution: " in book
    assert laptop != book
    assert "nan" not in laptop and "nan" not in book


def test_judge_options_are_the_ones_the_model_saw(mmecot, judge):
    model_prompt = mmecot.mmecot_doc_to_text(LAPTOP, {"postfix_type": "cot", "pre_prompt": "PRE ", "post_prompt": " POST"})
    judge_prompt = _judge_prompt(mmecot, judge, LAPTOP, "A")

    for line in ["A. Open the laptop.", "B. Close the laptop", "C. Turn on the TV", "D. Check the phone"]:
        assert f"\n{line}\n" in model_prompt and f"\n{line}\n" in judge_prompt
    # pre/post prompts and the CoT instruction are for the model only
    assert "PRE" not in judge_prompt and "POST" not in judge_prompt and "step by step" not in judge_prompt


@pytest.mark.parametrize("doc", [DOC, FREE_FORM], ids=["no_option_columns", "unused_option_columns"])
def test_free_form_judge_prompt_is_unchanged(mmecot, judge, doc):
    prompt = _judge_prompt(mmecot, judge, doc, PREDICTION)
    # The same text as before options were added to the judge prompt.
    assert prompt.endswith(f"formatting.\n\nQuestion: {DOC['question']}\n\nSolution: {PREDICTION}\n\nCorrect answer: {DOC['answer']}")
    assert prompt == _judge_prompt(mmecot, judge, DOC, PREDICTION)


def test_braces_in_question_options_and_answer_reach_the_judge_unchanged(mmecot, judge):
    # Rows of CaraJ/MME-CoT hold LaTeX braces, and some gold answers are the string form of a list.
    # The judge prompt is filled with str.format, so these values must be inserted, not re-parsed.
    doc = {"index": 1, "question": "Evaluate $\\frac{N}{2^{N-1}}$ for {N}.", "answer": "['$\\frac{N}{2^{N-1}}$']", "A": "$x^{2}$", "B": "{}", **{letter: "nan" for letter in "CDEFGHIJKL"}}
    prompt = _judge_prompt(mmecot, judge, doc, "The value is $\\frac{N}{2^{N-1}}$.")

    assert f"Question: {doc['question']}\nA. $x^{{2}}$\nB. {{}}\n\nSolution: " in prompt
    assert prompt.endswith(f"Correct answer: {doc['answer']}")


DIRECT = "\nPlease directly provide the final answer without any other output."


def test_model_prompt_lists_only_real_options(mmecot):
    options = "\nA. Open the laptop.\nB. Close the laptop\nC. Turn on the TV\nD. Check the phone"
    assert mmecot.mmecot_doc_to_text(LAPTOP, {"postfix_type": "direct"}) == NEXT_ACTION + options + DIRECT


def test_model_prompt_drops_none_placeholders(mmecot):
    # 27 rows fill part of the unused columns with "None"; a real option that starts with the word stays.
    doc = {**DOC, "A": "None of the choices provided", "B": "5", **{letter: "None" for letter in "CDEFGHIJ"}, "K": "nan", "L": "nan"}
    assert mmecot.mmecot_doc_to_text(doc, {"postfix_type": "direct"}) == DOC["question"] + "\nA. None of the choices provided\nB. 5" + DIRECT


@pytest.mark.parametrize("doc", [DOC, FREE_FORM], ids=["no_option_columns", "unused_option_columns"])
def test_free_form_model_prompt_has_no_options(mmecot, doc):
    assert mmecot.mmecot_doc_to_text(doc, {"postfix_type": "direct"}) == DOC["question"] + DIRECT


def test_failed_judge_call_scores_zero(mmecot, judge):
    judge(RuntimeError("judge unreachable"))
    result = mmecot.mmecot_process_results(DOC, [PREDICTION])
    assert result["llm_as_judge_eval"] == 0
    assert result["submission"] == {"index": 7, "prediction": [PREDICTION]}


def test_submission_record_is_unchanged(mmecot, judge):
    judge("Yes")
    assert mmecot.mmecot_process_results(DOC, [PREDICTION])["submission"] == {"index": 7, "prediction": [PREDICTION]}


def test_mean_over_mixed_verdicts(mmecot, judge):
    scores = []
    for reply in ["Yes", "No", "Yes", "Yes"]:
        judge(reply)
        scores.append(mmecot.mmecot_process_results(DOC, [PREDICTION])["llm_as_judge_eval"])
    assert mean(scores) == 0.75


class _ChatCompletionsHandler(BaseHTTPRequestHandler):
    """Local OpenAI-compatible judge: 'Yes' when the prompt's correct answer appears in its solution."""

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        self.server.payloads.append(payload)
        prompt = payload["messages"][0]["content"]
        solution = prompt.split("Solution: ", 1)[1].split("\n\nCorrect answer: ", 1)[0] if "Solution: " in prompt else ""
        answer = prompt.rsplit("Correct answer: ", 1)[1] if "Correct answer: " in prompt else None
        verdict = "Yes" if answer and answer in solution else "No"
        body = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": payload["model"], "choices": [{"index": 0, "message": {"role": "assistant", "content": verdict}, "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        return


def test_openai_compatible_judge_end_to_end(mmecot, monkeypatch):
    """The real OpenAI provider posts to a local chat-completions server set by OPENAI_API_URL."""
    http = ThreadingHTTPServer(("127.0.0.1", 0), _ChatCompletionsHandler)
    http.payloads = []
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("OPENAI_API_URL", f"http://127.0.0.1:{http.server_address[1]}/v1")
        monkeypatch.delenv("OPENAI_API_BASE", raising=False)
        provider = OpenAIProvider(ServerConfig(model_name="local-judge", num_retries=1, retry_delay=0))
        monkeypatch.setattr(mmecot, "server", provider)

        right = mmecot.mmecot_process_results(DOC, [PREDICTION])["llm_as_judge_eval"]
        wrong = mmecot.mmecot_process_results(DOC, ["The area is \\boxed{24}."])["llm_as_judge_eval"]
    finally:
        http.shutdown()
        thread.join(timeout=5)
        http.server_close()

    assert (right, wrong) == (1, 0)
    assert [p["model"] for p in http.payloads] == ["local-judge", "local-judge"]
    assert DOC["question"] in http.payloads[0]["messages"][0]["content"]
