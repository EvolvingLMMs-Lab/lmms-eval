"""MME-SCI loading, prompting and judge scoring.

The real ``process_results`` and ``mmesci_agg`` of both MME-SCI tasks run against a
local chat-completions server that the real OpenAI client talks to, so only the judge
model is replaced.
"""

import base64
import importlib.util
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml
from PIL import Image

TASKS_DIR = Path(__file__).resolve().parents[2] / "lmms_eval" / "tasks"

# Row 0 of JCruan/MME-SCI (train split), without its empty image columns.
DOC = {
    "id": "52011046_4",
    "question": "Set\\( M = \\{ f(x), f'(x), f''(x), \\cdots \\} \\), then the following can be expressions of\\( f(x) \\) are ()",
    "options": ["\\(\\sin x\\)", "\\(e^x\\)", "\\(\\ln x\\)", "\\(x^2 + 2x + 3\\)"],
    "answer": "C",
}


def _load_utils(task):
    spec = importlib.util.spec_from_file_location(f"{task}_utils", TASKS_DIR / task / "utils.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _config(task):
    text = (TASKS_DIR / task / f"{task}.yaml").read_text(encoding="utf-8").replace("!function ", "")
    return yaml.safe_load(text)


def _metric_names(task):
    return [entry["metric"] for entry in _config(task)["metric_list"]]


class _JudgeServer:
    """Local chat-completions endpoint that answers each judge prompt with the next scripted reply."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.prompts.append(body["messages"][-1]["content"])
                reply = owner.replies.pop(0)
                if reply is None:
                    self.send_response(400)
                    self.end_headers()
                    return
                payload = json.dumps(
                    {
                        "id": "judge",
                        "object": "chat.completion",
                        "created": 0,
                        "model": "judge",
                        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": reply}}],
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def judge(monkeypatch):
    servers = []

    def start(replies):
        server = _JudgeServer(replies)
        servers.append(server)
        monkeypatch.setenv("HOST", "127.0.0.1")
        monkeypatch.setenv("PORT", str(server.port))
        monkeypatch.setenv("MODEL_NAME", "judge")
        monkeypatch.setenv("TIMEOUT", "10")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-local")
        return server

    yield start
    for server in servers:
        server.close()


@pytest.mark.parametrize(("task", "data_file"), [("mme_sci", "mmesci_1019_zh.parquet"), ("mme_sci_image", "mmesci_1019_img.parquet")])
def test_each_task_loads_one_parquet_file(task, data_file):
    """JCruan/MME-SCI holds six parquet files whose columns differ, so loading the whole repo fails to cast."""
    assert _config(task)["dataset_kwargs"]["data_files"] == {"train": data_file}


@pytest.mark.parametrize("task", ["mme_sci", "mme_sci_image"])
def test_doc_to_messages_accepts_the_framework_keyword(task):
    """ConfigurableTask passes the task kwargs by the name ``lmms_eval_specific_kwargs``."""
    kwargs = _config(task)["lmms_eval_specific_kwargs"]["default"]
    messages = _load_utils(task).doc_to_messages(DOC, lmms_eval_specific_kwargs=kwargs)

    text = messages[0]["content"][0]["text"]
    assert text.endswith(kwargs["post_prompt"])
    if task == "mme_sci":
        assert "C: \\(\\ln x\\)" in text


def test_image_task_shows_the_model_only_the_instruction():
    """The screenshot of mmesci_1019_img.parquet already holds the question and options; the official image-only mode sends no text of them."""
    utils = _load_utils("mme_sci_image")
    kwargs = _config("mme_sci_image")["lmms_eval_specific_kwargs"]["default"]

    text = utils.doc_to_messages(DOC, lmms_eval_specific_kwargs=kwargs)[0]["content"][0]["text"]
    judged = utils.process_results(DOC, ["C"])["mmesci"]["question"]

    assert text == kwargs["post_prompt"]
    assert DOC["question"] in judged
    assert "C: \\(\\ln x\\)" in judged


@pytest.mark.parametrize("task", ["mme_sci", "mme_sci_image"])
def test_fill_in_the_blank_rows_get_no_option_line(task):
    """Rows without options (455 of 1019) have ``options`` None; the prompt and the judge text must not show an ``A: None`` line."""
    utils = _load_utils(task)
    doc = {**DOC, "options": None, "answer": "0.5"}

    assert "None" not in utils.doc_to_text(doc)
    assert "None" not in utils.process_results(doc, ["0.5"])["mmesci"]["question"]


@pytest.mark.parametrize(("task", "image_fields"), [("mme_sci", {"question": "<image_1> " + DOC["question"], "image_1": None}), ("mme_sci_image", {"image": None})])
def test_doc_to_messages_hands_images_over_as_pil(task, image_fields):
    """The chat protocol opens a string ``url`` as a file path, so a data URI cannot be sent as one."""
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode()
    doc = {**DOC, **{key: (value if value is not None else encoded) for key, value in image_fields.items()}}

    content = _load_utils(task).doc_to_messages(doc)[0]["content"]

    images = [part["url"] for part in content if part["type"] == "image"]
    assert len(images) == 1
    assert isinstance(images[0], Image.Image)
    assert images[0].size == (4, 4)


@pytest.mark.parametrize("task", ["mme_sci", "mme_sci_image"])
def test_process_results_returns_the_configured_metric(task):
    """The evaluator only aggregates keys named in metric_list, so the result must carry ``mmesci``."""
    result = _load_utils(task).process_results(DOC, ["The answer is C."])

    assert set(result) == set(_metric_names(task)) == {"mmesci"}
    item = result["mmesci"]
    assert item["sample_id"] == "52011046_4"
    assert item["target"] == "C"
    assert item["prediction"] == "The answer is C."
    assert "A: \\(\\sin x\\)" in item["question"]


@pytest.mark.parametrize("task", ["mme_sci", "mme_sci_image"])
def test_aggregation_judges_every_reply_in_memory(task, judge):
    utils = _load_utils(task)
    replies = ["The answer is C.", "A", "C, since it is a polynomial.", "B"]
    results = [utils.process_results({**DOC, "id": f"row{i}"}, [reply])["mmesci"] for i, reply in enumerate(replies)]
    server = judge(["correct", "incorrect", "Correct.", "incorrect"])

    assert utils.mmesci_agg(results) == pytest.approx(50.0)
    assert len(server.prompts) == 4
    assert "## Standard Answer: C" in server.prompts[0]
    assert "## AI Assistant's Response: The answer is C." in server.prompts[0]


@pytest.mark.parametrize("task", ["mme_sci", "mme_sci_image"])
def test_ungraded_samples_count_as_incorrect(task, judge):
    utils = _load_utils(task)
    results = [utils.process_results({**DOC, "id": f"row{i}"}, ["C"])["mmesci"] for i in range(4)]
    judge(["correct", "I think it is right", None, "correct"])

    assert utils.mmesci_agg(results) == pytest.approx(50.0)


def _encoded_image(width):
    buffer = io.BytesIO()
    Image.new("RGB", (width, 4), "red").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


# Row 50948433-1_16: the four candidate graphs are the options, and the question tags no image.
OPTIONS_ONLY_DOC = {
    "id": "50948433-1_16",
    "question": "Given \\( a > 0 \\) and \\( a \\neq e \\), the graph of \\( f(x) = e^x - a \\ln x \\) could be ( )",
    "options": ["<image_1>", "<image_2>", "<image_3>", "<image_4>"],
    "answer": "BCD",
    **{f"image_{n}": _encoded_image(n) for n in range(1, 5)},
}

# Row 50948433-1_15: the question shows the speed curve as image_1, and the four candidate graphs are the options.
QUESTION_AND_OPTIONS_DOC = {
    "id": "50948433-1_15",
    "question": "<image_1>The figure shows the speed \\(V(x)\\) of a drone over 15 minutes. The graph of the speed difference \\(v(x)\\) is ( )",
    "options": ["<image_2>", "<image_3>", "<image_4>", "<image_5>"],
    "answer": "C",
    **{f"image_{n}": _encoded_image(n) for n in range(1, 6)},
}

# Row 51214509-1_6-01: option B names the monomers image_2 and image_3, then image_2 again.
REPEATED_TAG_DOC = {
    "id": "51214509-1_6-01",
    "question": "<image_1>Polymer P is synthesized along the route below. Which statement is incorrect? ( )",
    "options": [
        "C-O and C-N bonds break in the first stage",
        "<image_2> and <image_3> may polymerize much faster than <image_2> and $O=C=O$",
        "Polymer P contains 3 functional groups",
        "Adding a mol $CO_2$ gives at most $\\frac{a}{z}$ mol of polymer P",
    ],
    "answer": "C",
    **{f"image_{n}": _encoded_image(n) for n in range(1, 4)},
}


@pytest.mark.parametrize(
    ("doc", "widths"),
    [(OPTIONS_ONLY_DOC, [1, 2, 3, 4]), (QUESTION_AND_OPTIONS_DOC, [1, 2, 3, 4, 5]), (REPEATED_TAG_DOC, [1, 2, 3])],
    ids=["options-only", "question-and-options", "repeated-tag"],
)
def test_images_tagged_in_the_options_are_sent(doc, widths):
    """32 rows tag images only in their options; each tagged image goes to the model once, in order of first appearance."""
    utils = _load_utils("mme_sci")

    content = utils.doc_to_messages(doc)[0]["content"]

    assert [part["url"].size[0] for part in content if part["type"] == "image"] == widths
    assert [image.size[0] for image in utils.doc_to_visual(doc)] == widths
