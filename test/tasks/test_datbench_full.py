"""Offline checks for DatBench-Full prompts and scoring."""

from unittest.mock import Mock

import pytest
from PIL import Image

from lmms_eval.tasks.datbench_full import utils


def test_prompt_preserves_whitespace_and_image() -> None:
    image = Image.new("RGB", (4, 3))
    doc = {"image": image, "question": "How many?", "prompt_format": {"prefix": "Count:\n", "suffix": "  \n"}}
    prompt = "Count:\nHow many?  \n"
    assert utils.doc_to_text(doc) == prompt
    assert utils.doc_to_messages(doc) == [{"role": "user", "content": [{"type": "image", "url": image}, {"type": "text", "text": prompt}]}]


@pytest.mark.parametrize("response, expected", [("<think>3</think>2", 1.0), ("3", 0.0)])
def test_counting_without_judge(response: str, expected: float, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("datbench")
    monkeypatch.setattr(utils, "_judge_server", lambda: pytest.fail("unexpected judge call"))
    doc = {"id": "db_counting_000001", "source_info": {"dataset": "countbench"}, "question": "How many?", "answer": "2", "eval_mode": "direct"}
    assert utils.process_results(doc, [response]) == {"accuracy": expected}


def test_fractional_score() -> None:
    pytest.importorskip("datbench")
    doc = {"id": "db_document_000001", "source_info": {"dataset": "docvqa"}, "question": "Read the word.", "answer": "test", "eval_mode": "direct"}
    assert utils.process_results(doc, ["tent"]) == {"accuracy": 0.75}


def test_strict_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("datbench")
    server = Mock()
    monkeypatch.setattr(utils, "_judge_server", lambda: server)
    doc = {"id": "db_chart_000001", "source_info": {"dataset": "charxiv_descriptive"}, "question": "Color?", "answer": "red", "eval_mode": "judge", "judge_prompt": "Compare the colors."}
    response = server.evaluate.return_value
    response.success = True
    response.content = '{"answer": true}'
    assert utils.process_results(doc, [r"Answer: \boxed{red}"]) == {"accuracy": 1.0}
    user = server.evaluate.call_args.args[0].messages[1]["content"]
    assert user.startswith("Compare the colors.")
    assert '"model_response": "red"' in user
    response.content = "unknown"
    with pytest.raises(ValueError):
        utils.process_results(doc, ["red"])
    response.success = False
    with pytest.raises(RuntimeError, match="db_chart_000001"):
        utils.process_results(doc, ["red"])
