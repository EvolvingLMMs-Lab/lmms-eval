import json
from pathlib import Path

import pytest

from lmms_eval.api.metrics import mean
from lmms_eval.api.task import TaskConfig
from lmms_eval.protocol import ChatMessages
from lmms_eval.tasks import TaskManager
from lmms_eval.tasks.officeqa_pro_v2 import utils
from lmms_eval.utils import load_yaml_config


def test_task_discovery_and_yaml_contract():
    tm = TaskManager("ERROR")
    assert "officeqa_pro_v2" in tm.all_tasks
    yaml_path = Path(tm.task_index["officeqa_pro_v2"]["yaml_path"])
    raw_cfg = load_yaml_config(str(yaml_path))
    assert raw_cfg["dataset_path"] == "databricks/officeqa-pro-v2"
    assert raw_cfg["dataset_name"] == "officeqa_pro_v2"
    assert raw_cfg["dataset_kwargs"]["revision"] == "65a2b315780417bc50d7bfe6e5bdb904e63fda65"
    assert raw_cfg["test_split"] == "train"
    assert raw_cfg["reasoning_tags"] == "none"

    task_cfg = TaskConfig(**raw_cfg)
    assert task_cfg.generation_kwargs["until"] == []


def test_agent_request_contains_only_question_and_corpus_location(monkeypatch):
    monkeypatch.setenv("OFFICEQA_CORPUS_DIR", "/corpus/pdfs")
    doc = {
        "question": "What was the change in receipts?",
        "answer": "SENTINEL_GOLD",
        "source_files": "SENTINEL_FILE",
        "source_docs": "SENTINEL_PAGE",
        "uid": "SENTINEL_UID",
    }
    messages = utils.doc_to_messages(doc)
    assert messages == utils.doc_to_messages(doc, lmms_eval_specific_kwargs={})
    assert [m["role"] for m in messages] == ["system", "user"]
    instructions = messages[0]["content"][0]["text"]
    assert "/corpus/pdfs" in instructions
    assert "<FINAL_ANSWER>" in instructions
    assert messages[1]["content"] == [{"type": "text", "text": doc["question"]}]

    text_prompt = utils.doc_to_text(doc)
    assert text_prompt == utils.doc_to_text(doc, lmms_eval_specific_kwargs={})
    assert text_prompt == instructions + "\n\n" + doc["question"]
    assert "SENTINEL" not in text_prompt
    assert "SENTINEL" not in json.dumps(messages)

    chat = ChatMessages(messages=messages)
    assert chat.extract_media() == ([], [], [])
    openai_msgs = chat.to_openai_messages()
    hf_msgs = chat.to_hf_messages()
    assert [m["role"] for m in openai_msgs] == ["system", "user"]
    assert [m["role"] for m in hf_msgs] == ["system", "user"]
    assert openai_msgs[1]["content"] == [{"type": "text", "text": doc["question"]}]
    assert hf_msgs[1]["content"] == [{"type": "text", "text": doc["question"]}]


def test_missing_agent_corpus_has_actionable_setup_error(monkeypatch):
    monkeypatch.delenv("OFFICEQA_CORPUS_DIR", raising=False)
    with pytest.raises(ValueError, match="OFFICEQA_CORPUS_DIR"):
        utils.doc_to_messages({"question": "How much?"})
    with pytest.raises(ValueError, match="OFFICEQA_CORPUS_DIR"):
        utils.doc_to_text({"question": "How much?"})


@pytest.mark.parametrize(
    ("gold", "reply", "expected"),
    [
        ("$1,234.56", "Earlier estimate 999. <FINAL_ANSWER>$1,234.56</FINAL_ANSWER>", 1.0),
        ("100", "<FINAL_ANSWER>99.99</FINAL_ANSWER>", 0.0),
        ("1000000", "1000001", 0.0),
        ("12", "<FINAL_ANSWER>13</FINAL_ANSWER> corrected: <final_answer>12</final_answer>", 1.0),
        ("42", "<REASONING>Step 1.\n\nStep 2.</REASONING>\n<FINAL_ANSWER>42</FINAL_ANSWER>", 1.0),
        ("42", "<think>Consider 99 first.</think>\n<FINAL_ANSWER>42</FINAL_ANSWER>", 1.0),
        ("-12.5", "\u221212.5", 1.0),
        ("-123.45", "($123.45)", 1.0),
        ("[4, 9]", "[4, 9]", 1.0),
        ("[4, 9]", "[9, 4]", 0.0),
        ("[8, 152260]", "[8,152,260]", 1.0),
        ("543 million", "543", 1.0),
        ("543 million", "543 billion", 0.0),
        ("March 1977", "March 1977", 1.0),
        ("March 1977", "April 1977", 0.0),
        ("March 1977", "1977", 0.0),
        ("8", "7\n8", 0.0),
        ("10", "Unable to determine", 0.0),
        ("0", "", 0.0),
        ("10", "[LMMS_EVAL_REQUEST_FAILED after 1 retries] timeout", 0.0),
        ("10", '__import__("os").system("false")', 0.0),
        ("10", "1e309", 0.0),
        ("10", "9" * 400, 0.0),
        ("10", "(" + "9" * 240 + ")", 0.0),
    ],
)
def test_score_complete_agent_replies(gold, reply, expected):
    result = utils.process_results({"answer": gold}, [reply])
    score = result["officeqa_pro_v2_accuracy"]
    assert isinstance(score, float)
    assert score == expected
    assert json.loads(json.dumps(result)) == result


def test_empty_and_none_results_and_mean_aggregation():
    assert utils.process_results({"answer": "10"}, []) == {"officeqa_pro_v2_accuracy": 0.0}
    assert utils.process_results({"answer": "10"}, [None]) == {"officeqa_pro_v2_accuracy": 0.0}
    assert mean([1.0, 0.0, 0.0]) == pytest.approx(1.0 / 3.0)
