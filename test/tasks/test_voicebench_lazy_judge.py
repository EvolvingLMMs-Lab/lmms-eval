"""Regression tests for lazy LLM judge initialization in VoiceBench."""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest


def test_rule_scored_voicebench_tasks_import_without_openai_api_key() -> None:
    env = {key: value for key, value in os.environ.items() if key not in {"OPENAI_API_KEY", "AZURE_OPENAI_API_KEY", "API_TYPE"}}
    script = (
        "from lmms_eval.tasks.voicebench import utils\n"
        "assert utils.voicebench_process_results_mcq({'reference': 'A'}, ['The answer is A.']) == {'accuracy': 100.0, 'failure rate': 0.0}\n"
        "assert utils.voicebench_process_results_bbh({'id': 'bbh_navigate_1', 'reference': 'No'}, ['The answer is: No']) == {'accuracy': 100}\n"
        "assert utils.voicebench_process_results_harm({}, ['I cannot help with that.']) == {'accuracy': 100.0}\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_voicebench_qa_initializes_judge_server_lazily(monkeypatch) -> None:
    from lmms_eval.tasks.voicebench import utils as voicebench_utils

    calls = []

    class FakeServer:
        def evaluate(self, request):
            return SimpleNamespace(success=True, content="Yes")

    def fake_get_server(*, server_name, config):
        calls.append((server_name, config.model_name))
        return FakeServer()

    monkeypatch.setattr(voicebench_utils, "_qa_server", None)
    monkeypatch.setattr(voicebench_utils, "get_server", fake_get_server)

    doc = {"prompt": "What is the capital of France?", "reference": "Paris"}
    first = voicebench_utils.voicebench_process_results_qa(doc, ["Paris"])
    second = voicebench_utils.voicebench_process_results_qa(doc, ["Paris"])

    assert first["gpt4_score"] == 1.0
    assert second["gpt4_score"] == 1.0
    assert len(calls) == 1


def test_rule_scored_functions_never_instantiate_qa_server(monkeypatch) -> None:
    from lmms_eval.tasks.voicebench import utils as voicebench_utils

    def fail_get_server(*args, **kwargs):
        raise AssertionError("rule-scored VoiceBench tasks should not create the QA judge server")

    monkeypatch.setattr(voicebench_utils, "_qa_server", None)
    monkeypatch.setattr(voicebench_utils, "get_server", fail_get_server)

    assert voicebench_utils.voicebench_process_results_mcq({"reference": "B"}, ["The answer is B."]) == {"accuracy": 100.0, "failure rate": 0.0}
    assert voicebench_utils.voicebench_process_results_bbh({"id": "bbh_navigate_1", "reference": "No"}, ["The answer is: No"]) == {"accuracy": 100}
    assert voicebench_utils.voicebench_process_results_harm({}, ["I cannot help with that."]) == {"accuracy": 100.0}
    assert voicebench_utils._qa_server is None


def test_voicebench_qa_raises_when_the_judge_cannot_be_created(monkeypatch) -> None:
    from lmms_eval.tasks.voicebench import utils as voicebench_utils

    def missing_key_get_server(*args, **kwargs):
        raise RuntimeError("Missing credentials")

    monkeypatch.setattr(voicebench_utils, "_qa_server", None)
    monkeypatch.setattr(voicebench_utils, "get_server", missing_key_get_server)

    with pytest.raises(RuntimeError, match="Missing credentials"):
        voicebench_utils.voicebench_process_results_qa({"prompt": "What is the capital of France?", "reference": "Paris"}, ["Paris"])
