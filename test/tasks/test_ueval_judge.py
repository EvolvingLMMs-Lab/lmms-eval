"""UEval judge failure handling with a mocked Gemini client (no key, no network)."""

import importlib
import json
import sys
import types

import pytest


@pytest.fixture
def utils(monkeypatch):
    """lmms_eval.tasks.ueval.utils with `google.genai` replaced by a fake client."""
    fake = types.ModuleType("google.genai")
    google = sys.modules.get("google") or types.ModuleType("google")
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", fake)
    monkeypatch.setattr(google, "genai", fake, raising=False)
    sys.modules.pop("lmms_eval.tasks.ueval.utils", None)
    mod = importlib.import_module("lmms_eval.tasks.ueval.utils")
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    monkeypatch.setattr(mod, "GOOGLE_API_KEY", "test-key")
    yield mod
    sys.modules.pop("lmms_eval.tasks.ueval.utils", None)


class _Client:
    """Fake genai.Client: `replies` is consumed one per call; an Exception is raised."""

    def __init__(self, replies):
        self.calls = 0
        self.models = types.SimpleNamespace(generate_content=self._generate)
        self._replies = replies

    def _generate(self, model, contents):
        reply = self._replies[min(self.calls, len(self._replies) - 1)]
        self.calls += 1
        if isinstance(reply, Exception):
            raise reply
        return types.SimpleNamespace(text=reply)


def _use_client(utils, monkeypatch, replies):
    client = _Client(replies)
    monkeypatch.setattr(utils, "genai", types.SimpleNamespace(Client=lambda api_key: client))
    return client


DOC = {"id": "d1", "task": "space", "prompt": "Q?", "text_rubrics": ["r1", "r2"], "image_rubrics": []}
MET = '{"explanation": "ok", "criteria_met": true}'


def _prediction():
    return [json.dumps({"text": "answer", "images": []})]


def test_missing_api_key_fails_fast(utils, monkeypatch):
    client = _use_client(utils, monkeypatch, [MET])
    monkeypatch.setattr(utils, "GOOGLE_API_KEY", None)
    with pytest.raises(RuntimeError, match="GOOGLE_API_KEY"):
        utils.ueval_process_results(DOC, _prediction())
    assert client.calls == 0


def test_judged_sample_is_scored(utils, monkeypatch):
    _use_client(utils, monkeypatch, [MET])
    out = utils.ueval_process_results(DOC, _prediction())
    assert out["text_score"]["score"] == 1.0
    assert out["text_score"]["judge_errors"] == 0


def test_retry_then_success_is_scored(utils, monkeypatch):
    client = _use_client(utils, monkeypatch, [RuntimeError("503"), MET])
    out = utils.ueval_process_results(DOC, _prediction())
    assert out["overall_score"]["score"] == 0.5
    assert out["overall_score"]["judge_errors"] == 0
    assert client.calls == 3  # r1: fail + ok, r2: ok


def test_exhausted_retries_exclude_the_sample(utils, monkeypatch):
    client = _use_client(utils, monkeypatch, [RuntimeError("503")])
    out = utils.ueval_process_results(DOC, _prediction())
    assert client.calls == 2 * 8
    for key in ("text_score", "image_score", "overall_score"):
        assert out[key]["score"] is None
        assert out[key]["judge_errors"] == 2


def test_aggregation_skips_excluded_samples_and_logs_count(utils, monkeypatch):
    errors = []
    monkeypatch.setattr(utils.eval_logger, "error", errors.append)
    results = [
        {"score": 1.0, "domain": "space", "id": "a", "judge_errors": 0},
        {"score": None, "domain": "space", "id": "b", "judge_errors": 3},
        {"score": 0.5, "domain": "paper", "id": "c", "judge_errors": 0},
    ]
    assert utils.ueval_aggregation(results) == pytest.approx(0.75)
    assert any("1 of 3 samples excluded" in m for m in errors)


def test_aggregation_of_only_excluded_samples_is_nan(utils):
    results = [{"score": None, "domain": "space", "id": "b", "judge_errors": 3}]
    assert utils.ueval_aggregation(results) != utils.ueval_aggregation(results)  # NaN, not a silent 0.0
