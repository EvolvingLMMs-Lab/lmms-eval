"""Tests for MEGA-Bench VLM judge response handling."""

import importlib.util
import pathlib
import sys
import types
from unittest.mock import MagicMock, patch

import pytest
import requests
from PIL import Image

_SCORING_DIR = pathlib.Path(__file__).resolve().parents[2] / "lmms_eval/tasks/megabench/metrics/scoring"


def _load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_judges():
    saved = {}
    stub_names = [
        "metrics",
        "metrics.scoring",
        "metrics.scoring.common",
        "metrics.scoring.common.conversions",
        "metrics.scoring.vlm_as_judge",
        "metrics.scoring.ascii_art_vlm_judge",
    ]
    for name in stub_names:
        if name in sys.modules:
            saved[name] = sys.modules[name]
    try:
        for pkg in ("metrics", "metrics.scoring", "metrics.scoring.common"):
            sys.modules[pkg] = types.ModuleType(pkg)
        conv = types.ModuleType("metrics.scoring.common.conversions")
        conv.ascii_text_to_image = MagicMock()
        sys.modules["metrics.scoring.common.conversions"] = conv

        vlm_mod = _load_module("metrics.scoring.vlm_as_judge", _SCORING_DIR / "vlm_as_judge.py")
        ascii_mod = _load_module("metrics.scoring.ascii_art_vlm_judge", _SCORING_DIR / "ascii_art_vlm_judge.py")
        return vlm_mod, ascii_mod
    finally:
        for name in stub_names:
            if name in saved:
                sys.modules[name] = saved[name]
            else:
                sys.modules.pop(name, None)


vlm_as_judge, ascii_art_vlm_judge = _load_judges()
OpenAIVLMJudger = vlm_as_judge.OpenAIVLMJudger
AsciiArtVLMJudger = ascii_art_vlm_judge.AsciiArtVLMJudger


def _make_response(payload=None, json_error=None):
    resp = MagicMock()
    if json_error is not None:
        resp.json.side_effect = json_error
    else:
        resp.json.return_value = payload
    return resp


def _make_ascii_judger():
    return AsciiArtVLMJudger(metric_config=None)


def _make_vlm_judger():
    return OpenAIVLMJudger(
        metric_config={
            "judge_model_type": "text only",
            "eval_criteria_prompt": "Q: {q}\nA: {a}",
            "reference_type": "text",
            "template_mapping": {
                "q": "example_question",
                "a": "model_output",
            },
        }
    )


def test_ascii_art_vlm_judge_handles_null_usage():
    judger = _make_ascii_judger()
    img = Image.new("RGB", (8, 8), color="white")
    ok_resp = _make_response(payload={"choices": [{"message": {"content": "yes"}}], "usage": None})

    with patch.object(requests, "post", return_value=ok_resp):
        result = judger.query([img, img])

    assert result == "yes"


def test_openai_vlm_judge_handles_null_usage():
    judger = _make_vlm_judger()
    ok_resp = _make_response(payload={"choices": [{"message": {"content": "**Score**: 8"}}], "usage": None})

    with patch.object(requests, "post", return_value=ok_resp):
        result = judger.query({}, "answer", [], "question")

    assert result == "**Score**: 8"


@pytest.fixture(params=["ascii", "openai"])
def query(request):
    if request.param == "ascii":
        img = Image.new("RGB", (8, 8), color="white")
        return lambda: _make_ascii_judger().query([img, img])
    return lambda: _make_vlm_judger().query({}, "answer", [], "question")


@pytest.mark.parametrize(
    "payload, cause",
    [
        ({"choices": []}, "choices"),
        ({"choices": [{}]}, "message"),
        ({"choices": [{"message": {"content": None}}]}, "empty or filtered"),
        (None, "non-JSON"),
    ],
)
def test_judge_raises_after_retries(query, payload, cause):
    error = requests.exceptions.JSONDecodeError("Expecting value", "<html>502</html>", 0) if payload is None else None
    bad = _make_response(payload, error)
    with patch.object(requests, "post", side_effect=[bad] * 3) as post, patch("time.sleep") as sleep:
        with pytest.raises(RuntimeError, match=cause):
            query()
    assert post.call_count == 3
    assert sleep.call_count == 2
    assert all(call.args[0] > 0 for call in sleep.call_args_list)


def test_judge_recovers_after_invalid_responses(query):
    bad = _make_response(json_error=requests.exceptions.JSONDecodeError("Expecting value", "<html>502</html>", 0))
    empty = _make_response({"choices": []})
    ok = _make_response({"choices": [{"message": {"content": "yes"}}], "usage": {"total_tokens": 42}})
    with patch.object(requests, "post", side_effect=[bad, empty, ok]), patch("time.sleep"):
        assert query() == "yes"


def test_openai_judge_preserves_repetitive_prompt_score():
    message = "Sorry! We've encountered an issue with repetitive patterns in your prompt. Please try again with a different prompt."
    with patch.object(requests, "post", return_value=_make_response({"error": {"type": "invalid_request_error", "message": message}})) as post:
        assert _make_vlm_judger().query({}, "answer", [], "question") == f"**Score explanation**: {message}\n\n**Score**: 0"
    post.assert_called_once()
