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


def test_ascii_art_vlm_judge_retries_on_non_json_response():
    judger = _make_ascii_judger()
    img = Image.new("RGB", (8, 8), color="white")
    bad_resp = _make_response(json_error=requests.exceptions.JSONDecodeError("Expecting value", "<html>502 Bad Gateway</html>", 0))
    ok_resp = _make_response(payload={"choices": [{"message": {"content": "yes"}}], "usage": {"total_tokens": 42}})

    with patch.object(ascii_art_vlm_judge.requests, "post", side_effect=[bad_resp, ok_resp]) as mock_post:
        result = judger.query([img, img])

    assert result == "yes"
    assert mock_post.call_count == 2


def test_ascii_art_vlm_judge_handles_null_usage():
    judger = _make_ascii_judger()
    img = Image.new("RGB", (8, 8), color="white")
    ok_resp = _make_response(payload={"choices": [{"message": {"content": "yes"}}], "usage": None})

    with patch.object(ascii_art_vlm_judge.requests, "post", return_value=ok_resp):
        result = judger.query([img, img])

    assert result == "yes"


@pytest.mark.parametrize(
    "payload",
    [
        {"choices": [], "usage": None},
        {"choices": [{}], "usage": {"total_tokens": 10}},
    ],
)
def test_ascii_art_vlm_judge_handles_empty_choices_or_missing_message(payload):
    judger = _make_ascii_judger()
    img = Image.new("RGB", (8, 8), color="white")
    resp = _make_response(payload=payload)

    with patch.object(ascii_art_vlm_judge.requests, "post", return_value=resp):
        result = judger.query([img, img])

    assert result == ""


def test_openai_vlm_judge_handles_null_usage():
    judger = _make_vlm_judger()
    ok_resp = _make_response(payload={"choices": [{"message": {"content": "**Score**: 8"}}], "usage": None})

    with patch.object(vlm_as_judge.requests, "post", return_value=ok_resp):
        result = judger.query({}, "answer", [], "question")

    assert result == "**Score**: 8"


@pytest.mark.parametrize(
    "payload",
    [
        {"choices": [], "usage": None},
        {"choices": [{}], "usage": {"total_tokens": 10}},
    ],
)
def test_openai_vlm_judge_handles_empty_choices_or_missing_message(payload):
    judger = _make_vlm_judger()
    resp = _make_response(payload=payload)

    with patch.object(vlm_as_judge.requests, "post", return_value=resp):
        result = judger.query({}, "answer", [], "question")

    assert result == ""
