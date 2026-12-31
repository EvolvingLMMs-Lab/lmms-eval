"""Task hooks and metric aggregation for OmniLiveAct."""

from __future__ import annotations

import json
import os
import re
import threading
from typing import Any, Dict, List, Optional

from lmms_eval.models.model_utils.omniliveact import load_omniliveact_case
from lmms_eval.tasks.omniliveact.judge import LLMArgJudge
from lmms_eval.tasks.omniliveact.scoring import score_result

_ARG_JUDGE: Optional[LLMArgJudge] = None
_ARG_JUDGE_LOCK = threading.Lock()


def _get_arg_judge() -> LLMArgJudge:
    """Build the schema-grounded argument judge on first use."""

    global _ARG_JUDGE
    if _ARG_JUDGE is None:
        with _ARG_JUDGE_LOCK:
            if _ARG_JUDGE is None:
                _ARG_JUDGE = LLMArgJudge()
    return _ARG_JUDGE


def omniliveact_doc_to_visual(doc: Dict[str, Any]) -> List[str]:
    """Return the case's video path; the streaming wrapper resolves its parent dir."""

    video_path = str(doc.get("video_path") or "")
    if not video_path:
        case_dir = doc.get("case_dir")
        if case_dir:
            video_path = os.path.join(str(case_dir), "video.mp4")
    return [video_path] if video_path else []


def omniliveact_doc_to_text(doc: Dict[str, Any]) -> str:
    """The per-case slot-protocol system prompt is the model's actual context."""

    return str(doc.get("system_prompt") or doc.get("question_text") or "")


def _parse_result_payload(raw: str) -> Dict[str, Any]:
    text = str(raw or "").strip()
    if not text:
        raise ValueError("empty model response for OmniLiveAct case")
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.S)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError(f"OmniLiveAct model response is not JSON: {text[:500]}")
        payload = json.loads(text[start : end + 1])
    if not isinstance(payload, dict):
        raise ValueError(f"OmniLiveAct model response must be a JSON object, got {type(payload).__name__}")
    if payload.get("error"):
        raise RuntimeError(f"OmniLiveAct model generation failed: {payload['error']}")
    return payload


def score_omniliveact_response(doc: Dict[str, Any], raw: str, arg_judge: Any = None) -> Dict[str, Any]:
    """Score one model response; exposed separately for unit tests."""

    case_dir = doc.get("case_dir")
    if not case_dir:
        raise ValueError("OmniLiveAct doc is missing case_dir")
    case = load_omniliveact_case(case_dir)
    result = _parse_result_payload(raw)
    judge = arg_judge if arg_judge is not None else _get_arg_judge()
    return score_result(result, case, judge)


def omniliveact_process_results(doc: Dict[str, Any], results: List[str]) -> Dict[str, Dict[str, int]]:
    """Return weighted counts for the five official OmniLiveAct metrics."""

    metrics = score_omniliveact_response(doc, results[0] if results else "")
    n_actions = int(metrics["n_actions"])
    return {
        "omniliveact_task_pass_at_1": {"num": int(metrics["task_pass"]), "den": 1},
        "omniliveact_action_pass_at_1": {"num": int(metrics["action_pass"]), "den": n_actions},
        "omniliveact_trigger_timing_accuracy": {"num": int(metrics["timing_pm2_hits"]), "den": n_actions},
        "omniliveact_tool_name_accuracy": {"num": int(metrics["tool_name_correct"]), "den": n_actions},
        "omniliveact_argument_semantic_pass_rate": {"num": int(metrics["args_pass_ge4"]), "den": int(metrics["args_judged"])},
    }


def omniliveact_ratio_aggregate(results: List[Dict[str, int]]) -> float:
    """Micro-average over documents and return a percentage (0–100)."""

    numerator = sum(int(item.get("num", 0)) for item in results)
    denominator = sum(int(item.get("den", 0)) for item in results)
    return (100.0 * numerator / denominator) if denominator else 0.0
