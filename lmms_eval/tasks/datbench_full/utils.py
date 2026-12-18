"""DatBench-Full task adapters and official per-example evaluation."""

import json
import os
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from PIL import Image

from lmms_eval.api.reasoning import strip_reasoning_tags

if TYPE_CHECKING:
    from datbench import JudgeRequest

    from lmms_eval.llm_judge import ServerInterface


def doc_to_visual(doc: dict) -> list[Image.Image]:
    """Pass the original image to the model."""
    return [doc["image"]] if doc.get("image") is not None else []


def doc_to_text(doc: dict, lmms_eval_specific_kwargs: dict | None = None) -> str:
    """Preserve the exact prompt delimiters from the dataset."""
    fmt = doc.get("prompt_format") or {}
    return f"{fmt.get('prefix', '')}{doc['question']}{fmt.get('suffix', '')}"


def doc_to_messages(doc: dict, lmms_eval_specific_kwargs: dict | None = None) -> list[dict[str, Any]]:
    """Build the single multimodal user turn used by DatBench."""
    content = [{"type": "image", "url": image} for image in doc_to_visual(doc)]
    content.append({"type": "text", "text": doc_to_text(doc)})
    return [{"role": "user", "content": content}]


@lru_cache(maxsize=1)
def _judge_server() -> "ServerInterface":
    from lmms_eval.llm_judge import ServerConfig, get_server

    model = os.getenv("JUDGE_MODEL_NAME")
    if not model:
        raise RuntimeError("Set JUDGE_MODEL_NAME for DatBench-Full judge examples. See the task README.")
    return get_server(server_name="openai", config=ServerConfig(model_name=model, temperature=0.0, top_p=1.0, max_tokens=256))


def _judge(doc: dict, capability: str, request: "JudgeRequest") -> str:
    from datbench.datasets_scoring.evaluation_utils.erma_utils import extract_final_answer

    from lmms_eval.llm_judge import Request

    # The rubrics refer to these exact fields in DatBench's reference judge payload.
    raw = request.vlm_response.strip()
    payload = {
        "question": doc_to_text(doc).strip(),
        "ground_truth": request.ground_truth,
        "accepted_answers": list(doc.get("all_answers") or []),
        "model_response": extract_final_answer(raw).strip() or raw,
        "context": {
            "sample_id": request.id,
            "capability": capability,
            "source_info": doc.get("source_info") or {},
            "eval_metrics": doc.get("eval_metrics") or {},
            "metadata": json.loads(doc.get("metadata") or "{}"),
        },
    }
    system = "You are a strict evaluator. Follow the provided rubric exactly and return only a final boolean decision."
    user = (
        f"{request.judge_prompt}\n\nEvaluate the following sample payload:\n{json.dumps(payload)}\n\n"
        'Output format requirement (must follow exactly):\n{"answer": true|false}\n'
        "Do not output anything else. No reason field, no explanation, no extra keys."
    )
    response = _judge_server().evaluate(Request(messages=[{"role": "system", "content": system}, {"role": "user", "content": user}]))
    if not response.success:
        raise RuntimeError(f"DatBench-Full judge failed for {request.id}: {response.error_message}")
    return strip_reasoning_tags(response.content, [["<think>", "</think>"]])


def process_results(doc: dict, results: list[str]) -> dict[str, float]:
    """Return the official score, including fractional credit and strict judge verdicts."""
    from datbench import DatBenchEvaluator, JudgeResponse, VLMResponse

    if not results:
        raise ValueError(f"Missing prediction for {doc['id']}")
    # IDs have the form db_<capability>_<index>.
    _, capability, _ = doc["id"].split("_", 2)
    if doc["source_info"]["dataset"] == "ocrbench-v2" and json.loads(doc.get("metadata") or "{}").get("type") in {"full-page OCR en", "full-page OCR cn"}:
        # Without WordNet the official scorer silently assigns zero to METEOR.
        from nltk.corpus import wordnet

        wordnet.ensure_loaded()

    # lmms-eval drops media before scoring. DatBench still expects the image key.
    evaluator = DatBenchEvaluator([{**doc, "image": None}], capability)
    predictions = [VLMResponse(id=doc["id"], raw_output=strip_reasoning_tags(results[0], [["<think>", "</think>"]]))]
    verdicts = [JudgeResponse(id=req.id, raw_judge_output=_judge(doc, capability, req)) for req in evaluator.create_judge_tasks(predictions)]
    report = evaluator.compute_metrics(predictions, judge_responses=verdicts, strict_judge=True)
    (result,) = report.results
    return {"accuracy": float(result.score)}
