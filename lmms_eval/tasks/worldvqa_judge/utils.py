"""WorldVQA with Moonshot's detailed-answer prompt and text judge."""

import os
import re
from functools import lru_cache
from pathlib import Path

from lmms_eval.api.metrics import exact_match_hf_evaluate
from lmms_eval.llm_judge import Request, ServerConfig, get_server
from lmms_eval.llm_judge.base import ServerInterface
from lmms_eval.tasks.worldvqa.utils import worldvqa_doc_to_visual as doc_to_visual

__all__ = ["doc_to_visual", "doc_to_text", "process_results"]

# MoonshotAI/WorldVQA, eval/eval.py, JUDGE_WORLDQA_PROMPT_EN.
JUDGE_PROMPT = Path(__file__).with_name("judge_prompt.txt").read_text(encoding="utf-8")


def doc_to_text(doc: dict, lmms_eval_specific_kwargs=None) -> str:
    """Use the language flag and preserve the authors' instruction verbatim."""
    instruction = "请尽可能提供详细的回答。\n" if doc["language"] == "zh" else "Please provide as much detail as possible in your answer. \n"
    return instruction + doc["question"]


@lru_cache(maxsize=1)
def _judge() -> ServerInterface:
    config = ServerConfig(model_name=os.getenv("JUDGE_MODEL", "gpt-oss-120b"), temperature=0.0)
    return get_server(server_name="openai", config=config)


def process_results(doc: dict, results: list[str]) -> dict[str, int]:
    """Score one final answer with both the WorldVQA judge and exact match."""
    answer = results[0]
    if "Failed to obtain answer via API. " in answer or "LMMS_EVAL_REQUEST_FAILED" in answer:
        raise RuntimeError("WorldVQA generation failed")
    answer = answer.rsplit("</think>", 1)[-1].strip()
    if not answer or "<think>" in answer:
        return {"accuracy": 0, "exact_match": 0}

    prompt = JUDGE_PROMPT.format(question=doc["question"], model_answer=answer, ground_truth_answer=doc["answer"])
    response = _judge().evaluate(Request(messages=[{"role": "user", "content": prompt}]))
    if not response.success:
        raise RuntimeError("WorldVQA judge request failed")
    # Only the final label decides accuracy. An invalid verdict scores zero.
    correct = re.fullmatch(r"Evaluation: \S[^\r\n]*(?:\r?\n)+Label: Correct", (response.content or "").strip())
    em = exact_match_hf_evaluate(predictions=[answer], references=[doc["answer"].strip()], ignore_case=True, ignore_punctuation=True)
    return {"accuracy": int(correct is not None), "exact_match": int(em["exact_match"])}
