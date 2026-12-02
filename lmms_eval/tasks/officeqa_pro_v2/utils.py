"""OfficeQA Pro V2 requests for a corpus-enabled agent and the official exact-tolerance score."""

import os
from collections.abc import Mapping, Sequence
from typing import Any

from lmms_eval.tasks.officeqa_pro_v2.reward import score_answer


def _agent_instructions() -> str:
    corpus = os.environ.get("OFFICEQA_CORPUS_DIR")
    if not corpus:
        raise ValueError("Set OFFICEQA_CORPUS_DIR to the corpus directory visible to the agent. See the task README.")
    return (
        f"Answer the question using the U.S. Federal Accounts of Receipts and Expenditures in {corpus}. "
        "Search the corpus and read the relevant portions of the documents. You may use web search for supplementary "
        "information and code for calculations. If several reports revise the same figure, use the latest "
        "revision unless the question specifies a particular date or source. Keep full precision until the requested "
        "rounding step. Put your supporting calculations and sources in <REASONING> tags and only the requested value "
        "or list in <FINAL_ANSWER> tags. Give a final answer without asking a follow-up question."
    )


def doc_to_messages(
    doc: Mapping[str, Any],
    lmms_eval_specific_kwargs: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build system and user chat messages for a corpus-enabled agent."""
    _ = lmms_eval_specific_kwargs
    return [
        {"role": "system", "content": [{"type": "text", "text": _agent_instructions()}]},
        {"role": "user", "content": [{"type": "text", "text": doc["question"]}]},
    ]


def doc_to_text(
    doc: Mapping[str, Any],
    lmms_eval_specific_kwargs: dict[str, Any] | None = None,
) -> str:
    """Build a plain-text prompt for simple backends."""
    _ = lmms_eval_specific_kwargs
    return f"{_agent_instructions()}\n\n{doc['question']}"


def process_results(doc: Mapping[str, Any], results: Sequence[Any]) -> dict[str, float]:
    """Score a single model reply with the official zero-tolerance OfficeQA reward."""
    predicted = results[0] if results else ""
    return {"officeqa_pro_v2_accuracy": score_answer(doc["answer"], predicted, tolerance=0.0)}
