"""CountQA: object counting on hand-captured, cluttered real-world photos.

Each image of ``Jayant-Sravan/CountQA`` carries one or more counting questions;
``countqa_process_docs`` expands them into one document per question. Scoring is
exact match of the predicted integer against the in-situ annotated count.
"""

import re
from typing import Any, Dict, List, Optional

import datasets
from PIL import Image

_NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}
# Consume decimals in full so the search cannot pick up a prefix of "12.5" or "1,200.5".
_NUMBER_RE = re.compile(r"(?<![\d.])(?:\d{1,3}(?:,\d{3})+(?![\d,])|\d+)(?:\.\d+)?")
_WORD_RE = re.compile(r"\b(" + "|".join(_NUMBER_WORDS) + r")\b", re.IGNORECASE)
# A count joined to another by "or" or "to" ("3 or 4", "3 (or 4)", "three to four"),
# or to a number by a hyphen or en dash with no space ("3-4", "2–3"), gives a range.
_COUNT = r"(?:\d|\b(?:" + "|".join(_NUMBER_WORDS) + r")\b)"
_RANGE_AFTER_RE = re.compile(r"\s*[,(]?\s*\b(?:or|to)\b\s*" + _COUNT + r"|[-–]\d", re.IGNORECASE)
_RANGE_BEFORE_RE = re.compile(_COUNT + r"\s*[,(]?\s*\b(?:or|to)\b\s*$|\d[-–]$", re.IGNORECASE)


def countqa_process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    """Expand every image row into one document per (question, answer) pair."""

    def _expand(batch: Dict[str, List[Any]], indices: List[int]) -> Dict[str, List[Any]]:
        out: Dict[str, List[Any]] = {key: [] for key in ("image", "question", "answer", "image_index", "qa_index", "is_focused", "categories", "objects")}
        for row, image_index in enumerate(indices):
            for qa_index, (question, answer) in enumerate(zip(batch["questions"][row], batch["answers"][row])):
                out["image"].append(batch["image"][row])
                out["question"].append(str(question).strip())
                out["answer"].append(str(answer).strip())
                out["image_index"].append(image_index)
                out["qa_index"].append(qa_index)
                out["is_focused"].append(bool(batch["is_focused"][row]))
                out["categories"].append(list(batch["categories"][row] or []))
                out["objects"].append([str(obj).strip() for obj in (batch["objects"][row] or [])])
        return out

    return dataset.map(_expand, batched=True, batch_size=16, with_indices=True, remove_columns=dataset.column_names)


def countqa_doc_to_visual(doc: Dict[str, Any]) -> List[Image.Image]:
    """Return the image of the document as RGB."""
    return [doc["image"].convert("RGB")]


def countqa_doc_to_text(doc: Dict[str, Any], lmms_eval_specific_kwargs: Optional[Dict[str, Any]] = None) -> str:
    """Build the counting prompt from the question and the configured pre/post prompts."""
    kwargs = lmms_eval_specific_kwargs or {}
    return f"{kwargs.get('pre_prompt', '')}{doc['question']}{kwargs.get('post_prompt', '')}"


def _is_negative(text: str, start: int) -> bool:
    """Whether a minus sign precedes the number at ``start`` ("-3"), unlike the hyphen of "3-4"."""
    return start > 0 and text[start - 1] in "-−" and (start == 1 or not text[start - 2].isalnum())


def parse_count(response: str) -> Optional[int]:
    """Extract the first integer of the final answer, or ``None`` if there is none.

    Text up to the last ``</think>`` is dropped so that reasoning models are scored
    on their final answer. Thousands separators (``1,200``) and the number words
    zero-twenty are accepted; decimals and negative numbers are not counts and are
    ignored. An answer whose count is part of a range ("3 or 4", "3-4", "three to
    four") gives no single count, so it returns ``None``.
    """
    text = response.rsplit("</think>", 1)[-1]
    match = next((m for m in _NUMBER_RE.finditer(text) if "." not in m.group() and not _is_negative(text, m.start())), None)
    if match:
        count = int(match.group().replace(",", ""))
    else:
        match = _WORD_RE.search(text)
        if not match:
            return None
        count = _NUMBER_WORDS[match.group(1).lower()]
    if _RANGE_BEFORE_RE.search(text, 0, match.start()) or _RANGE_AFTER_RE.match(text, match.end()):
        return None
    return count


def countqa_process_results(doc: Dict[str, Any], results: List[str]) -> Dict[str, Dict[str, Any]]:
    """Score one prediction; every metric receives the same per-sample record."""
    pred = parse_count(results[0] if results else "")
    target = int(doc["answer"])
    record = {
        "image_index": doc["image_index"],
        "qa_index": doc["qa_index"],
        "is_focused": bool(doc["is_focused"]),
        "target": target,
        "pred": pred,
        "correct": pred == target,
        "off_by_one": pred is not None and abs(pred - target) <= 1,
    }
    return {metric: record for metric in ("countqa_acc", "countqa_off_by_one_acc", "countqa_focused_acc", "countqa_unfocused_acc")}


def _mean(values: List[bool]) -> float:
    return sum(values) / len(values) if values else float("nan")


def countqa_aggregate_acc(results: List[Dict[str, Any]]) -> float:
    """Exact-match accuracy over all questions."""
    return _mean([r["correct"] for r in results])


def countqa_aggregate_off_by_one_acc(results: List[Dict[str, Any]]) -> float:
    """Share of answers within one of the true count."""
    return _mean([r["off_by_one"] for r in results])


def countqa_aggregate_focused_acc(results: List[Dict[str, Any]]) -> float:
    """Exact-match accuracy on images annotated as close-up (``is_focused``)."""
    return _mean([r["correct"] for r in results if r["is_focused"]])


def countqa_aggregate_unfocused_acc(results: List[Dict[str, Any]]) -> float:
    """Exact-match accuracy on wide-shot images where the target is one of many objects."""
    return _mean([r["correct"] for r in results if not r["is_focused"]])
