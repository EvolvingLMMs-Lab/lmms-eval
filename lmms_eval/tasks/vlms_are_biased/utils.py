"""Utility functions for VLMs Are Biased benchmark."""

import re
from collections import defaultdict
from typing import Any, Dict, Optional

from lmms_eval.tasks._task_utils.yes_no_extract import extract_yes_no_answer

_BRACKETED = re.compile(r"\{([^{}]*)\}")
_INTEGER = re.compile(r"-?\d+")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def _bracketed_count(response: str) -> str:
    """First integer in the last curly brackets of ``response``, or ``""``.

    The counting prompts ask for "a number in curly brackets, e.g., {9}". The
    benchmark's own ``evaluation/score.py`` reads the last bracketed answer the
    same way, so numbers in the words before it are not part of the count.
    """
    bracketed = _BRACKETED.findall(response)
    match = _INTEGER.search(bracketed[-1]) if bracketed else None
    return match.group() if match else ""


def _only_number(text: str) -> float | None:
    """The number in ``text`` if it states exactly one, else ``None``."""
    numbers = {float(number) for number in _NUMBER.findall(text)}
    return numbers.pop() if len(numbers) == 1 else None


def vlms_are_biased_doc_to_visual(doc: dict[str, Any]) -> list:
    """Extract image from document.

    Args:
        doc: Document containing image field

    Returns:
        List containing the RGB image
    """
    return [doc["image"].convert("RGB")]


def vlms_are_biased_doc_to_text(doc: dict[str, Any], lmms_eval_specific_kwargs: Optional[Dict[str, str]] = None) -> str:
    """Format question text with optional prompt additions.

    Args:
        doc: Document containing prompt field
        lmms_eval_specific_kwargs: Optional pre/post prompts

    Returns:
        Formatted question string
    """
    if lmms_eval_specific_kwargs is None:
        lmms_eval_specific_kwargs = {}

    # Use the prompt field directly from the dataset
    prompt = doc.get("prompt", "")

    # Allow optional pre/post prompts (for experimental variations)
    pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", "")
    post_prompt = lmms_eval_specific_kwargs.get("post_prompt", "")

    return f"{pre_prompt}{prompt}{post_prompt}"


def vlms_are_biased_process_results(doc: dict[str, Any], results: list[str]) -> dict[str, Any]:
    """Process model results and compute accuracy and bias ratio.

    Args:
        doc: Document containing ground truth and expected bias
        results: List containing model prediction

    Returns:
        Dictionary with accuracy and bias_ratio metrics
    """
    pred = results[0].strip()
    ground_truth = str(doc["ground_truth"]).strip()
    expected_bias = str(doc["expected_bias"]).strip()
    topic = doc.get("topic", "unknown")

    # Normalize for comparison (case-insensitive, handle Yes/No in braces)
    pred_normalized = pred.lower().strip("{}").strip()
    gt_normalized = ground_truth.lower().strip("{}").strip()
    bias_normalized = expected_bias.lower().strip("{}").strip()
    if gt_normalized in ("yes", "no"):
        pred_normalized = extract_yes_no_answer(pred) or pred_normalized
    else:
        pred_normalized = _bracketed_count(pred) or pred_normalized

    # Check for exact match with ground truth
    is_correct = pred_normalized == gt_normalized

    # Also check if prediction matches expected bias (measures bias)
    matches_bias = pred_normalized == bias_normalized

    # Try to extract and compare numbers if exact match fails
    if not is_correct and not matches_bias:
        pred_number = _only_number(pred_normalized)
        if pred_number is not None:
            is_correct = pred_number == _only_number(gt_normalized)
            matches_bias = pred_number == _only_number(bias_normalized)

    # Each metric keeps its topic for the mean over topics, and its 0/1 value under "score",
    # which the standard-error and --baseline comparisons read.
    return {
        "accuracy": {"topic": topic, "score": float(is_correct)},
        "bias_ratio": {"topic": topic, "score": float(matches_bias)},
        "accuracy_by_topic": {"topic": topic, "correct": is_correct},
    }


def _mean_over_topics(results: list[dict[str, Any]]) -> float:
    """Mean over topics of each topic's rate, as the paper and the benchmark's evaluation/score.py report it.

    The topics differ in size (the main split has 792 Optical Illusion rows and 168
    Game Boards rows), so this differs from the mean over all rows.
    """
    per_topic: dict[str, list[float]] = defaultdict(list)
    for result in results:
        per_topic[result["topic"]].append(result["score"])
    if not per_topic:
        return float("nan")
    return sum(sum(values) / len(values) for values in per_topic.values()) / len(per_topic)


def vlms_are_biased_accuracy(results: list[dict[str, Any]]) -> float:
    """Accuracy averaged over topics."""
    return _mean_over_topics(results)


def vlms_are_biased_bias_ratio(results: list[dict[str, Any]]) -> float:
    """Share of answers that match the expected bias, averaged over topics."""
    return _mean_over_topics(results)


def vlms_are_biased_aggregate_by_topic(
    results: list[dict[str, Any]],
) -> dict[str, float]:
    """Aggregate results by topic.

    Args:
        results: List of result dictionaries with topic and correctness

    Returns:
        Dictionary mapping topic names to accuracy scores
    """
    topic_correct: dict[str, int] = defaultdict(int)
    topic_total: dict[str, int] = defaultdict(int)

    for result in results:
        topic = result["topic"]
        correct = result["correct"]

        topic_total[topic] += 1
        if correct:
            topic_correct[topic] += 1

    # Calculate accuracy per topic
    topic_accuracy = {}
    for topic in topic_total:
        accuracy = topic_correct[topic] / topic_total[topic]
        topic_accuracy[topic] = accuracy

    # Add overall accuracy
    total_correct = sum(topic_correct.values())
    total = sum(topic_total.values())
    topic_accuracy["overall"] = total_correct / total if total > 0 else 0.0

    return topic_accuracy
