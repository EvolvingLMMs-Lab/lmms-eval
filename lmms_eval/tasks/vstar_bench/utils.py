import re
from collections import defaultdict

from loguru import logger as eval_logger

from lmms_eval.tasks._task_utils.mcq_extract import extract_final_mcq_answer


def vstar_doc_to_visual(doc):
    """Convert document to visual input."""
    return [doc["image"].convert("RGB")]


def vstar_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    """Convert document to text prompt with options."""
    question = doc["text"]

    # Extract options from the question text
    # The format is typically: "Question text? (A) option1 (B) option2 (C) option3 (D) option4"
    options_match = re.findall(r"\([A-D]\)\s*([^()]+?)(?=\s*\([A-D]\)|$)", question)

    if options_match:
        # Clean up the question text (remove the options part)
        question_text = question.split("(A)")[0].strip()

        # Format options
        option_letters = ["A", "B", "C", "D"]
        options_formatted = []
        for i, option in enumerate(options_match):
            if i < len(option_letters):
                options_formatted.append(f"{option_letters[i]}. {option.strip()}")

        # Reconstruct the question with properly formatted options
        question = f"{question_text}\n" + "\n".join(options_formatted)

    # Add pre-prompt and post-prompt if specified
    if lmms_eval_specific_kwargs:
        if "pre_prompt" in lmms_eval_specific_kwargs and lmms_eval_specific_kwargs["pre_prompt"]:
            question = f"{lmms_eval_specific_kwargs['pre_prompt']}{question}"
        if "post_prompt" in lmms_eval_specific_kwargs and lmms_eval_specific_kwargs["post_prompt"]:
            question = f"{question}{lmms_eval_specific_kwargs['post_prompt']}"

    return question


_OPTION_LETTERS = ["A", "B", "C", "D"]

# Fallbacks for replies the shared reader abstains on. The letter must stand
# alone: a word that starts or ends with A-D ("Based", "bed.", "a tea cup.")
# names no option.
_LEADING_LABEL = re.compile(r"^\(?([A-D])(?:\s*[.):\]]|\s*$)")
_DECLARED = re.compile(r"(?i:\b(?:the\s+)?(?:answer|choice|option)(?:\s+is)?)\s*[:\s]\s*\(?([A-D])\)?(?![A-Za-z0-9])(?!\s+(?:is|are)\s+(?:not|wrong|incorrect|false)\b|\s+isn't\b)")
_PARENTHESIZED = re.compile(r"\(([A-D])\)")


def vstar_option_letters(doc):
    """Letters of the options listed inline in ``doc["text"]`` ("(A) ... (B) ..."), A-D if none are found."""
    letters = sorted(set(re.findall(r"\(([A-D])\)", doc.get("text", "") or "")))
    return letters or list(_OPTION_LETTERS)


def extract_answer_letter(response, options=None):
    """Extract the answer letter from model response, or ``None`` if it states none.

    ``options`` limits the result to the letters the question offers
    (two-option relative-position questions only have A and B).
    """
    options = [letter.upper() for letter in (options or _OPTION_LETTERS)]
    if not isinstance(response, str):
        return None
    final_answer = extract_final_mcq_answer(response, options)
    if final_answer:
        return final_answer

    # Case is kept: a lowercase letter or an uppercase letter inside a word is not a label.
    response = response.strip()
    for pattern in (_LEADING_LABEL, _DECLARED):
        match = pattern.search(response)
        if match and match.group(1) in options:
            return match.group(1)

    # A single parenthesized option, "... so I pick (B) ...". Several distinct ones are ambiguous.
    parenthesized = {letter for letter in _PARENTHESIZED.findall(response) if letter in options}
    if len(parenthesized) == 1:
        return parenthesized.pop()

    return None


def vstar_process_results(doc, results):
    """
    Process the model results and compare with ground truth.

    Args:
        doc: a instance of the eval dataset
        results: [pred]
    Returns:
        a dictionary with key: metric name, value: metric value
    """
    pred = results[0] if results else ""

    # Extract predicted answer letter
    pred_letter = extract_answer_letter(pred, vstar_option_letters(doc))

    # The label in the dataset should be the correct answer letter (A, B, C, or D)
    gt_letter = doc["label"].strip().upper()

    # Score 1 if correct, 0 otherwise
    score = 1.0 if pred_letter == gt_letter else 0.0

    # Get category for aggregation
    category = doc.get("category", "unknown")

    # Log for debugging
    if score == 0:
        eval_logger.debug(f"Question: {doc['text'][:100]}...")
        eval_logger.debug(f"Predicted: {pred_letter}, Ground Truth: {gt_letter}")
        eval_logger.debug(f"Raw prediction: {pred}")

    # Return metrics for different aggregations
    result = {"question_id": doc["question_id"], "category": category, "score": score, "prediction": pred_letter, "ground_truth": gt_letter}

    return {f"vstar_{category}_acc": result, "vstar_overall_acc": result}


def vstar_aggregate_results(results):
    """
    Aggregate results by category and overall.

    Args:
        results: a list of values returned by process_results
    Returns:
        Aggregated accuracy score
    """
    if not results:
        return 0.0

    # Group by category
    category_scores = defaultdict(list)
    all_scores = []

    for result in results:
        category = result["category"]
        score = result["score"]
        category_scores[category].append(score)
        all_scores.append(score)

    # Calculate accuracy for each category
    for category, scores in category_scores.items():
        if scores:
            acc = sum(scores) / len(scores) * 100.0
            eval_logger.info(f"{category}: {acc:.2f}% (n={len(scores)})")

    # Calculate overall accuracy
    if all_scores:
        overall_acc = sum(all_scores) / len(all_scores) * 100.0
        eval_logger.info(f"Overall: {overall_acc:.2f}% (n={len(all_scores)})")
        return overall_acc

    return 0.0


def _vstar_category_docs(dataset, name):
    docs = dataset.filter(lambda category: category == name, input_columns="category")
    if len(docs) == 0:
        raise ValueError(f"V*-Bench has no question with category {name!r}; the dataset has {sorted(set(dataset['category']))}")
    return docs


def vstar_direct_attributes_docs(dataset):
    """Keep only the direct_attributes questions (the hub dataset has one config with both categories)."""
    return _vstar_category_docs(dataset, "direct_attributes")


def vstar_relative_position_docs(dataset):
    """Keep only the relative_position questions (the hub dataset has one config with both categories)."""
    return _vstar_category_docs(dataset, "relative_position")
