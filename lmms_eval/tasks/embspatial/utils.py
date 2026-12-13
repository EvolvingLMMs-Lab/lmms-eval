import logging
import re
import string
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from lmms_eval.tasks._task_utils.mcq_extract import extract_final_mcq_answer

eval_logger = logging.getLogger("lmms-eval")

with open(Path(__file__).parent / "_default_template_yaml", "r") as f:
    raw_data = f.readlines()
    safe_data = []
    for i, line in enumerate(raw_data):
        # remove function definition since yaml load cannot handle it
        if "!function" not in line:
            safe_data.append(line)

    config = yaml.safe_load("".join(safe_data))


# Fallback for replies the shared reader abstains on. The option letter must
# stand alone: the first letter of a word ("Based", "In", "left") is not a label.
# Only "A" is also an article, so a later letter may be followed by a word ("B left").
_LEADING_LABEL = re.compile(r"^\(?([A-D])(?:\s*[.):\]]|\s*[,;\u2013\u2014]|\s+-|(?<=[B-Z])\s|\s*$)")


def _extract_answer_letter(text: str) -> str:
    """
    Extract the answer choice letter from a string.

    Examples:
    'A) answer2' -> 'A'
    '(B) answer' -> 'B'
    'C' -> 'C'
    '(C)' -> 'C'
    'A.' -> 'A'
    'B - the towel is nearest' -> 'B'
    'Based on the image, C' -> ''
    'In the image, the lamp is above the table.' -> ''

    Return an empty string if no letter is found.
    """
    final_answer = extract_final_mcq_answer(text, list("ABCD"))
    if final_answer:
        return final_answer

    match = _LEADING_LABEL.match(text.strip())
    if match:
        return match.group(1)
    return ""


def embspatial_doc_to_text(doc: dict[str, Any], lmms_eval_specific_kwargs: Optional[dict[str, Any]] = None) -> str:
    if lmms_eval_specific_kwargs is None:
        lmms_eval_specific_kwargs = {}

    options = doc["answer_options"]
    formatted_lines = []
    for i, item in enumerate(options):
        letter = chr(65 + i)
        formatted_lines.append(f"{letter}) {item}")
    options_string = "\n".join(formatted_lines)
    prompt = lmms_eval_specific_kwargs.get("pre_prompt", "") + doc["question"] + "\n" + options_string
    return prompt


def embspatial_doc_to_visual(doc: dict) -> list:
    return [doc["image"].convert("RGB")]


def _format_neo_ov_content(images: list, prompt: str) -> list:
    if len(images) == 1:
        return [{"type": "image", "url": images[0]}, {"type": "text", "text": prompt}]

    content = []
    for idx, image in enumerate(images, start=1):
        content.append({"type": "text", "text": f"Image-{idx}: "})
        content.append({"type": "image", "url": image})
    content.append({"type": "text", "text": prompt})
    return content


def _embspatial_neo_ov_prompt(doc: dict[str, Any]) -> str:
    question = doc["question"].replace("<image>", "").strip()
    hint = doc.get("hint")
    if hint is not None and hint == hint:
        question = f"{hint}\n{question}"

    options = doc["answer_options"]
    for idx, item in enumerate(options):
        question += f"\n{string.ascii_uppercase[idx]}. {item}"

    return question + "\nAnswer with the option's letter from the given choices directly."


def embspatial_doc_to_messages(doc: dict[str, Any], lmms_eval_specific_kwargs: Optional[dict[str, Any]] = None) -> list:
    lmms_eval_specific_kwargs = lmms_eval_specific_kwargs or {}
    images = embspatial_doc_to_visual(doc)

    if lmms_eval_specific_kwargs.get("prompt_format") == "neo_ov":
        prompt = _embspatial_neo_ov_prompt(doc)
        return [{"role": "user", "content": _format_neo_ov_content(images, prompt)}]

    prompt = embspatial_doc_to_text(doc, lmms_eval_specific_kwargs)
    content = [{"type": "image", "url": image} for image in images]
    content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content}]


DATA_SOURCES = ["ai2thor", "mp3d", "scannet"]


def embspatial_process_results(doc, results):
    choices = ["A", "B", "C", "D"]
    # extract grounded answer
    grounded_output = choices[doc["answer"]]
    response = results[0]

    # extract predicted answer
    pred_letter = _extract_answer_letter(response)
    flag = pred_letter == grounded_output

    data_source = doc.get("data_source", "unknown")
    entry = {"id": doc["question_id"], "gt_content": grounded_output, "pred": response, "sub_task": doc["relation"], "is_correct": flag, "data_source": data_source}

    result = {"embspatial_acc": entry}
    for src in DATA_SOURCES:
        result[f"{src}_accuracy"] = entry

    return result


def embspatial_aggregate_results(results: List[Dict]):
    sub_task_to_eval_samples = defaultdict(list)
    total_samples = len(results)
    total_correct = 0

    for sample in results:
        sub_task = sample["sub_task"]
        is_correct = sample["is_correct"]

        if is_correct:
            total_correct += 1
            sub_task_to_eval_samples[sub_task].append(1)
        else:
            sub_task_to_eval_samples[sub_task].append(0)

    accuracy = total_correct / total_samples if total_samples > 0 else 0
    sub_task_accuracies = {sub_task: sum(scores) / len(scores) for sub_task, scores in sub_task_to_eval_samples.items()}

    eval_logger.info("%-40s", "EmbSpatial Per-Sub-Task Accuracy")
    eval_logger.info("-" * 40)

    for sub_task, acc in sub_task_accuracies.items():
        eval_logger.info("%-20s: %.4f", sub_task, acc)

    eval_logger.info("=" * 40)
    return accuracy


def _aggregate_by_source(results, target_source: str) -> float:
    """Aggregate accuracy for a specific data source."""
    scores = [1 if r["is_correct"] else 0 for r in results if r.get("data_source") == target_source]
    return sum(scores) / len(scores) if scores else 0.0


def embspatial_aggregate_ai2thor_accuracy(results):
    return _aggregate_by_source(results, "ai2thor")


def embspatial_aggregate_mp3d_accuracy(results):
    return _aggregate_by_source(results, "mp3d")


def embspatial_aggregate_scannet_accuracy(results):
    return _aggregate_by_source(results, "scannet")
