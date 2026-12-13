import re
from collections import defaultdict
from typing import Any, Dict, List, Optional

from loguru import logger as eval_logger

from lmms_eval.tasks._task_utils.mcq_extract import extract_final_mcq_answer

# Fallback for replies the shared reader abstains on. The option letter must
# stand alone: the first letter of a word ("Based", "Far", "Closer") is not a label.
# Only "A" is also an article, so a later letter may be followed by a word ("B left").
_LEADING_LABEL = re.compile(r"^\(?([A-F])(?:\s*[.):\]]|\s*[,;\u2013\u2014]|\s+-|(?<=[B-Z])\s|\s*$)")


def _extract_answer_letter(text: str) -> str:
    """
    Extract the answer choice letter from a string.

    Examples:
    'A) answer2' -> 'A'
    '(B) answer' -> 'B'
    'C' -> 'C'
    '(C)' -> 'C'
    'A.' -> 'A'
    'B - the door is closer' -> 'B'
    'Based on the image, C' -> ''
    'Far from the camera.' -> ''

    Return an empty string if no letter is found.
    """
    final_answer = extract_final_mcq_answer(text, list("ABCDEF"))
    if final_answer:
        return final_answer

    match = _LEADING_LABEL.match(text.strip())
    if match:
        return match.group(1)
    return ""


def cv_bench_doc_to_text(doc: dict[str, Any], lmms_eval_specific_kwargs: Optional[dict[str, Any]] = None) -> str:
    if lmms_eval_specific_kwargs is None:
        lmms_eval_specific_kwargs = {}

    num_choices = len(doc["choices"])
    choice_letters = ", ".join([chr(65 + i) for i in range(num_choices)])
    prompt = lmms_eval_specific_kwargs.get("pre_prompt", "").format(choice_letters) + "\n" + doc["prompt"]
    return prompt


def cv_bench_doc_to_visual(doc: dict) -> list:
    return [doc["image"].convert("RGB")]


def cv_bench_process_results(doc: Dict, result: List[str]) -> Dict[str, Dict]:
    key_name = "cv_bench_acc"
    # extract grounded answer
    grounded_output = doc["answer"].strip("()")
    response = result[0]

    # extract predicted answer
    pred_letter = _extract_answer_letter(response)
    flag = pred_letter == grounded_output

    cv_bench_submission = {"id": doc["idx"], "gt_content": grounded_output, "pred_parsed": pred_letter, "pred": response, "type": doc["type"], "task": doc["task"], "source": doc["source"], "is_correct": flag}
    return {key_name: cv_bench_submission}


def cv_bench_aggregate_results(results: List[Dict]) -> float:
    """Return CV-Bench accuracy as the dataset card defines it.

    The card scores 1/2 * ((acc_ADE20K + acc_COCO) / 2 + acc_Omni3D): 2D accuracy is the
    mean of the two 2D sources and 3D accuracy is Omni3D's. Only sources present in
    ``results`` are averaged, so the 2D and 3D configs and ``--limit`` runs get the
    matching 2D, 3D or partial score.
    """
    source_samples = defaultdict(list)
    for elem in results:
        source_samples[elem["source"]].append(elem["is_correct"])
    source_accuracies = {source: sum(scores) / len(scores) for source, scores in source_samples.items()}

    type_accuracies = []
    sources_2d = [source for source in ("ADE20K", "COCO") if source in source_accuracies]
    accuracies_2d = [source_accuracies[source] for source in sources_2d]
    if len(sources_2d) == 1:
        eval_logger.warning("CV-Bench results hold only the {} 2D source, so the 2D accuracy is not the mean of ADE20K and COCO (a --limit run may not match the dataset card).", sources_2d[0])
    if accuracies_2d:
        type_accuracies.append(sum(accuracies_2d) / len(accuracies_2d))
    if "Omni3D" in source_accuracies:
        type_accuracies.append(source_accuracies["Omni3D"])

    return sum(type_accuracies) / len(type_accuracies) if type_accuracies else 0
