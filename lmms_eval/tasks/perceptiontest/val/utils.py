import math
import os
import re
import sys

from loguru import logger as eval_logger

from lmms_eval.tasks._task_utils.default_template_yaml import load_default_template_yaml
from lmms_eval.tasks._task_utils.mcq_extract import extract_final_mcq_answer

config = load_default_template_yaml(__file__)

# We will unzip all the zip files
# To HF HOME cache dir
# And load it here
HF_HOME = os.getenv("HF_HOME", "~/.cache/huggingface")
cache_dir = config["dataset_kwargs"]["cache_dir"]
cache_dir = os.path.join(HF_HOME, cache_dir)
cache_dir = os.path.join(cache_dir, "videos")


# Pass in video path here
# Can only work correctly with video llm
def perceptiontest_val_doc_to_visual(doc):
    video_path = doc["video_name"] + ".mp4"
    video_path = os.path.join(cache_dir, video_path)
    if os.path.exists(video_path):
        video_path = video_path
    elif os.path.exists(video_path.replace("mp4", "MP4")):
        video_path = video_path.replace("mp4", "MP4")
    else:
        sys.exit(f"video path:{video_path} does not exist, please check")
    return [video_path]


# This is the place where you format your question
def perceptiontest_val_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    if lmms_eval_specific_kwargs is None:
        lmms_eval_specific_kwargs = {}
    pre_prompt = ""
    post_prompt = ""
    if "pre_prompt" in lmms_eval_specific_kwargs:
        pre_prompt = lmms_eval_specific_kwargs["pre_prompt"]
    if "post_prompt" in lmms_eval_specific_kwargs:
        post_prompt = lmms_eval_specific_kwargs["post_prompt"]

    question = doc["question"]
    if "options" in doc:
        index = 0
        for op in doc["options"]:
            if index == 0:
                question += "\n" + "A. " + op
            elif index == 1:
                question += "\n" + "B. " + op
            else:
                question += "\n" + "C. " + op
            index += 1
        post_prompt = "\nAnswer with the option's letter from the given choices directly."

    return f"{pre_prompt}{question}{post_prompt}"


def perceptiontest_val_doc_to_answer(doc):
    return doc["answer_id"]


# Process result for mc_ppl
def perceptiontest_val_process_results_mc_ppl(doc, result):
    """Score one question by the option with the lowest loss.

    `result` holds one (loss, is_greedy) pair per option, in option order. A sample with a missing or
    non-finite option loss has no valid comparison, so it gets pred_id -1 and counts as wrong.
    """
    # Initialize minimum value and index
    min_value = float("inf")
    min_index = -1

    # A prediction needs one finite loss per option; otherwise score the sample as wrong
    non_finite = sum(1 for value, _ in result if not math.isfinite(value))
    if len(result) != len(doc["options"]) or non_finite:
        eval_logger.warning(f"perceptiontest_val_mcppl {doc['video_name']} question_id={doc['question_id']}: {len(result)} option results for {len(doc['options'])} options, {non_finite} non-finite losses; scoring as wrong")
    else:
        # Iterate through the results to find the index of the lowest value
        for i, (value, _) in enumerate(result):
            if value < min_value:
                min_value = value
                min_index = i

    # answer_id is a string ("0".."2") in lmms-eval/PerceptionTest_Val
    correct = 1 if min_index == int(doc["answer_id"]) else 0

    # Return the result with the index of the lowest value
    return {
        "accuracy": {
            "video_name": doc["video_name"],
            "question": doc["question"],
            "question_id": doc["question_id"],
            "pred_id": min_index,
            "answer_id": doc["answer_id"],
            "area": doc["area"],
            "reasoning": doc["reasoning"],
            "tag": doc["tag"],
            "correct": correct,
        }
    }


# Process result for generation
def perceptiontest_val_process_results_mc(doc, result):
    pred = result[0].strip()  # raw text prediction

    # Read the stated final answer, else use regex to match A, B, C, or D
    final_answer = extract_final_mcq_answer(pred, list("ABCD"))
    match = re.search(r"\b([A-D])\b", final_answer or pred)

    if match:
        pred = match.group(1)  # Extract the matched letter
        pred = pred.upper()
    else:
        pred = ""  # Set to empty string if no match found

    # Map the prediction to an index
    pred_to_index = {"A": 0, "B": 1, "C": 2, "D": 3}
    index = pred_to_index.get(pred, -1)  # Default to -1 if the prediction is not found

    correct = 1 if index == int(doc["answer_id"]) else 0

    return {
        "accuracy": {
            "video_name": doc["video_name"],
            "question": doc["question"],
            "pred_id": index,
            "answer_id": doc["answer_id"],
            "correct": correct,
        }
    }


def perceptiontest_val_aggregate_accuracy(results, args):
    yes_count = 0

    # results is a list of dict
    for answer_dict in results:
        if answer_dict["correct"] == 1:
            yes_count = yes_count + 1

    accuracy = yes_count / len(results)

    return accuracy


def perceptiontest_val_doc_to_choice(doc):
    return [op for op in doc["options"]]
