import os
import re

from loguru import logger as eval_logger

from lmms_eval.tasks._task_utils.mcq_extract import extract_final_mcq_answer
from lmms_eval.tasks._task_utils.yes_no_extract import extract_yes_no_answer

dir_name = os.path.dirname(os.path.abspath(__file__))

SUFFIX_FOR_VQA = {"yes_no": "Please answer Yes or No.", "multiple_choice": "Please output the letter corresponding to the correct option."}


def get_scores(scores):
    """
    Calculate various scores based on the given results.

    Args:
        scores (dict or list): A dictionary or list containing results where each result can be:
            - dict: {id: {"q0_i0": 1 or 0, "q0_i1": 1 or 0, "q1_i0": 1 or 0, "q1_i1": 1 or 0}, ...}
            - list: [[q0_i0 (1 or 0), q0_i1 (1 or 0), q1_i0 (1 or 0), q1_i1 (1 or 0)], ...]

    The keys "q0_i0", "q0_i1", "q1_i0", "q1_i1" represent combinations of questions and images:
        - "q0_i0" means question_0 on image_0
        - "q0_i1" means question_0 on image_1
        - "q1_i0" means question_1 on image_0
        - "q1_i1" means question_1 on image_1

    Returns:
        dict: A dictionary containing the calculated scores:
            - 'Acc': Average binary VQA acc
            - 'Q_Acc': Average question acc
            - 'I_Acc': Average image acc
            - 'G_Acc': Average group acc
    """
    Q_Acc = 0.0
    I_Acc = 0.0
    Acc = 0.0
    G_Acc = 0.0

    num_samples = len(scores)

    def calculate_image_score(result):
        image_correct = 0
        if isinstance(result, dict):
            if result["q0_i0"] == 1.0 and result["q1_i0"] == 0.0:
                image_correct += 1
            if result["q1_i1"] == 1.0 and result["q0_i1"] == 0.0:
                image_correct += 1
        elif isinstance(result, list):
            if result[0] == 1.0 and result[2] == 0.0:
                image_correct += 1
            if result[3] == 1.0 and result[1] == 0.0:
                image_correct += 1
        return image_correct

    def calculate_question_score(result):
        text_correct = 0
        if isinstance(result, dict):
            if result["q0_i0"] == 1.0 and result["q0_i1"] == 0.0:
                text_correct += 1
            if result["q1_i1"] == 1.0 and result["q1_i0"] == 0.0:
                text_correct += 1
        else:
            if result[0] == 1.0 and result[1] == 0.0:
                text_correct += 1
            if result[3] == 1.0 and result[2] == 0.0:
                text_correct += 1
        return text_correct

    def calculate_binary_score(result):
        binary_score_correct = 0
        if isinstance(result, dict):
            binary_score_correct += 1 if result["q0_i0"] == 1.0 else 0
            binary_score_correct += 1 if result["q0_i1"] == 0.0 else 0
            binary_score_correct += 1 if result["q1_i0"] == 0.0 else 0
            binary_score_correct += 1 if result["q1_i1"] == 1.0 else 0
        else:
            binary_score_correct += 1 if result[0] == 1.0 else 0
            binary_score_correct += 1 if result[1] == 0.0 else 0
            binary_score_correct += 1 if result[2] == 0.0 else 0
            binary_score_correct += 1 if result[3] == 1.0 else 0

        return binary_score_correct

    def calculate_group_score(result):
        group_correct = 0
        if calculate_question_score(result) == 2 and calculate_image_score(result) == 2:
            group_correct += 1

        return group_correct

    if isinstance(scores, dict):
        for _, result in scores.items():
            Q_Acc += calculate_question_score(result)
            I_Acc += calculate_image_score(result)
            Acc += calculate_binary_score(result)
            G_Acc += calculate_group_score(result)
    else:
        for result in scores:
            Q_Acc += calculate_question_score(result)
            I_Acc += calculate_image_score(result)
            Acc += calculate_binary_score(result)
            G_Acc += calculate_group_score(result)

    results = {"Q_Acc": Q_Acc / float(num_samples * 2), "I_Acc": I_Acc / float(num_samples * 2), "Acc": Acc / float(num_samples * 4), "G_Acc": G_Acc / num_samples}

    return results


def extract_answer(output_string, task_type="yes_no"):
    """
    Extracts the answer from the output string based on the task type.

    Parameters:
    output_string (str): The output string.
    task_type (str): The type of task. Must be either "yes_no" or "multiple_choice".

    Returns:
    int:
        1 if "yes" or "A"
        0 if "no" or "B"
        -1 if no relevant answer is found.
        Raises a ValueError if an unsupported task_type is provided.
    """

    def find_word_position(string, word):
        pattern = r"\b" + re.escape(word) + r"\b"
        match = re.search(pattern, string, re.IGNORECASE)
        if match:
            return match.start()
        return -1

    if task_type not in ["yes_no", "multiple_choice"]:
        raise ValueError("Task type not supported. Must be 'yes_no' or 'multiple_choice'.")

    if task_type == "yes_no":
        stated = extract_yes_no_answer(output_string)
        if stated:
            return 1 if stated == "yes" else 0
        position_yes_and_a = find_word_position(output_string, "yes")
        position_no_and_b = find_word_position(output_string, "no")
    elif task_type == "multiple_choice":
        stated = extract_final_mcq_answer(output_string, ["A", "B"])
        if stated:
            return 1 if stated == "A" else 0
        position_yes_and_a = find_word_position(output_string, "A")
        position_no_and_b = find_word_position(output_string, "B")

    if position_yes_and_a == -1 and position_no_and_b == -1:
        print(f"No answer found in the output string: {output_string}.")
        return -1
    elif position_yes_and_a != -1 and position_no_and_b != -1:
        return 1 if position_yes_and_a < position_no_and_b else 0
    else:
        return 0 if position_yes_and_a == -1 else 1


def naturalbench_doc_to_visual(doc):
    return [doc["Image"].convert("RGB")]


def naturalbench_doc_to_text(doc):
    question = doc["Question"]
    if doc["Question_Type"] == "yes_no":
        question = question + " " + SUFFIX_FOR_VQA["yes_no"]
    elif doc["Question_Type"] == "multiple_choice":
        question = question + " " + SUFFIX_FOR_VQA["multiple_choice"]
    return question


def naturalbench_process_results(doc, results):
    """
    Args:
        doc: a instance of the eval dataset
        results: [pred]
    Returns:
        a dictionary with key: metric name (in this case mme score), value: metric value
    """
    pred = results[0]
    question_type = doc["Question_Type"]
    gt_ans = extract_answer(pred, task_type=question_type)
    return {
        "naturalbench_G_ACC": {"id": doc["Index"], "score": gt_ans},
        "naturalbench_Q_ACC": {"id": doc["Index"], "score": gt_ans},
        "naturalbench_I_ACC": {"id": doc["Index"], "score": gt_ans},
        "naturalbench_ACC": {"id": doc["Index"], "score": gt_ans},
    }


def _aggregate_scores(results: list[dict]) -> dict[str, float]:
    """Reconstruct complete two-question, two-image groups from the dataset indices."""
    if not results:
        raise ValueError("NaturalBench requires at least one complete group of four rows.")

    slots = ("q0_i0", "q0_i1", "q1_i0", "q1_i1")
    groups = {}
    for result in results:
        index = int(result["id"])
        if index < 0:
            raise ValueError(f"Invalid NaturalBench index: {index}")
        group_id, position = divmod(index, 4)
        group = groups.setdefault(group_id, {})
        slot = slots[position]
        if slot in group:
            raise ValueError(f"Duplicate NaturalBench index: {index}")
        group[slot] = result["score"]

    # --limit can stop inside a group; score the complete groups and say which rows were left out.
    incomplete = {group_id: group for group_id, group in groups.items() if len(group) != 4}
    if incomplete:
        eval_logger.warning(f"NaturalBench: skipping {len(incomplete)} incomplete group(s) {sorted(incomplete)} ({sum(map(len, incomplete.values()))} rows); only whole groups of four rows are scored.")
    groups = {group_id: group for group_id, group in groups.items() if group_id not in incomplete}
    if not groups:
        raise ValueError("NaturalBench requires at least one complete group of four rows.")
    return get_scores(groups)


def naturalbench_aggregate_results_G_ACC(results: list[dict]) -> float:
    """Return group accuracy."""
    return _aggregate_scores(results)["G_Acc"]


def naturalbench_aggregate_results_Q_ACC(results: list[dict]) -> float:
    """Return question accuracy."""
    return _aggregate_scores(results)["Q_Acc"]


def naturalbench_aggregate_results_I_ACC(results: list[dict]) -> float:
    """Return image accuracy."""
    return _aggregate_scores(results)["I_Acc"]


def naturalbench_aggregate_results_ACC(results: list[dict]) -> float:
    """Return binary VQA accuracy."""
    return _aggregate_scores(results)["Acc"]
