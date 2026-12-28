# VideoMME Number Option Setting Utils
# Change option labels from A.B.C.D to 1.2.3.4

import re

import datasets

from lmms_eval.tasks._task_utils.mcq_extract import extract_final_mcq_answer, extract_mcq_answer
from lmms_eval.tasks.videomme.utils import videomme_aggregate_results, videomme_process_results  # noqa: F401

LETTER_TO_NUMBER = {"A": "1", "B": "2", "C": "3", "D": "4"}
NUMBER_TO_PLACEHOLDER = {"1": "Q", "2": "V", "3": "X", "4": "Z"}
PLACEHOLDER_TO_NUMBER = {letter: number for number, letter in NUMBER_TO_PLACEHOLDER.items()}


def videomme_process_docs_number_option(dataset: datasets.Dataset) -> datasets.Dataset:
    """
    Change option labels from A.B.C.D to 1.2.3.4.
    Example: Original A. Apple, B. Banana, answer B
    After processing: 1. Apple, 2. Banana, answer 2
    """
    numbers = ["1", "2", "3", "4"]

    def convert_to_number_options(example):
        options = example["options"]
        answer = example["answer"]

        # Extract option contents (remove "X. " prefix)
        contents = []
        for opt in options:
            if ". " in opt:
                contents.append(opt.split(". ", 1)[1])
            else:
                contents.append(opt)

        # Rebuild options with numbers
        new_options = [f"{numbers[i]}. {contents[i]}" for i in range(len(contents))]

        # Convert answer from letter to number
        new_answer = LETTER_TO_NUMBER.get(answer.upper(), answer)

        return {"options": new_options, "answer": new_answer}

    return dataset.map(convert_to_number_options)


def videomme_doc_to_text_number(doc, lmms_eval_specific_kwargs=None):
    """Build question text with number options."""
    if lmms_eval_specific_kwargs is None:
        lmms_eval_specific_kwargs = {}

    pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", "")
    post_prompt = lmms_eval_specific_kwargs.get("post_prompt", "")

    question = doc["question"]
    options = doc["options"]
    options_text = "\n".join(options)

    full_prompt = f"{pre_prompt}{question}\n{options_text}{post_prompt}"
    return full_prompt


def extract_number_answer(response):
    """Return the option number that a response states as its answer, or an empty string.

    The shared extractors read letters. Each option number is written as a letter that is not an option
    label of the base task, so a reply that answers with "B" does not count as option 2.
    """
    text = re.sub(r"(?<![\w.,])[1-4](?![\w%]|[.,]\d)", lambda match: NUMBER_TO_PLACEHOLDER[match.group()], response)
    choices = list(PLACEHOLDER_TO_NUMBER)
    answer = extract_final_mcq_answer(text, choices) or extract_mcq_answer(text, choices)
    return PLACEHOLDER_TO_NUMBER.get(answer, "")


def videomme_process_results_number(doc, results):
    """Process results for number option format. The answer was already converted to a number."""
    data_dict = videomme_process_results(doc, results)["videomme_perception_score"]
    pred_ans = extract_number_answer(results[0])
    data_dict.update(pred_answer=pred_ans, score=1.0 if pred_ans == doc["answer"] else 0.0)
    return {"videomme_perception_score": data_dict}
