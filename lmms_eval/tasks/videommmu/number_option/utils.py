# VideoMMMU Number Option Setting Utils
import re

import datasets

from lmms_eval.tasks._task_utils.mcq_extract import (
    extract_final_mcq_answer,
    extract_mcq_answer,
)
from lmms_eval.tasks.videommmu.utils import (  # noqa: F401
    option_texts,
    parse_options,
    videommmu_aggregate_results,
    videommmu_doc_to_answer,
    videommmu_doc_to_text_adaptation,
    videommmu_doc_to_text_perception_comprehension,
    videommmu_doc_to_visual,
    videommmu_process_results,
)

# Option n is read as the n-th of these letters. A and I are left out because they are also English words.
OPTION_LETTERS = "BCDEFGHJKLMNOPQRSTUVWXYZ"


def videommmu_process_docs_number_option(dataset: datasets.Dataset) -> datasets.Dataset:
    """Change option labels from A.B.C.D to 1.2.3.4 for MCQ questions."""

    def convert_to_number_options(example):
        if example["question_type"] != "multiple-choice":
            return example
        # The labels are added in the prompt.
        return {"options": option_texts(example["options"]), "answer": str(ord(example["answer"]) - ord("A") + 1)}

    return dataset.map(convert_to_number_options)


def _number_labels(doc, prompt):
    if doc["question_type"] != "multiple-choice":
        return prompt
    numbered = "\n".join(f"{i}. {option}" for i, option in enumerate(doc["options"], 1))
    return prompt.replace(parse_options(doc["options"]), numbered, 1)


def videommmu_doc_to_text_adaptation_number(doc, lmms_eval_specific_kwargs=None):
    return _number_labels(doc, videommmu_doc_to_text_adaptation(doc, lmms_eval_specific_kwargs))


def videommmu_doc_to_text_perception_comprehension_number(doc, lmms_eval_specific_kwargs=None):
    return _number_labels(doc, videommmu_doc_to_text_perception_comprehension(doc, lmms_eval_specific_kwargs))


def extract_number_answer(response, options):
    """Return the option number that a response states as its answer, or an empty string.

    The shared extractors read letters, so each option number is written as a letter first. Letters that the
    response itself uses alone are masked before that: a reply that answers with "B" does not name an option.
    """
    letters = OPTION_LETTERS[: len(options)]

    def to_letter(match):
        number = int(match.group())
        return letters[number - 1] if 1 <= number <= len(options) else match.group()

    # "6. 4, 4" names option 6 and repeats its text, which may hold other numbers.
    text = response
    for number, option in enumerate(options, 1):
        text = re.sub(rf"(?<![\w.,]){number}([.):]) *{re.escape(option)}(?!\w)", rf"{number}\1", text)
    # Several numbered lines that repeat no option are the steps of an explanation.
    steps = re.compile(r"^([ \t*_#>]*)\d+(?=[.)][ \t]*\S)", re.MULTILINE)
    if len(steps.findall(text)) > 1:
        text = steps.sub(r"\1#", text)
    text = re.sub(r"(?<![^\W\d_])[A-Za-z](?![^\W\d_])", "#", text)
    text = re.sub(r"(?<![\w.,$-])[1-9]\d?(?![\w%]|[.,]\d)", to_letter, text)
    answer = extract_final_mcq_answer(text, list(letters)) or extract_mcq_answer(text, list(letters))
    return str(letters.index(answer) + 1) if answer else ""


def videommmu_process_results_number(doc, results):
    """Process results for number option format. The answer was already converted to a number."""
    data_dict = videommmu_process_results(doc, results)
    if doc["question_type"] == "multiple-choice":
        data_dict["mmmu_acc"]["parsed_pred"] = extract_number_answer(results[0], doc["options"]) or "No Answer Found."
    return data_dict
