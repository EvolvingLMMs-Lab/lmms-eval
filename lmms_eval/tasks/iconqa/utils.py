from typing import Any

from lmms_eval.tasks._task_utils.mcq_extract import extract_final_mcq_answer

_IMAGE_OPTION_LABELS = ("The first image.", "The second image.")


def options_to_str(options_prompt):
    option_prompt_str = ""
    for i, option in enumerate(options_prompt):
        option_choice = chr(ord("A") + i)
        option_prompt_str += f"{option_choice}. {option}\n"

    option_prompt_str = option_prompt_str.rstrip("\n")
    return option_prompt_str


def doc_to_visual(doc):
    image_list = []
    if "query_image" in doc:
        image_list.append(doc["query_image"].convert("RGB"))
    for i in range(5):
        image_key = f"choice_image_{i}"
        if image_key in doc and doc[image_key] is not None:
            image_list.append(doc[image_key].convert("RGB"))
    assert len(image_list) < 6, "Maximum 5 images allowed for ICON-QA"
    return image_list


def doc_to_text(doc, lmms_eval_specific_kwargs):
    question = doc["question"]
    ques_type = doc["ques_type"]
    options_prompt = []

    if ques_type == "choose_img":
        options_str = options_to_str(_IMAGE_OPTION_LABELS)
        full_prompt = f"{lmms_eval_specific_kwargs['pre_prompt']}{lmms_eval_specific_kwargs['statement']}{lmms_eval_specific_kwargs['options_statement'].format(question=question, options=options_str)}"

    elif ques_type == "choose_txt":
        choices = doc["choices"].split(",")
        for i, choice in enumerate(choices):
            options_prompt.append(f"{choice}")

        options_str = options_to_str(options_prompt)
        full_prompt = f"{lmms_eval_specific_kwargs['pre_prompt']}{lmms_eval_specific_kwargs['statement']}{lmms_eval_specific_kwargs['options_statement'].format(question=question, options=options_str)}"

    elif ques_type == "fill_in_blank":
        full_prompt = f"{lmms_eval_specific_kwargs['pre_prompt']}{lmms_eval_specific_kwargs['statement']}{lmms_eval_specific_kwargs['freeform_statement'].format(question=question)}"

    return full_prompt


def _normalize_answer(answer: str) -> str:
    # Case, spacing and a final period do not change an IconQA answer ("7." is "7").
    return " ".join(answer.casefold().split()).rstrip(" .")


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, float]:
    """Exact match of the selected option or the fill-in answer, as in the official IconQA accuracy."""
    prediction = results[0]
    answer = doc["answer"]
    ques_type = doc["ques_type"]
    selected = _normalize_answer(prediction)
    if ques_type in ("choose_img", "choose_txt"):
        choices = [_normalize_answer(choice) for choice in doc["choices"].split(",")]
        if ques_type == "choose_img":
            choices = choices[: len(_IMAGE_OPTION_LABELS)]
            labels = {_normalize_answer(label): filename for label, filename in zip(_IMAGE_OPTION_LABELS, choices)}
            selected = labels.get(selected, selected)
        if selected not in choices:
            letters = [chr(ord("A") + index) for index in range(len(choices))]
            letter = extract_final_mcq_answer(prediction, letters)
            if letter:
                selected = choices[letters.index(letter)]
        if selected not in choices:
            # A reply that names no offered option is wrong, even if it spells an unshipped gold image.
            return {"exact_match": 0.0}
    return {"exact_match": float(selected == _normalize_answer(answer))}
