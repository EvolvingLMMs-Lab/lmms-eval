from lmms_eval.api.metrics import anls
from lmms_eval.tasks._task_utils.mcq_extract import extract_final_mcq_answer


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
    return image_list


def doc_to_text(doc, lmms_eval_specific_kwargs):
    question = doc["question"]
    ques_type = doc["ques_type"]
    if ques_type in ("choose_img", "choose_txt"):
        choices = doc["choices"].split(",")
        if ques_type == "choose_img":
            ordinals = ("first", "second", "third", "fourth", "fifth")
            choices = [f"The {ordinal} image." for ordinal in ordinals[: len(choices)]]

        options_str = options_to_str(choices)
        full_prompt = f"{lmms_eval_specific_kwargs['pre_prompt']}{lmms_eval_specific_kwargs['statement']}{lmms_eval_specific_kwargs['options_statement'].format(question=question, options=options_str)}"

    elif ques_type == "fill_in_blank":
        full_prompt = f"{lmms_eval_specific_kwargs['pre_prompt']}{lmms_eval_specific_kwargs['statement']}{lmms_eval_specific_kwargs['freeform_statement'].format(question=question)}"

    return full_prompt


def process_results(doc, results):
    prediction = results[0]
    answer = doc["answer"]
    if doc["ques_type"] in ("choose_img", "choose_txt"):
        choices = doc["choices"].split(",")
        letters = [chr(ord("A") + index) for index in range(len(choices))]
        letter = extract_final_mcq_answer(prediction, letters)
        if letter:
            prediction = choices[letters.index(letter)]
        if letter or doc["ques_type"] == "choose_img":
            # Edit distance would give different image filenames a high score.
            return {"anls": float(prediction.strip().casefold() == answer.strip().casefold())}

    return anls(references=[answer], predictions=[prediction])
