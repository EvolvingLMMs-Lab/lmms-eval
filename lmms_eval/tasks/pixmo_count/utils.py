import re

# The whole number, so that "2.5" is not read as 2 or "1,200" as 1.
_NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def pixmo_count_doc_to_visual(doc):
    return [doc["image"].convert("RGB")]


def pixmo_count_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    question = doc["question"].replace("<image>", "").strip()
    pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", "") if lmms_eval_specific_kwargs else ""
    post_prompt = lmms_eval_specific_kwargs.get("post_prompt", "") if lmms_eval_specific_kwargs else ""
    return f"{pre_prompt}{question}{post_prompt}"


def pixmo_count_process_results(doc, results):
    pred = results[0].strip()
    ground_truth = doc["answer"].strip()

    match = re.search(r"\d+", ground_truth)
    if match:
        ground_truth = match.group()

    match = _NUMBER.search(pred)
    if match and ground_truth.isdigit():
        score = float(float(match.group().replace(",", "")) == int(ground_truth))
    else:
        score = float(pred == ground_truth)
    return {"acc": score, "exact_match": score}
