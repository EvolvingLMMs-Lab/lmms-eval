import re
from typing import Any

from lmms_eval.tasks._task_utils.mcq_extract import extract_final_mcq_answer


def mathkangaroo_doc_to_visual(doc):
    image = doc.get("image")
    if image is not None and hasattr(image, "convert"):
        return [image.convert("RGB")]
    return []


def mathkangaroo_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    kwargs = lmms_eval_specific_kwargs or {}
    pre_prompt = kwargs.get("pre_prompt", "")
    post_prompt = kwargs.get("post_prompt", "\nAnswer with the option letter (A, B, C, D, or E) only.")
    question = str(doc.get("question", "")).strip()
    return f"{pre_prompt}{question}{post_prompt}"


def _normalize_targets(answer: Any) -> set[str]:
    if answer is None:
        return set()
    return set(re.findall(r"[A-E]", str(answer).upper()))


def _extract_prediction(response: str) -> str:
    if not response:
        return ""

    text = str(response).strip()
    final_answer = extract_final_mcq_answer(text, list("ABCDE"))
    if final_answer:
        return final_answer

    # A reply cut off at the token limit can still state an answer. The letter must
    # be a capital that stands alone: "answer choices" and "answer depends" state none.
    stated = re.findall(r"(?i:(?:answer|option)\s*(?:is|:)|answer)[\s*(]*(?i:option\s+)?([A-E])\b", text)
    if stated:
        return stated[-1]

    for line in reversed(text.splitlines()):
        line = line.strip().upper()
        if not line:
            continue
        line_match = re.fullmatch(r"\(?([A-E])\)?[\.)]?", line)
        if line_match:
            return line_match.group(1)

    # Without a statement, read the letter that ends the reply or the only one it
    # names. The last of several is a guess, and "A cube" starts with an article.
    last = re.search(r"\b([A-E])\W*$", text)
    letters = {last.group(1)} if last else set(re.findall(r"\b([B-E]|A(?! [a-z]))\b", text))
    return letters.pop() if len(letters) == 1 else ""


def mathkangaroo_process_results(doc, results):
    prediction = _extract_prediction(results[0] if results else "")
    targets = _normalize_targets(doc.get("ground_truth"))
    score = 1.0 if prediction and prediction in targets else 0.0
    return {"mathkangaroo_accuracy": score}
