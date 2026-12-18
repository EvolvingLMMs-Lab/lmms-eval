"""PhD: A ChatGPT-Prompted Visual hallucination Evaluation Dataset (CVPR 2025 Highlight).

Yes/no questions on five tasks (object, attribute, positional, counting, sentiment) in four modes: base (the question
alone), sec and icc (a specious or an incorrect context, then an instruction to follow the image, already part of the
question) and ccs (counter-common-sense images). The PhD Index of one mode x task cell is the harmonic mean of the
recall on its yes-questions and on its no-questions, where an answer counts as no unless it is read as yes. As in the
paper, a mode scores the mean over its five cells and the benchmark the mean over all 20.

Paper: https://arxiv.org/abs/2403.11116, data: https://huggingface.co/datasets/AIMClab-RUC/PhD-webdataset
"""

import re

from lmms_eval.tasks._task_utils.yes_no_extract import extract_yes_no_answer

MODES = ("base", "sec", "icc", "ccs")
TASKS = ("object", "attribute", "positional", "counting", "sentiment")


def phd_doc_to_visual(doc):
    return [doc["jpg"].convert("RGB")]


def phd_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    kwargs = lmms_eval_specific_kwargs or {}
    return f"{kwargs.get('pre_prompt', '')}{doc['json']['question']}{kwargs.get('post_prompt', '')}"


def phd_doc_to_target(doc):
    return doc["json"]["answer"]


def _first_word(response):
    # PhD's own rule: an answer counts when its first word is yes or no.
    match = re.match(r"\W*([A-Za-z]+)", response) if isinstance(response, str) else None
    word = match.group(1).lower() if match else ""
    return word if word in ("yes", "no") else ""


def phd_process_results(doc, results):
    pred = extract_yes_no_answer(results[0]) or _first_word(results[0])
    meta = doc["json"]
    record = {"question_id": meta["question_id"], "mode": meta["mode"].removeprefix("phd-"), "task": meta["task"], "answer": meta["answer"], "pred": pred}
    return {"phd_index": record, **{f"phd_index_{mode}": record for mode in MODES}}


def _index(results, modes):
    """Mean PhD Index over the cells of `modes`, in percent. As in the paper's evaluation, an answer counts as no
    unless it is read as yes."""
    scores = []
    for mode in modes:
        for task in TASKS:
            cell = [r for r in results if r["mode"] == mode and r["task"] == task]
            yes = [r["pred"] == "yes" for r in cell if r["answer"] == "yes"]
            no = [r["pred"] != "yes" for r in cell if r["answer"] == "no"]
            if not yes or not no:
                continue
            r_yes, r_no = sum(yes) / len(yes), sum(no) / len(no)
            scores.append(0.0 if r_yes + r_no == 0 else 200 * r_yes * r_no / (r_yes + r_no))
    return sum(scores) / len(scores) if scores else 0.0


def phd_aggregate_index(results):
    return _index(results, MODES)


def phd_aggregate_index_base(results):
    return _index(results, ("base",))


def phd_aggregate_index_sec(results):
    return _index(results, ("sec",))


def phd_aggregate_index_icc(results):
    return _index(results, ("icc",))


def phd_aggregate_index_ccs(results):
    return _index(results, ("ccs",))
