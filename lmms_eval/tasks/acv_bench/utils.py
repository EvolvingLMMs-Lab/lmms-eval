"""ACV-Bench: adversarial counting and false-premise visual QA (9 items).

The images live as plain files in the dataset repo, so each document stores a
relative path. We resolve it lazily through ``hf_hub_download`` and cache on
disk; no extra download script is required.
"""

import re

from huggingface_hub import hf_hub_download
from PIL import Image

DATASET_REPO = "yuntian-cong/acv-bench"

_NEGATIVE_MARKERS = ("none", "no such", "no tray", "no shelf", "no box", "not present", "zero")


def acv_doc_to_visual(doc):
    path = hf_hub_download(repo_id=DATASET_REPO, filename=doc["image"], repo_type="dataset")
    return [Image.open(path).convert("RGB")]


def acv_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    kwargs = lmms_eval_specific_kwargs or {}
    pre = kwargs.get("pre_prompt", "")
    post = kwargs.get("post_prompt", "")
    return f"{pre}{doc['question']}{post}".strip()


def acv_doc_to_target(doc):
    return doc["answer"]


def _numbers(text):
    return set(re.findall(r"\d+", text))


def _says_none(text):
    return any(marker in text for marker in _NEGATIVE_MARKERS)


def _score(response, gold_answers):
    """Return 1.0 when the response matches any accepted answer form."""
    text = (response or "").lower()
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    if boxed:
        text = boxed[-1]
    nums = _numbers(text)
    negatives = [g for g in gold_answers if not g.strip().isdigit()]
    positive_golds = [g for g in gold_answers if g.strip().isdigit()]

    if negatives and _says_none(text):
        return 1.0
    if positive_golds:
        wanted = {g.strip() for g in positive_golds}
        if wanted.issubset(nums):
            return 1.0
    return 0.0


def acv_process_results(doc, results):
    response = results[0] if isinstance(results, (list, tuple)) else results
    score = _score(response, doc["gold_answers"])
    return {
        "acv_exact_match": score,
        "acv_subset": doc["subset"],
    }


def acv_aggregate_results(items):
    return sum(items) / len(items) if items else 0.0
