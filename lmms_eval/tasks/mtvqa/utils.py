import ast
from collections import defaultdict

import datasets
from loguru import logger as eval_logger
from PIL import Image

MTVQA_PROMPT_SUFFIX = "\nAnswer the question using a word or phrase in the language of the question."


def _parse_qa_pairs(value):
    if isinstance(value, list):
        parsed_pairs = value
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            return []
        try:
            parsed_value = ast.literal_eval(raw)
        except (SyntaxError, ValueError) as exc:
            eval_logger.warning("Failed to parse MTVQA qa_pairs: {}", exc)
            return []
        parsed_pairs = parsed_value if isinstance(parsed_value, list) else []
    else:
        return []

    normalized_pairs = []
    for pair in parsed_pairs:
        if not isinstance(pair, dict):
            continue
        question = str(pair.get("question", "")).strip()
        answer = str(pair.get("answer", "")).strip()
        if question and answer:
            normalized_pairs.append({"question": question, "answer": answer})
    return normalized_pairs


_FLAT_COLUMNS = ("question_id", "id", "category", "question", "answer", "image")


def _flatten_qa_pairs(batch, indices):
    flattened = {column: [] for column in _FLAT_COLUMNS}
    row_count = len(indices)
    ids = batch.get("id", [None] * row_count)
    langs = batch.get("lang", [None] * row_count)
    images = batch.get("image", [None] * row_count)
    for row, idx in enumerate(indices):
        sample_id = str(ids[row] or "").strip() or f"mtvqa_{idx}"
        category = str(langs[row] or "").strip() or "unknown"
        for qa_idx, qa in enumerate(_parse_qa_pairs(batch["qa_pairs"][row])):
            flattened["question_id"].append(f"{sample_id}_{qa_idx}")
            flattened["id"].append(sample_id)
            flattened["category"].append(category)
            flattened["question"].append(qa["question"])
            flattened["answer"].append(qa["answer"])
            flattened["image"].append(images[row])
    return flattened


def mtvqa_process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    # One doc per QA pair, each with its image. Building them in one
    # Dataset.from_list put every copy of the image in a single Arrow array,
    # which overflows (ArrowInvalid: offset overflow) on the 6,778 pairs of the
    # test split. Dataset.map writes the rows in batches instead, and the
    # images keep their stored bytes rather than being decoded and re-encoded.
    if "image" in dataset.column_names:
        dataset = dataset.cast_column("image", datasets.Image(decode=False))
    flattened = dataset.map(
        _flatten_qa_pairs,
        batched=True,
        batch_size=64,
        with_indices=True,
        remove_columns=dataset.column_names,
    )

    if len(flattened) == 0:
        eval_logger.warning("[mtvqa] No samples found after flattening qa_pairs.")
        return flattened

    eval_logger.info("[mtvqa] Loaded {} QA pairs from {} images.", len(flattened), len(dataset))
    return flattened


def _to_rgb_image(image_value):
    if isinstance(image_value, Image.Image):
        return image_value.convert("RGB")
    if isinstance(image_value, dict):
        if image_value.get("bytes") is not None:
            from io import BytesIO

            return Image.open(BytesIO(image_value["bytes"])).convert("RGB")
        if image_value.get("path"):
            return Image.open(image_value["path"]).convert("RGB")
    raise TypeError(f"Unsupported MTVQA image payload type: {type(image_value)}")


def mtvqa_doc_to_visual(doc):
    image_value = doc.get("image")
    if image_value is None:
        sample_id = str(doc.get("id", "")).strip()
        raise KeyError(f"Missing MTVQA image payload for sample id: {sample_id}")
    return [_to_rgb_image(image_value)]


def mtvqa_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    if lmms_eval_specific_kwargs is None:
        lmms_eval_specific_kwargs = {}

    pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", "")
    post_prompt = lmms_eval_specific_kwargs.get("post_prompt", MTVQA_PROMPT_SUFFIX)
    question = str(doc["question"]).strip()
    return f"{pre_prompt}{question}{post_prompt}"


def mtvqa_process_results(doc, results):
    prediction = str(results[0]) if results else ""
    pred = prediction.strip().lower().replace(".", "")
    answer = str(doc["answer"]).strip().lower().replace(".", "")
    score = 1.0 if answer in pred else 0.0

    return {
        "mtvqa_score": {
            "category": doc["category"],
            "score": score,
        }
    }


def mtvqa_aggregate_results(results):
    """Mean of the per-language accuracies, as the official MTVQA ``acc.py``
    reports its average (``np.mean`` over the languages). Languages have
    different numbers of QA pairs, so pooling every pair would weight the
    larger languages more."""
    category_scores = defaultdict(list)

    for result in results:
        category = str(result.get("category", "Unknown"))
        score = float(result.get("score", 0.0))
        category_scores[category].append(score)

    category_accuracies = {}
    for category in sorted(category_scores.keys()):
        scores = category_scores[category]
        if not scores:
            continue
        category_accuracies[category] = sum(scores) / len(scores)
        eval_logger.info("MTVQA {}: {:.2f}", category, category_accuracies[category] * 100)

    if not category_accuracies:
        return 0.0
    average = sum(category_accuracies.values()) / len(category_accuracies)
    eval_logger.info("MTVQA Average: {:.2f}", average * 100)
    return average * 100
