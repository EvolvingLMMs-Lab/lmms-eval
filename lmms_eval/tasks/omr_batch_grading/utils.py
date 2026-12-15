"""One composite image per example. Only the prompt and pixels go to the model."""

import hashlib
import json
from pathlib import Path

from PIL import Image


def doc_to_text(doc, lmms_eval_specific_kwargs=None):
    return doc["prompt"]


def doc_to_visual(doc):
    with Image.open(Path(__file__).parent / "fixtures" / doc["image"]) as image:
        return [image.convert("RGB")]


def doc_to_messages(doc, lmms_eval_specific_kwargs=None):
    content = [{"type": "text", "text": doc_to_text(doc)}, {"type": "image", "url": doc_to_visual(doc)[0]}]
    return [{"role": "user", "content": content}]


def doc_to_target(doc):
    return json.dumps(doc["record_hashes"])


def record_hash(candidate, record):
    # Bind the ID to its entire record, preserving array order and JSON types.
    encoded = json.dumps([candidate, record], sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate key in prediction")
    return obj


def process_results(doc, results):
    expected = set(doc["record_hashes"])
    failure = {"batch_exact": 0.0, "candidate_exact": 0.0}
    if not results or not isinstance(results[0], str):
        return failure
    try:
        prediction = json.loads(results[0], object_pairs_hook=_unique_keys)
        if not isinstance(prediction, dict):
            return failure
        records = {record_hash(candidate, record) for candidate, record in prediction.items()}
    except (ValueError, RecursionError):
        return failure
    return {"batch_exact": float(records == expected), "candidate_exact": len(records & expected) / len(expected)}
