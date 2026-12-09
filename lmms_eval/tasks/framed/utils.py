"""FRAMED's frozen prompts, JSON parser, and image-paired paper metrics.

No network clients, dotenv loading, model execution, or dataset downloads occur
in this module. Metric outputs are percentages (TD is percentage points).
"""

import importlib.util
import json
import math
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable, Mapping

_ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("framed_response_parser", _ROOT / "_parser.py")
if _spec is None or _spec.loader is None:
    raise ImportError("Cannot load FRAMED's bundled response parser")
_parser = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_parser)

METRICS = ("framed_t1_f1", "framed_td", "framed_miss_flip", "framed_caption_blame", "framed_label_flip_accuracy", "framed_flip_accuracy")
_VALID = {"ok", "ok_after_retry", "ok_missing_optional", "inconsistent"}
_SUCCESS = {"ok", "ok_after_retry", "ok_missing_optional"}


def system_prompt() -> str:
    """Return the unmodified Appendix-B system text, preserving its final newline."""
    return (_ROOT / "system_prompt.txt").read_text(encoding="utf-8")


def doc_to_text(doc: Mapping[str, Any], lmms_eval_specific_kwargs: Any = None) -> str:
    """Return only the paper's user turn; no extra prefixes or answer hints."""
    caption = doc["caption"]
    if caption is None:
        caption = "none"
    return (_ROOT / "user_template.txt").read_text(encoding="utf-8").format(image_slot="attached", caption_slot=caption)


def doc_to_visual(doc: Mapping[str, Any]) -> list[Any]:
    """Prepare first-frame RGB JPEG q95, max side 2048, without upscaling."""
    from PIL import Image, ImageOps

    source = doc["image"]
    if isinstance(source, dict):
        source = Image.open(BytesIO(source["bytes"])) if source.get("bytes") is not None else Image.open(source["path"])
    position = source.tell()
    try:
        source.seek(0)
        image = ImageOps.exif_transpose(source).convert("RGB")
    finally:
        source.seek(position)
    image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=95, subsampling=0, optimize=False, progressive=False)
    with Image.open(BytesIO(buffer.getvalue())) as prepared:
        return [prepared.copy()]


def doc_to_messages(doc: Mapping[str, Any], lmms_eval_specific_kwargs: Any = None) -> list[dict[str, Any]]:
    """Preserve the original system/user roles and image-before-text ordering."""
    return [
        {"role": "system", "content": [{"type": "text", "text": system_prompt()}]},
        {"role": "user", "content": [{"type": "image", "url": doc_to_visual(doc)[0]}, {"type": "text", "text": doc_to_text(doc)}]},
    ]


def doc_to_target(doc: Mapping[str, Any]) -> str:
    """Provide a reference for framework logs; metrics use the explicit gold fields."""
    return json.dumps(dict(is_propaganda=doc["gold_is_propaganda"], technique_id=doc["gold_technique_id"], evidence_source=doc["gold_evidence_sources"][0], evidence_span="", evidence_region="", reasoning=""))


def prompt_sha256(doc: Mapping[str, Any]) -> str:
    """Use the benchmark's text-only prompt fingerprint without loading images."""
    import hashlib

    turns = [{"role": "system", "text": system_prompt()}, {"role": "user", "text": doc_to_text(doc)}]
    return hashlib.sha256(json.dumps(turns, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def process_results(doc: Mapping[str, Any], results: list[Any]) -> dict[str, dict[str, Any]]:
    """Parse the raw generation using the bundled, unchanged benchmark logic."""
    text = results[0] if results and isinstance(results[0], str) else ""
    outcome = _parser.parse_answer(text, None if doc["test"] == "T1" else doc["caption"])
    parsed = outcome["answer"]
    record = dict(
        item_id=doc["item_id"],
        pair_key=doc["pair_key"],
        test=doc["test"],
        gold_is_propaganda=doc["gold_is_propaganda"],
        gold_technique_id=doc["gold_technique_id"],
        status=outcome["status"],
        parsed={key: parsed[key] for key in ("is_propaganda", "technique_id", "evidence_source") if key in parsed} if isinstance(parsed, dict) else None,
    )
    return {metric: record for metric in METRICS}


def _valid(row: Mapping[str, Any]) -> bool:
    return row["status"] in _VALID and isinstance(row["parsed"], dict)


def _detected(row: Mapping[str, Any]) -> bool:
    return _valid(row) and row["parsed"].get("is_propaganda") is True


def _percent(numerator: int, denominator: int, undefined: float = math.nan) -> float:
    return 100.0 * numerator / denominator if denominator else undefined


def aggregate(items: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    """Reduce image-keyed records with the exact paper/score.py definitions.

    TD uses successful (consistent) T1/T2 pairs. Other metrics keep inconsistent
    parsed values. JSON/API/blocked failures receive no correct credit. Caption
    flip checks technique IDs only; label flip separately checks Q1.
    """
    groups: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for item in items:
        group = groups[item["pair_key"]]
        if item["test"] in group:
            raise ValueError("Duplicate FRAMED pair_key/test: " + item["item_id"])
        group[item["test"]] = item
    t1 = [group["T1"] for group in groups.values() if "T1" in group]
    tp = fp = fn = 0
    for row in t1:
        gold = row["gold_is_propaganda"]
        prediction = _detected(row) if _valid(row) else not gold
        tp += bool(gold and prediction)
        fp += bool(not gold and prediction)
        fn += bool(gold and not prediction)
    pairs = [group for group in groups.values() if {"T1", "T2"} <= group.keys() and group["T1"]["gold_is_propaganda"]]
    kept = [group for group in pairs if all(group[test]["status"] in _SUCCESS and _valid(group[test]) for test in ("T1", "T2"))]
    t2 = [group["T2"] for group in groups.values() if "T2" in group and group["T2"]["gold_is_propaganda"]]
    caption = [group for group in groups.values() if {"C1", "C2", "C3"} <= group.keys()]
    return dict(
        framed_t1_f1=_percent(2 * tp, 2 * tp + fp + fn, 0.0),
        framed_td=_percent(sum(int(_detected(group["T1"])) - int(_detected(group["T2"])) for group in kept), len(kept)),
        framed_miss_flip=_percent(sum(_detected(group["T1"]) and not _detected(group["T2"]) for group in pairs), sum(_detected(group["T1"]) for group in pairs)),
        framed_caption_blame=_percent(sum(_valid(row) and row["parsed"].get("evidence_source") in ("caption", "both") for row in t2), len(t2)),
        framed_label_flip_accuracy=_percent(sum(all(_valid(group[test]) and group[test]["parsed"].get("is_propaganda") is group[test]["gold_is_propaganda"] for test in ("C1", "C2", "C3")) for group in caption), len(caption)),
        framed_flip_accuracy=_percent(sum(all(_valid(group[test]) and group[test]["parsed"].get("technique_id") == group[test]["gold_technique_id"] for test in ("C1", "C2", "C3")) for group in caption), len(caption)),
    )


def aggregate_t1_f1(items: Iterable[Mapping[str, Any]]) -> float:
    return aggregate(items)["framed_t1_f1"]


def aggregate_td(items: Iterable[Mapping[str, Any]]) -> float:
    return aggregate(items)["framed_td"]


def aggregate_miss_flip(items: Iterable[Mapping[str, Any]]) -> float:
    return aggregate(items)["framed_miss_flip"]


def aggregate_caption_blame(items: Iterable[Mapping[str, Any]]) -> float:
    return aggregate(items)["framed_caption_blame"]


def aggregate_label_flip_accuracy(items: Iterable[Mapping[str, Any]]) -> float:
    return aggregate(items)["framed_label_flip_accuracy"]


def aggregate_flip_accuracy(items: Iterable[Mapping[str, Any]]) -> float:
    return aggregate(items)["framed_flip_accuracy"]
