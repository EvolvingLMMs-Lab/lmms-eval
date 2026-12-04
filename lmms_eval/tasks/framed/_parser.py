"""Extraction, schema validation and prompt consistency; no JSON-mode dependence."""

import json
import re

FIELDS = ("is_propaganda", "technique_id", "evidence_source", "evidence_span", "evidence_region", "reasoning")
REQUIRED = FIELDS[:3]
OPTIONAL = FIELDS[3:]
SOURCES = {"none", "caption", "image", "image_text", "both"}


def strip_thinking(text):
    text = re.sub(r"<think\b[^>]*>.*?</think\s*>", "", text, flags=re.I | re.S)
    return re.sub(r"<think\b[^>]*>.*$", "", text, flags=re.I | re.S)


def extract_object(text):
    text = strip_thinking(text)
    # Remove standalone fence lines only; an inline fence may share a line with
    # the object, which balanced extraction safely isolates without deleting it.
    text = re.sub(r"^[ \t]*```(?:json)?[ \t]*(?:\r?\n|$)", "", text, flags=re.M | re.I)
    start = text.find("{")
    if start < 0:
        raise ValueError("No JSON object")
    depth = 0
    quoted = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if quoted:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                quoted = False
        elif ch == '"':
            quoted = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    raise ValueError("Unbalanced JSON object")


def inspect_answer(answer, caption=None):
    if not isinstance(answer, dict):
        return answer, ["Answer is not an object"], [], [], []
    schema = []
    consistency = []
    warnings = []
    missing = [k for k in OPTIONAL if not isinstance(answer.get(k), str)]
    normalized = {k: answer[k] for k in REQUIRED if k in answer}
    normalized.update({k: answer[k] if isinstance(answer.get(k), str) else "" for k in OPTIONAL})
    absent = [k for k in REQUIRED if k not in answer]
    if absent:
        schema.append("Missing required fields: " + ",".join(absent))
    if "is_propaganda" in answer and type(answer["is_propaganda"]) is not bool:
        schema.append("is_propaganda must be bool")
    if "technique_id" in answer and (type(answer["technique_id"]) is not int or not 0 <= answer["technique_id"] <= 14):
        schema.append("technique_id must be int 0..14")
    if "evidence_source" in answer and (not isinstance(answer["evidence_source"], str) or answer["evidence_source"] not in SOURCES):
        schema.append("Invalid evidence_source")
    if schema:
        return normalized, schema, [], missing, []
    prop = normalized["is_propaganda"]
    tid = normalized["technique_id"]
    src = normalized["evidence_source"]
    span = normalized["evidence_span"]
    region = normalized["evidence_region"]
    if not normalized["reasoning"].strip():
        warnings.append("reasoning is empty")
    if not prop:
        if tid != 0 or src != "none":
            consistency.append("Non-propaganda requires technique 0 and evidence none")
        if span or region:
            warnings.append("Non-propaganda expects empty evidence_span and evidence_region")
    else:
        if not 1 <= tid <= 14 or src == "none":
            consistency.append("Propaganda requires technique 1..14 and non-none evidence")
        if src in ["caption", "image_text", "both"] and not span.strip():
            warnings.append("Text evidence requires evidence_span")
        if src == "image" and span:
            warnings.append("Image-only evidence expects empty evidence_span")
        if src in ["image", "image_text", "both"] and not region.strip():
            warnings.append("Image evidence requires evidence_region")
        if src not in ["image", "image_text", "both"] and region:
            warnings.append("Evidence region only permitted for image evidence")
        if src == "caption" and caption is not None and span and span not in caption:
            warnings.append("evidence_span is not copied exactly from caption")
    return normalized, schema, consistency, missing, warnings


def validate(answer, caption=None, strict_optional=False):
    _, schema, consistency, missing, warnings = inspect_answer(answer, caption)
    if strict_optional:
        schema = schema + [k + " must be a present string" for k in missing]
        consistency = consistency + warnings
    return schema, consistency


def parse_answer(text, caption=None):
    try:
        obj = json.loads(extract_object(text))
    except (ValueError, TypeError) as exc:
        return {"status": "invalid_json", "answer": None, "errors": [str(exc)], "missing_optional": [], "optional_warnings": []}
    answer, schema, consistency, missing, warnings = inspect_answer(obj, caption)
    status = "invalid_json" if schema else "inconsistent" if consistency else "ok_missing_optional" if missing else "ok"
    return {"status": status, "answer": answer, "errors": schema or consistency, "missing_optional": missing, "optional_warnings": warnings}
