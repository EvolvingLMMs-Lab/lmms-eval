"""DimBench-RFQ: reading machining drawings for quotation.

Each item is one generated drawing and one question whose answer is JSON inside <answer></answer>. Answers get
partial credit: per field for the title block, envelope and turned profile, records matched one to one for the
hole table, and multiset F1 for the copied dimension and callout strings. Every extra predicted field counts
against the answer.

The scoring below is ported unchanged from scoring.py in https://github.com/Deepesh1024/DimBench-RL (MIT), so
scores match the published baselines. Dataset: https://huggingface.co/datasets/deep1024/dimbench-rfq
"""

import json
import re
from collections import Counter
from typing import Any, Optional

KINDS = ("read_title", "read_dims", "read_callouts", "extract_holes", "extract_envelope", "extract_profile")

_ANS = re.compile(r"<answer>(.*?)</answer>", re.I | re.S)
_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def dimbench_rfq_doc_to_visual(doc: dict) -> list:
    """The drawing as an RGB image."""
    return [doc["image"].convert("RGB")]


def dimbench_rfq_doc_to_text(doc: dict, lmms_eval_specific_kwargs: Optional[dict] = None) -> str:
    """The question exactly as the baselines were run, which already asks for JSON inside <answer></answer>."""
    kw = lmms_eval_specific_kwargs or {}
    return f"{kw.get('pre_prompt', '')}{doc['question']}{kw.get('post_prompt', '')}"


def dimbench_rfq_process_results(doc: dict, results: list) -> dict:
    """Partial-credit score, exact match, and the score again under the item's task kind."""
    pred = results[0] if results else ""
    s = score(pred, doc["answer"], doc["scorer"])
    out = {"score": s, "exact": float(s >= 0.999)}
    if doc["kind"] in KINDS:
        out[doc["kind"]] = s
    return out


def parse_json(text: str) -> Any:
    """The JSON inside the last <answer></answer>, or None. Tolerates ```json fences and text around the JSON."""
    m = _ANS.findall(text or "")
    if not m:
        return None
    s = re.sub(r"^```(?:json)?|```$", "", m[-1].strip(), flags=re.I).strip()
    try:
        return json.loads(s)
    except ValueError:
        for o, c in (("[", "]"), ("{", "}")):
            a, b = s.find(o), s.rfind(c)
            if 0 <= a < b:
                try:
                    return json.loads(s[a : b + 1])
                except ValueError:
                    pass
    return None


def norm(s: Any) -> str:
    """Printed strings compare after case folding and removing spaces, with common spellings unified."""
    s = str(s).upper()
    for a, b in (
        ("⌀", "Ø"),
        ("∅", "Ø"),
        ("Φ", "Ø"),
        ("φ", "Ø"),
        ("⌵", ""),
        ("⌴", ""),
        ("↧", ""),
        ("▼", ""),
        ("▽", ""),
        ("⊥", ""),
        ("▷", ""),
        ("⏷", ""),
        ("DIA", "Ø"),
        ("×", "X"),
        ("+/-", "±"),
        ("+-", "±"),
        ("Μ", "µ"),
        ("THROUGH", "THRU"),
        ("−", "-"),
        ("–", "-"),
        (",", "."),
    ):
        s = s.replace(a, b)
    return re.sub(r"\s+", "", s)


_WRAP = [
    (re.compile(p), r)
    for p, r in (
        (r"^(SURFACEROUGHNESS|GENERALTOLERANCES?|TOLERANCES?PER|PER)", ""),
        (r"(UNLESS(OTHERWISE)?STATED|UNLESS(OTHERWISE)?SPECIFIED)\.?$", ""),
        (r"^(RA\d+(\.\d+)?)(µM|UM)$", r"\1"),
        (r"^(M\d+(\.\d+)?)X\.(\d)", r"\1X0.\3"),
        (r"^(M\d+(\.\d+)?(X\d+(\.\d+)?)?)-\d[GH]$", r"\1"),
    )
]


def canon(s: Any) -> str:
    """norm() plus the wording a single field value may carry on the sheet. Not used for the string lists."""
    s = norm(s)
    for p, r in _WRAP:
        s = p.sub(r, s)
    return s


def _is_null(p: Any) -> bool:
    return p is None or (isinstance(p, str) and p.strip().lower() in ("", "null", "n/a", "-", "none", "—"))


def match(p: Any, g: Any) -> bool:
    if g is None:
        return _is_null(p)
    if isinstance(g, bool) or isinstance(p, bool):
        return p == g
    if isinstance(g, (int, float)):
        if isinstance(p, (int, float)):
            v = float(p)
        else:
            m = _NUM.findall(str(p)) if p is not None else []
            if len(m) != 1:
                return False
            v = float(m[0])
        return abs(v - g) < 0.0051
    return p is not None and not isinstance(p, (dict, list)) and canon(p) == canon(g)


def flatten(o: Any, pre: str = "") -> dict:
    if isinstance(o, dict) and o:
        out = {}
        for k, v in o.items():
            out.update(flatten(v, f"{pre}{str(k).strip().lower()}."))
        return out
    if isinstance(o, list) and o:
        out = {}
        for i, v in enumerate(o):
            out.update(flatten(v, f"{pre}{i}."))
        return out
    return {pre[:-1]: (None if o in ({}, []) else o)}


def score_fields(pred: Any, gt: Any) -> float:
    """Fraction of answer-key leaves matched; every extra predicted leaf counts against."""
    if not isinstance(pred, (dict, list)):
        return 0.0
    g, p = flatten(gt), flatten(pred)
    hits = sum(match(p.get(k), v) for k, v in g.items())
    extra = sum(1 for k, v in p.items() if k not in g and not _is_null(v))
    return hits / (len(g) + extra)


def score_records(pred: Any, gt: Any) -> float:
    """Records matched one to one (greedy on field score); missing and extra records score 0.
    Entries that are not objects never match but still count as extra records."""
    if not isinstance(pred, list):
        return 0.0
    if not gt and not pred:
        return 1.0
    n_pred = len(pred)
    pred = [x for x in pred if isinstance(x, dict)]
    pairs = sorted(((score_fields(p, g), i, j) for i, g in enumerate(gt) for j, p in enumerate(pred)), reverse=True)
    used_g, used_p, total = set(), set(), 0.0
    for sc, i, j in pairs:
        if i not in used_g and j not in used_p:
            used_g.add(i), used_p.add(j)
            total += sc
    return total / max(len(gt), n_pred)


def score_multiset(pred: Any, gt: Any) -> float:
    """F1 between the printed strings, counting repeats."""
    if not isinstance(pred, list):
        return 0.0
    if not gt and not pred:
        return 1.0
    a, b = Counter(norm(x) for x in pred if not isinstance(x, (dict, list))), Counter(norm(x) for x in gt)
    common = sum((a & b).values())
    return 2 * common / (sum(a.values()) + sum(b.values())) if a or b else 0.0


def score_envelope(pred: Any, gt: Any) -> float:
    """Stock envelope with length and width in either order."""
    if not isinstance(gt, dict) or "width" not in gt:
        return score_fields(pred, gt)
    return max(score_fields(pred, gt), score_fields(pred, dict(gt, length=gt["width"], width=gt["length"])))


SCORERS = {"fields": score_fields, "records": score_records, "multiset": score_multiset, "envelope": score_envelope}


def score(text: str, answer: Any, scorer: str) -> float:
    """Score in [0, 1] for one model reply against its answer key."""
    pred = parse_json(text)
    if pred is None:
        return 0.0
    gt = json.loads(answer) if isinstance(answer, str) else answer
    return SCORERS[scorer](pred, gt)
