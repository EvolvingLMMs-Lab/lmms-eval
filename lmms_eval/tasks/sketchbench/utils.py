"""SketchBench: reading the loads and dimensions off a drawing of a simply supported beam.

Every item asks for two numbers, the reaction at support B in kN and the largest bending moment in kN*m. The
reply has to end with "ANSWER: <R_B>, <M_max>". Both numbers must be within 2 % of the exact solution.

The answer format, the parser and the tolerance are ported from https://github.com/tunassahin/engineering-ai-evals
(MIT). Dataset: https://huggingface.co/datasets/tunassahin/sketchbench
"""

import math
import re
from typing import List, Optional

KINDS = ("crowded", "almost", "baselines", "missing", "original", "perturbed", "distractor")
REL_TOL = 0.02

FORMAT = "\n\nShow your working briefly, then end with one final line of the form\nANSWER: <reaction at B in kN>, <maximum bending moment in kN*m>"

_NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_MORE = r"\s*(?:…|\.{3})?"  # "25.333…" is a number that goes on
_ANSWER = re.compile(
    rf"ANSWER\s*:\s*\**\s*({_NUM}){_MORE}\s*(?:kN)?\s*[,;]\s*({_NUM}){_MORE}\s*(?:kN\s*[*·⋅.-]?\s*m)?[\s.*$]*$",
    re.IGNORECASE | re.MULTILINE,
)


def sketchbench_doc_to_visual(doc: dict) -> list:
    """The drawing as an RGB image."""
    return [doc["image"].convert("RGB")]


def sketchbench_no_visual(doc: dict) -> list:
    """No image: the control task describes the same beam in words."""
    return []


def sketchbench_doc_to_text(doc: dict, lmms_eval_specific_kwargs: Optional[dict] = None) -> str:
    """The question about the drawing, as the published results were run."""
    return _prompt(doc["prompt"], lmms_eval_specific_kwargs)


def sketchbench_doc_to_text_in_words(doc: dict, lmms_eval_specific_kwargs: Optional[dict] = None) -> str:
    """The same beam as a list of loads and distances."""
    return _prompt(doc["prompt_in_words"], lmms_eval_specific_kwargs)


def _prompt(question: str, kwargs: Optional[dict]) -> str:
    kwargs = kwargs or {}
    return f"{kwargs.get('pre_prompt', '')}{question}{FORMAT}{kwargs.get('post_prompt', '')}"


def sketchbench_doc_to_target(doc: dict) -> str:
    return f"{doc['reaction_b_kn']:g}, {doc['max_moment_knm']:g}"


def parse_answer(reply: str) -> Optional[List[float]]:
    """The two numbers on the last ANSWER line, or None if the line is missing or says anything else."""
    text = reply.replace("\u2212", "-")
    starts = [m.start() for m in re.finditer(r"ANSWER\s*:", text, re.IGNORECASE)]
    found = _ANSWER.match(text, starts[-1]) if starts else None
    return [float(x) for x in found.groups()] if found else None


def sketchbench_process_results(doc: dict, results: list) -> dict:
    """1 if both numbers are right, else 0, and the same again under the item's kind."""
    got = parse_answer(results[0] if results else "")
    want = (doc["reaction_b_kn"], doc["max_moment_knm"])
    right = float(got is not None and all(math.isclose(g, w, rel_tol=REL_TOL, abs_tol=1e-9) for g, w in zip(got, want)))
    out = {"accuracy": right, "answered": float(got is not None)}
    if doc["kind"] in KINDS:
        out[f"accuracy_{doc['kind']}"] = right
    return out
