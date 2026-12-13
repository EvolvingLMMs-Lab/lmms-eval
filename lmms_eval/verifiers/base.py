"""Core abstractions for the verification pipeline.

A *Verifier* answers one question: is the model's prediction correct given
the ground truth?  An *Extractor* cleans/normalizes raw model output before
it reaches the verifier.

Both operate **per-sample** (single prediction string), which distinguishes
them from the batch-level ``Filter`` system in ``lmms_eval.filters``.
"""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class VerifyResult:
    """Outcome of a single verification."""

    score: float  # 0.0–1.0 normalized
    is_correct: bool
    raw_output: str = ""  # judge's raw text (debugging / logging)
    metadata: Dict[str, Any] = field(default_factory=dict)


class Verifier(ABC):
    """Abstract base for all verifiers."""

    @abstractmethod
    def verify(
        self,
        question: str,
        prediction: str,
        ground_truth: str,
        **kwargs: Any,
    ) -> VerifyResult: ...

    def __call__(self, question: str, prediction: str, ground_truth: str, **kwargs: Any) -> VerifyResult:
        return self.verify(question, prediction, ground_truth, **kwargs)


class Extractor(ABC):
    """Abstract base for per-sample text extractors.

    Extractors transform raw model output into a clean prediction string
    *before* it reaches the verifier.
    """

    @abstractmethod
    def extract(self, text: str, **kwargs: Any) -> str: ...

    def __call__(self, text: str, **kwargs: Any) -> str:
        return self.extract(text, **kwargs)


_NEGATIVE_ONLY = re.compile(r"\b(?:incorrect|not[\s_]+attempted)\b", re.IGNORECASE | re.ASCII)
_BINARY_VERDICT = re.compile(
    r"""
    (?<![\w.])(?P<neg>
        (?:not|[a-z]+n't)\s+(?:correct|true|yes|match)
        | wrong
        | false
        | no
        | 0(?:\.0+)?
    )(?!\w|\.\d)
    |
    (?<![\w.])(?P<pos>
        correct(?!\s+answer\b)
        | matches(?=[^.]*\scorrect\s+answer\b)
        | true
        | yes
        | 1(?:\.0+)?
    )(?!\w|\.\d)
    """,
    re.IGNORECASE | re.VERBOSE | re.ASCII,
)


_VERDICT_FIELD = re.compile(r"\b(?:verdict|correct_or_not|judge?ment)\s*:", re.IGNORECASE | re.ASCII)


def _find_verdict(text: str) -> Optional[bool]:
    if _NEGATIVE_ONLY.search(text):
        return False
    match = _BINARY_VERDICT.search(text)
    return bool(match.group("pos")) if match else None


# A line that holds only the verdict, with an optional label: "0", "**Correct**", "Verdict: Correct".
_VERDICT_LINE = re.compile(r"[\W_]*(?:(?!.*answer)[\w ]+:[\W_]*)?(?:(?P<pos>correct|true|yes|1(?:\.0+)?)|wrong|false|no|0(?:\.0+)?)[\W_]*", re.IGNORECASE)


def parse_binary_response(text: str) -> bool:
    """Parse a judge response into True (correct) or False (incorrect).

    Handles common LLM judge formats: CORRECT/INCORRECT, 1/0, Yes/No.
    An explicit field such as ``Verdict: Correct`` wins over words in the explanation,
    and so does a first or last line that is only a verdict
    ('The answer "No" matches.\\n\\nCorrect').
    """
    stripped = text.strip()
    if not stripped:
        return False
    fields = list(_VERDICT_FIELD.finditer(stripped))
    if fields:
        field_line = stripped[fields[-1].end() :].strip().split("\n", 1)[0]
        verdict = _find_verdict(field_line)
        if verdict is not None:
            return verdict
    if _NEGATIVE_ONLY.search(stripped):
        return False
    lines = stripped.splitlines()
    for line in (lines[0], lines[-1]):
        verdict = _VERDICT_LINE.fullmatch(line)
        if verdict:
            return bool(verdict.group("pos"))
    return bool(_find_verdict(stripped))
