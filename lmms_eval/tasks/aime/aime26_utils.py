"""Task utilities and deterministic integer grading for AIME 2026 (MathArena/aime_2026)."""

import numbers
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

AIME26_DATASET_PATH = "MathArena/aime_2026"
AIME26_DATASET_REVISION = "d61f486805306e6e6b5913504c07763a99e1b112"
# Matches MathArena's official AIME 2026 instruction (eth-sri/matharena).
DEFAULT_PRE_PROMPT = "Put your final answer within \\boxed{}.\nThe answer is an integer between 0 and 999 inclusive."

_REASONING_BLOCK_RE = re.compile(r"(?is)<(think|thinking|thought|reasoning)\s*>.*?</\1\s*>")
_REASONING_CLOSE_RE = re.compile(r"(?i)</(?:think|thinking|thought|reasoning)\s*>")
_REASONING_OPEN_RE = re.compile(r"(?is)<(?:think|thinking|thought|reasoning)\s*>.*$")
_ANSWER_TAG_RE = re.compile(r"(?is)<answer>(.*?)</answer>")

_BOXED_CMD_RE = re.compile(r"\\(?:boxed|fbox)(?![A-Za-z])([ \t]*)")
_UNBRACED_STOP_RE = re.compile(r"[\r\n$]|\\[)\]]|\\(?:boxed|fbox)(?![A-Za-z])")
_ANSWER_PHRASE_RE = re.compile(r"(?i)\b(?:the\s+final\s+answer|final\s+answer|the\s+answer|answer)\b[*_]*[ \t]*(?:\bis\b[*_]*[ \t]*:?|[:=])[*_]*[ \t]*(?:\r?\n[ \t]*)*([^\r\n]+)")

_LATEX_WRAPPER_RE = re.compile(r"^\\(?:boxed|fbox|text|textbf|textrm|mathrm|mathbf|mathit|boldsymbol|bm|underline|mbox)\s*\{")
_LATEX_SPACE_RE = re.compile(r"^(?:\\(?:displaystyle|textstyle|quad|qquad)(?![A-Za-z])|\\[,;:! ]|~|\s)+|(?:\\(?:quad|qquad)(?![A-Za-z])|\\[,;:! ]|~|\s)+$")
_STRICT_INT_RE = re.compile(r"\+?([0-9]+)(?:\.0+)?")
_INEQUALITY_RE = re.compile(r"[!<>]=|\\(?:neq|ne|leq|le|geq|ge|approx|equiv|sim|pm)\b")
_SIMPLE_LHS_RE = re.compile(r"(?:\\[A-Za-z]+|[A-Za-z0-9_^{}()\[\]|,+\-*/\s])+")
_PROSE_WORD_RE = re.compile(r"(?<![\\A-Za-z])(?:(?i:if|is|we|so|or|no|to|in|of|at|by|on|as|be|do)(?![A-Za-z])|(?=[A-Za-z]{3,})[A-Za-z]*[a-z]{2,})")
_OUTER_DELIMS = (("$$", "$$"), ("$", "$"), ("\\[", "\\]"), ("\\(", "\\)"), ("**", "**"), ("__", "__"), ("`", "`"), ("*", "*"))


def normalize_gold_answer(answer: Any) -> str:
    """Return the canonical base-10 integer string for an AIME gold answer in 0..999."""
    if isinstance(answer, numbers.Integral) and not isinstance(answer, bool):
        value = int(answer)
    elif isinstance(answer, str) and re.fullmatch(r"[0-9]+", answer.strip()):
        value = int(answer.strip())
    else:
        raise ValueError(f"Expected AIME integer answer in 0..999, got {answer!r}")
    if not (0 <= value <= 999):
        raise ValueError(f"AIME gold answer out of valid range 0..999: {value}")
    return str(value)


def aime26_doc_to_visual(doc: dict) -> List[Any]:
    """AIME 2026 is text-only; return an empty visual list for simple multimodal backends."""
    return []


def aime26_doc_to_text(doc: dict, lmms_eval_specific_kwargs: Optional[dict] = None) -> str:
    """Format an AIME 2026 problem with the MathArena instruction prompt."""
    kwargs = lmms_eval_specific_kwargs or {}
    parts = (kwargs.get("pre_prompt", DEFAULT_PRE_PROMPT), str(doc["problem"]), kwargs.get("post_prompt", ""))
    return "\n\n".join(part.strip() for part in parts if part and part.strip())


def aime26_doc_to_messages(doc: dict, lmms_eval_specific_kwargs: Optional[dict] = None) -> List[dict]:
    """Build chat-protocol user messages for both multimodal and text chat backends."""
    return [{"role": "user", "content": [{"type": "text", "text": aime26_doc_to_text(doc, lmms_eval_specific_kwargs)}]}]


def aime26_doc_to_target(doc: dict) -> str:
    """Return the canonical integer string target for an AIME 2026 problem."""
    return normalize_gold_answer(doc["answer"])


def _find_matching_brace(text: str, open_idx: int) -> Optional[int]:
    """Return the index of the '}' matching text[open_idx] == '{', or None if unclosed."""
    depth = 0
    for i in range(open_idx, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return None


def _extract_last_boxed(text: str) -> Tuple[bool, Optional[str]]:
    """Return (has_boxed_attempt, last_content) for balanced \\boxed / \\fbox commands."""
    found, last, pos, n = False, None, 0, len(text)
    while (match := _BOXED_CMD_RE.search(text, pos)) is not None:
        j = match.end()
        if j < n and text[j] == "{":
            close_idx = _find_matching_brace(text, j)
            if close_idx is None:
                return True, None
            if content := text[j + 1 : close_idx].strip():
                found, last = True, content
            pos = close_idx + 1
        elif match.group(1) and j < n:
            stop = _UNBRACED_STOP_RE.search(text, j)
            end = stop.start() if stop else n
            content = text[j:end].strip()
            if content and (content[0].isdigit() or content[0] in "+-"):
                found, last = True, content
            pos = end
        else:
            pos = j
    return found, last


def normalize_aime_integer(raw: Optional[str], *, allow_equation: bool = True) -> Optional[str]:
    """Normalize a candidate AIME answer to a canonical ASCII integer in 0..999, or None."""
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    for _ in range(8):
        prev = s
        s = _LATEX_SPACE_RE.sub("", s).strip()
        if s.endswith(".") and not s.endswith(".."):
            s = s[:-1].strip()
        for left, right in _OUTER_DELIMS:
            if len(s) >= len(left) + len(right) and s.startswith(left) and s.endswith(right):
                inner = s[len(left) : len(s) - len(right)]
                if left not in inner and right not in inner:
                    s = inner.strip()
        if (m := _LATEX_WRAPPER_RE.match(s)) and _find_matching_brace(s, m.end() - 1) == len(s) - 1:
            s = s[m.end() : -1].strip()
        elif s.startswith("{") and _find_matching_brace(s, 0) == len(s) - 1:
            s = s[1:-1].strip()
        if s == prev:
            break

    if match := _STRICT_INT_RE.fullmatch(s):
        value = int(match.group(1))
        return str(value) if 0 <= value <= 999 else None
    if allow_equation and s.count("=") == 1 and not _INEQUALITY_RE.search(s):
        lhs, rhs = (part.strip() for part in s.split("=", 1))
        if 0 < len(lhs) <= 64 and _SIMPLE_LHS_RE.fullmatch(lhs) and not _PROSE_WORD_RE.search(lhs):
            return normalize_aime_integer(rhs, allow_equation=False)
    return None


def _strip_reasoning_prefix(response: str) -> str:
    """Remove reasoning blocks/tags so extraction reads only the final response."""
    text = response
    for marker in ("<|im_start|>answer\n", "<|im_start|>assistant\n"):
        if marker in text:
            text = text.rsplit(marker, 1)[-1]
            break
    text = re.sub(r"(?s)<\|im_start\|>(?:think|thought).*?<\|im_end\|>", "", text)
    text = re.sub(r"(?s)<\|im_start\|>(?:think|thought).*$", "", text)
    text = text.replace("<|im_end|>", "")
    text = _REASONING_BLOCK_RE.sub("", text)
    if close_matches := list(_REASONING_CLOSE_RE.finditer(text)):
        text = text[close_matches[-1].end() :]
    return _REASONING_OPEN_RE.sub("", text)


def extract_aime26_answer(response: Any) -> Optional[str]:
    """Deterministically extract a canonical integer answer (0..999) from a model reply, or None."""
    if response is None:
        return None
    active = _strip_reasoning_prefix(response if isinstance(response, str) else str(response))
    if not active.strip():
        return None
    answer_tags = [tag for tag in _ANSWER_TAG_RE.findall(active) if tag.strip()]
    segment = answer_tags[-1] if answer_tags else active

    has_boxed, boxed = _extract_last_boxed(segment)
    if has_boxed:
        return normalize_aime_integer(boxed)
    if phrase_matches := list(_ANSWER_PHRASE_RE.finditer(segment)):
        candidate = phrase_matches[-1].group(1).strip()
        if candidate.endswith(".") and not candidate.endswith(".."):
            candidate = candidate[:-1]
        return normalize_aime_integer(candidate.strip("*_` "))
    return normalize_aime_integer(segment, allow_equation=False)


def _majority_vote_score(answers: Sequence[str], gt: str) -> float:
    """Order-invariant plurality vote over non-empty extracted answers with expected tie credit."""
    counts = Counter(ans for ans in answers if ans)
    if not counts:
        return 0.0
    max_count = max(counts.values())
    top_tied = [ans for ans, count in counts.items() if count == max_count]
    return (1.0 / len(top_tied)) if gt in top_tied else 0.0


def aime26_process_results(doc: dict, results: Sequence[Any]) -> Dict[str, Any]:
    """Score one or more model generations on an AIME 2026 problem with exact integer match."""
    gt = normalize_gold_answer(doc["answer"])
    extracted = [extract_aime26_answer(raw) or "" for raw in results]
    exact_matches = [1.0 if ans == gt else 0.0 for ans in extracted]
    metrics: Dict[str, Any] = {
        "exact_match": exact_matches[0] if exact_matches else 0.0,
        "extracted_answers": extracted,
    }
    if len(exact_matches) > 1:
        metrics["exact_matches"] = exact_matches
        for k in (2**i for i in range(1, len(exact_matches).bit_length())):
            metrics[f"cov@{k}"] = 1.0 if any(exact_matches[:k]) else 0.0
            metrics[f"avg@{k}"] = sum(exact_matches[:k]) / k
            metrics[f"maj@{k}"] = _majority_vote_score(extracted[:k], gt)
    return metrics
