"""Task utilities and deterministic integer grading for AIME 2026 (MathArena/aime_2026)."""

import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

AIME26_DATASET_PATH = "MathArena/aime_2026"
AIME26_DATASET_REVISION = "d61f486805306e6e6b5913504c07763a99e1b112"

# Matches the official MathArena instruction for AIME 2026
# (eth-sri/matharena: configs/competitions/aime/aime_2026.yaml).
DEFAULT_PRE_PROMPT = "Put your final answer within \\boxed{}.\nThe answer is an integer between 0 and 999 inclusive."

_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_THINK_END_RE = re.compile(r"</think>", re.IGNORECASE)
_ANSWER_PHRASE_RE = re.compile(
    r"(?i)(?:\*{1,2}|_{1,2})?\b(?:final\s+answer|the\s+answer|answer)\b(?:\*{1,2}|_{1,2})?"
    r"\s*(?:(?:\*{1,2}|_{1,2})?\s*(?:\bis\b(?:\s*:)?|[:=])\s*(?:\*{1,2}|_{1,2})?)"
    r"(?:\r?\n\s*)?([^\r\n]+)"
)
_STRICT_ASCII_INT_RE = re.compile(r"\+?([0-9]+)(?:\.0+)?")
_FORBIDDEN_EQUATION_RE = re.compile(r"(?:!=|<=|>=|\\neq\b|\\ne\b|\\le\b|\\leq\b|\\ge\b|\\geq\b|\\approx\b|\\equiv\b|\\sim\b|\\pm\b)")

_LATEX_BRACED_WRAPPERS = (
    "\\boxed",
    "\\fbox",
    "\\textbf",
    "\\textrm",
    "\\textsf",
    "\\texttt",
    "\\text",
    "\\mathrm",
    "\\mathbf",
    "\\mathit",
    "\\mathsf",
    "\\mathtt",
    "\\mathnormal",
    "\\boldsymbol",
    "\\bm",
    "\\underline",
    "\\overline",
    "\\mbox",
    "\\hbox",
    "\\operatorname",
)

_LEADING_LATEX_PREFIX_RE = re.compile(r"^(?:\\(?:displaystyle|textstyle|scriptstyle|scriptscriptstyle|qquad|quad)(?![A-Za-z])|\\[,;:! ]|~|\s)+")
_TRAILING_LATEX_SUFFIX_RE = re.compile(r"(?:\\(?:qquad|quad)(?![A-Za-z])|\\[,;:! ]|~|\s)+$")
_PROSE_LHS_RE = re.compile(r"(?<!\\)\b(?:(?i:if|is|we|so|or|no|to|in|of|at|by|on|as|be|do|and|not|let|for)|(?=[A-Za-z]{3,}\b)[A-Za-z]*[a-z]{2,}[A-Za-z]*)\b")


def normalize_gold_answer(answer: Any) -> str:
    """Return the canonical base-10 integer string for an AIME gold answer (e.g. '042' -> '42')."""
    if isinstance(answer, bool):
        raise ValueError(f"Expected integer or numeric string for AIME answer, got bool: {answer!r}")
    if isinstance(answer, int):
        return str(answer)
    raw = str(answer).strip()
    if re.fullmatch(r"[0-9]+", raw):
        return str(int(raw))
    return raw


def aime26_doc_to_text(doc: dict, lmms_eval_specific_kwargs: Optional[dict] = None) -> str:
    """Format an AIME 2026 problem with the MathArena instruction prompt."""
    problem = str(doc["problem"]).strip()
    if lmms_eval_specific_kwargs is None:
        pre_prompt = DEFAULT_PRE_PROMPT
        post_prompt = ""
    else:
        pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", DEFAULT_PRE_PROMPT)
        post_prompt = lmms_eval_specific_kwargs.get("post_prompt", "")

    parts = [part.strip() for part in (pre_prompt, problem, post_prompt) if part and part.strip()]
    return "\n\n".join(parts)


def aime26_doc_to_messages(doc: dict, lmms_eval_specific_kwargs: Optional[dict] = None) -> List[dict]:
    """Build chat-protocol user messages for both multimodal and text chat backends."""
    text = aime26_doc_to_text(doc, lmms_eval_specific_kwargs)
    return [{"role": "user", "content": [{"type": "text", "text": text}]}]


def aime26_doc_to_target(doc: dict) -> str:
    """Return the canonical integer string target for an AIME 2026 problem."""
    return normalize_gold_answer(doc["answer"])


def _find_matching_brace(text: str, open_idx: int) -> Optional[int]:
    """Find the index of the '}' matching text[open_idx] == '{', skipping escaped braces."""
    if open_idx >= len(text) or text[open_idx] != "{":
        return None
    depth = 0
    i = open_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n and text[i + 1] in "{}":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def extract_last_boxed(text: str) -> Optional[str]:
    """Extract the inner content of the last balanced \\boxed{...}, \\fbox{...}, or \\boxed <token>."""
    if not text:
        return None

    matches: List[str] = []
    n = len(text)
    i = 0
    while i < n:
        cmd_len = 0
        if text.startswith("\\boxed", i):
            cmd_len = 6
        elif text.startswith("\\fbox", i):
            cmd_len = 5

        if cmd_len:
            after_cmd = i + cmd_len
            if after_cmd < n and text[after_cmd].isalpha():
                i += 1
                continue

            j = after_cmd
            while j < n and text[j] in " \t":
                j += 1

            if j < n and text[j] == "{":
                close_idx = _find_matching_brace(text, j)
                if close_idx is not None:
                    matches.append(text[j + 1 : close_idx])
                    i = close_idx + 1
                else:
                    i = after_cmd
                continue

            if j > after_cmd and j < n and text[j] not in "\r\n$":
                k = j
                while k < n and text[k] not in " \t\r\n$.,;!?)]}":
                    k += 1
                if k > j:
                    matches.append(text[j:k])
                    i = k
                    continue

        i += 1

    return matches[-1] if matches else None


def _unwrap_formatting(text: str) -> str:
    """Iteratively strip outer math delimiters, markdown emphasis, and LaTeX formatting wrappers."""
    s = text.strip()
    for _ in range(16):
        prev = s
        s = _LEADING_LATEX_PREFIX_RE.sub("", s)
        s = _TRAILING_LATEX_SUFFIX_RE.sub("", s)
        s = s.strip()

        # Strip a single trailing sentence period (e.g. "$42$." or "42."), but not ellipses ("42..").
        if s.endswith(".") and not s.endswith(".."):
            s = s[:-1].strip()

        # Unwrap matching math delimiters covering the full string.
        if len(s) >= 4 and s.startswith("$$") and s.endswith("$$") and "$$" not in s[2:-2]:
            s = s[2:-2].strip()
        elif len(s) >= 2 and s.startswith("$") and s.endswith("$") and "$" not in s[1:-1]:
            s = s[1:-1].strip()
        elif len(s) >= 4 and s.startswith("\\[") and s.endswith("\\]"):
            s = s[2:-2].strip()
        elif len(s) >= 4 and s.startswith("\\(") and s.endswith("\\)"):
            s = s[2:-2].strip()

        # Unwrap matching markdown emphasis / code ticks covering the full string.
        for delim in ("**", "__", "`", "*"):
            dlen = len(delim)
            if len(s) >= 2 * dlen and s.startswith(delim) and s.endswith(delim) and delim not in s[dlen:-dlen]:
                s = s[dlen:-dlen].strip()
                break

        # Unwrap a single outer LaTeX styling or box command covering the full string.
        for cmd in _LATEX_BRACED_WRAPPERS:
            if s.startswith(cmd):
                after = len(cmd)
                if after < len(s) and s[after].isalpha():
                    continue
                j = after
                while j < len(s) and s[j] in " \t":
                    j += 1
                if j < len(s) and s[j] == "{" and _find_matching_brace(s, j) == len(s) - 1:
                    s = s[j + 1 : -1].strip()
                    break

        # Unwrap redundant outer braces `{...}` covering the full string.
        if s.startswith("{") and _find_matching_brace(s, 0) == len(s) - 1:
            s = s[1:-1].strip()

        if s == prev:
            break
    return s


def normalize_aime_integer(raw: Optional[str], *, allow_equation: bool = True) -> Optional[str]:
    """Normalize a candidate AIME answer to a canonical ASCII integer string, or return None."""
    if not isinstance(raw, str):
        return None
    cleaned = _unwrap_formatting(raw)
    if not cleaned:
        return None

    match = _STRICT_ASCII_INT_RE.fullmatch(cleaned)
    if match:
        return str(int(match.group(1)))

    if allow_equation and "=" in cleaned:
        if _FORBIDDEN_EQUATION_RE.search(cleaned):
            return None
        lhs, rhs = cleaned.rsplit("=", 1)
        lhs_clean = lhs.strip()
        if not lhs_clean or any(sep in lhs_clean for sep in (",", ";", ":")) or _PROSE_LHS_RE.search(lhs_clean):
            return None
        return normalize_aime_integer(rhs, allow_equation=False)

    return None


def _strip_reasoning_prefix(response: str) -> str:
    """Restrict extraction to the final response section after role or </think> delimiters."""
    text = response
    if "<|im_start|>answer\n" in text:
        text = text.rsplit("<|im_start|>answer\n", 1)[-1]
    elif "<|im_start|>" in text:
        tail = text.rsplit("<|im_start|>", 1)[-1]
        if "\n" in tail:
            text = tail.split("\n", 1)[1]

    think_matches = list(_THINK_END_RE.finditer(text))
    if think_matches:
        text = text[think_matches[-1].end() :]

    return text


def _extract_from_segment(text: str) -> Optional[str]:
    """Extract a canonical integer answer from a final response segment."""
    boxed = extract_last_boxed(text)
    if boxed is not None:
        return normalize_aime_integer(boxed, allow_equation=True)

    phrase_matches = list(_ANSWER_PHRASE_RE.finditer(text))
    if phrase_matches:
        return normalize_aime_integer(phrase_matches[-1].group(1), allow_equation=True)

    return normalize_aime_integer(text, allow_equation=False)


def extract_aime26_answer(response: Any) -> Optional[str]:
    """Deterministically extract a canonical integer answer from a model reply, or None."""
    if response is None:
        return None
    text = response if isinstance(response, str) else str(response)
    if not text.strip():
        return None

    active = _strip_reasoning_prefix(text)
    if not active.strip():
        return None

    answer_tags = [tag for tag in _ANSWER_TAG_RE.findall(active) if tag.strip()]
    if answer_tags:
        return _extract_from_segment(answer_tags[-1])

    return _extract_from_segment(active)


def aime26_process_results(doc: dict, results: Sequence[Any]) -> Dict[str, Any]:
    """Score one or more model generations on an AIME 2026 problem with exact integer match."""
    gt = normalize_gold_answer(doc["answer"])
    extracted_answers: List[str] = []
    exact_matches: List[float] = []

    for raw in results:
        extracted = extract_aime26_answer(raw)
        extracted_answers.append(extracted if extracted is not None else "")
        exact_matches.append(1.0 if (extracted is not None and extracted == gt) else 0.0)

    metrics: Dict[str, Any] = {
        "exact_match": exact_matches[0] if exact_matches else 0.0,
        "extracted_answers": extracted_answers,
        "exact_matches": exact_matches,
    }

    n_res = len(exact_matches)
    if n_res > 1:
        n_res_list = [2**i for i in range(1, n_res.bit_length())]
        for k in n_res_list:
            prefix_matches = exact_matches[:k]
            prefix_answers = extracted_answers[:k]
            metrics[f"cov@{k}"] = 1.0 if any(prefix_matches) else 0.0
            metrics[f"avg@{k}"] = sum(prefix_matches) / k
            most_common_answer = Counter(prefix_answers).most_common(1)[0][0]
            metrics[f"maj@{k}"] = 1.0 if (most_common_answer != "" and most_common_answer == gt) else 0.0

    return metrics
