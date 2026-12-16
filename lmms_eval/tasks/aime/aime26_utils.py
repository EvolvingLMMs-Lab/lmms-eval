"""Task utilities and deterministic integer grading for AIME 2026 (MathArena/aime_2026)."""

import math
import numbers
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

AIME26_DATASET_PATH = "MathArena/aime_2026"
AIME26_DATASET_REVISION = "d61f486805306e6e6b5913504c07763a99e1b112"

# Matches the official MathArena instruction for AIME 2026
# (eth-sri/matharena: configs/competitions/aime/aime_2026.yaml).
DEFAULT_PRE_PROMPT = "Put your final answer within \\boxed{}.\nThe answer is an integer between 0 and 999 inclusive."

_AIME_MIN_ANSWER = 0
_AIME_MAX_ANSWER = 999

_REASONING_TAG_NAMES = ("think", "thinking", "thought", "reasoning")
_REASONING_BLOCK_PATTERNS = tuple(re.compile(rf"(?is)<{tag}\s*>.*?</{tag}\s*>") for tag in _REASONING_TAG_NAMES)
_REASONING_CLOSE_RE = re.compile(r"(?i)</(?:think|thinking|thought|reasoning)\s*>")
_REASONING_UNCLOSED_OPEN_RE = re.compile(r"(?is)<(?:think|thinking|thought|reasoning)\s*>.*$")

_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_ANSWER_PHRASE_RE = re.compile(
    r"(?i)(?:(?P<open_md>\*{1,2}|_{1,2}))?\b(?:the\s+final\s+answer|final\s+answer|the\s+answer|answer)\b"
    r"(?:(?(open_md)(?P<close_before>(?P=open_md))?)\s*(?:\bis\b(?:\s*:)?|[:=])"
    r"(?(open_md)(?(close_before)|(?P<close_after>(?P=open_md))?)))"
    r"[ \t]*(?:\r?\n[ \t]*)*(?P<value>[^\r\n]+)"
)
_UNBRACED_PROSE_RE = re.compile(r"[a-z][a-z \t,.;:!?'-]*")
_UNBRACED_NULL_TOKENS = frozenset({"none", "null", "nan", "inf"})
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
    """Return the canonical base-10 integer string for an AIME gold answer in 0..999."""
    if isinstance(answer, bool) or answer is None:
        raise ValueError(f"Expected AIME integer answer in 0..999, got {answer!r}")

    if isinstance(answer, numbers.Integral):
        value = int(answer)
    elif isinstance(answer, numbers.Real):
        fval = float(answer)
        if not math.isfinite(fval) or not fval.is_integer():
            raise ValueError(f"Expected integral AIME answer, got float: {answer!r}")
        value = int(fval)
    elif isinstance(answer, str):
        raw = answer.strip()
        if not re.fullmatch(r"[0-9]+", raw):
            raise ValueError(f"Expected base-10 integer string for AIME answer, got {answer!r}")
        value = int(raw)
    else:
        raise ValueError(f"Unsupported type for AIME gold answer: {type(answer).__name__} ({answer!r})")

    if not (_AIME_MIN_ANSWER <= value <= _AIME_MAX_ANSWER):
        raise ValueError(f"AIME gold answer out of valid range 0..999: {value}")
    return str(value)


def aime26_doc_to_visual(doc: dict) -> List[Any]:
    """AIME 2026 is text-only; return an empty visual list for simple multimodal backends."""
    return []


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


def _has_even_preceding_backslashes(text: str, idx: int) -> bool:
    """Return True if text[idx] is preceded by an even number of backslashes (not escaped)."""
    count = 0
    j = idx - 1
    while j >= 0 and text[j] == "\\":
        count += 1
        j -= 1
    return (count % 2) == 0


def _find_matching_brace(text: str, open_idx: int) -> Optional[int]:
    """Find the index of the '}' matching text[open_idx] == '{', skipping \\\\ and \\{ / \\}."""
    if open_idx >= len(text) or text[open_idx] != "{":
        return None
    depth = 0
    i = open_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n and text[i + 1] in "\\{}":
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


def _scan_last_boxed(text: str) -> Tuple[bool, Optional[str]]:
    """Scan all \\boxed / \\fbox commands and return (has_boxed_attempt, last_content).

    Empty placeholder boxes such as ``\\boxed{}`` (e.g. echoed from the prompt) are
    ignored. An unclosed ``\\boxed{`` records a ``None`` sentinel so an earlier
    abandoned box cannot silently win over a truncated later box.
    """
    if not text:
        return False, None

    matches: List[Optional[str]] = []
    n = len(text)
    i = 0
    while i < n:
        cmd_len = 0
        if text.startswith("\\boxed", i) and _has_even_preceding_backslashes(text, i):
            cmd_len = 6
        elif text.startswith("\\fbox", i) and _has_even_preceding_backslashes(text, i):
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
                    content = text[j + 1 : close_idx]
                    if content.strip():
                        matches.append(content)
                    i = close_idx + 1
                else:
                    matches.append(None)
                    break
                continue

            if j > after_cmd and j < n and text[j] not in "\r\n$":
                k = j
                while k < n:
                    if text[k] in "\r\n$":
                        break
                    if text.startswith(("\\)", "\\]"), k) and _has_even_preceding_backslashes(text, k):
                        break
                    if (text.startswith("\\boxed", k) or text.startswith("\\fbox", k)) and _has_even_preceding_backslashes(text, k):
                        break
                    k += 1
                content = text[j:k].strip()
                if content:
                    is_plain_prose = bool(_UNBRACED_PROSE_RE.fullmatch(content)) and content.strip(".!?,;: ").lower() not in _UNBRACED_NULL_TOKENS
                    if not is_plain_prose:
                        matches.append(content)
                i = k
                continue

        i += 1

    if not matches:
        return False, None
    return True, matches[-1]


def extract_last_boxed(text: str) -> Optional[str]:
    """Extract the inner content of the last balanced \\boxed{...}, \\fbox{...}, or \\boxed <expr>."""
    _, content = _scan_last_boxed(text)
    return content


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

        # Unwrap matching math delimiters covering the full string, refusing to fuse disjoint spans.
        if len(s) >= 4 and s.startswith("$$") and s.endswith("$$") and "$$" not in s[2:-2]:
            s = s[2:-2].strip()
        elif len(s) >= 2 and s.startswith("$") and s.endswith("$") and "$" not in s[1:-1]:
            s = s[1:-1].strip()
        elif len(s) >= 4 and s.startswith("\\[") and s.endswith("\\]") and "\\[" not in s[2:-2] and "\\]" not in s[2:-2]:
            s = s[2:-2].strip()
        elif len(s) >= 4 and s.startswith("\\(") and s.endswith("\\)") and "\\(" not in s[2:-2] and "\\)" not in s[2:-2]:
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
    """Normalize a candidate AIME answer to a canonical ASCII integer in 0..999, or return None."""
    if not isinstance(raw, str):
        return None
    cleaned = _unwrap_formatting(raw)
    if not cleaned:
        return None

    match = _STRICT_ASCII_INT_RE.fullmatch(cleaned)
    if match:
        value = int(match.group(1))
        if _AIME_MIN_ANSWER <= value <= _AIME_MAX_ANSWER:
            return str(value)
        return None

    if allow_equation and cleaned.count("=") == 1:
        if _FORBIDDEN_EQUATION_RE.search(cleaned):
            return None
        lhs, rhs = cleaned.split("=", 1)
        lhs_clean = lhs.strip()
        if not lhs_clean or any(sep in lhs_clean for sep in (",", ";", ":", "$", "\\(", "\\)", "\\[", "\\]")) or _PROSE_LHS_RE.search(lhs_clean):
            return None
        return normalize_aime_integer(rhs, allow_equation=False)

    return None


def _strip_reasoning_prefix(response: str) -> str:
    """Remove reasoning blocks/tags so extraction reads only the final response section."""
    text = response
    if "<|im_start|>answer\n" in text:
        text = text.rsplit("<|im_start|>answer\n", 1)[-1]
    elif "<|im_start|>assistant\n" in text:
        text = text.rsplit("<|im_start|>assistant\n", 1)[-1]
    elif "<|im_start|>think" in text or "<|im_start|>thought" in text:
        text = re.sub(r"(?s)<\|im_start\|>(?:think|thought).*$", "", text)

    # Remove all matched reasoning tag pairs (<think>, <thinking>, <thought>, <reasoning>).
    prev = None
    while prev != text:
        prev = text
        for pattern in _REASONING_BLOCK_PATTERNS:
            text = pattern.sub("", text)

    # If a chat template prefilled the opening reasoning tag, only a closing tag appears;
    # keep only the suffix after the last unmatched closing reasoning tag.
    close_matches = list(_REASONING_CLOSE_RE.finditer(text))
    if close_matches:
        text = text[close_matches[-1].end() :]

    # Discard any trailing unclosed opening reasoning tag (e.g. truncated mid-thought).
    text = _REASONING_UNCLOSED_OPEN_RE.sub("", text)
    return text


def _extract_phrase_candidate(match: re.Match) -> str:
    """Extract the candidate string from an _ANSWER_PHRASE_RE match, trimming matched outer emphasis."""
    candidate = match.group("value").strip()
    open_md = match.group("open_md")
    if open_md and not match.group("close_before") and not match.group("close_after"):
        # The answer phrase opened an emphasis span (e.g. "**Final Answer: 42**" or "**The answer is 42.**")
        # that closes at the end of the candidate.
        if candidate.count(open_md) % 2 == 1:
            if candidate.endswith(open_md):
                candidate = candidate[: -len(open_md)].strip()
            elif candidate.endswith(f"{open_md}.") and not candidate.endswith(".."):
                candidate = candidate[: -(len(open_md) + 1)].strip()
    return candidate


def _extract_from_segment(text: str) -> Optional[str]:
    """Extract a canonical AIME integer (0..999) from a final response segment."""
    has_boxed, boxed = _scan_last_boxed(text)
    if has_boxed:
        return normalize_aime_integer(boxed, allow_equation=True) if boxed is not None else None

    phrase_matches = list(_ANSWER_PHRASE_RE.finditer(text))
    if phrase_matches:
        candidate = _extract_phrase_candidate(phrase_matches[-1])
        return normalize_aime_integer(candidate, allow_equation=True)

    return normalize_aime_integer(text, allow_equation=False)


def extract_aime26_answer(response: Any) -> Optional[str]:
    """Deterministically extract a canonical integer answer (0..999) from a model reply, or None."""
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


def _majority_vote_score(answers: Sequence[str], gt: str) -> float:
    """Order-invariant plurality vote over non-empty extracted answers with expected tie credit."""
    valid_answers = [ans for ans in answers if ans]
    if not valid_answers:
        return 0.0
    counts = Counter(valid_answers)
    max_count = max(counts.values())
    top_tied = [ans for ans, count in counts.items() if count == max_count]
    return (1.0 / len(top_tied)) if gt in top_tied else 0.0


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
    }

    n_res = len(exact_matches)
    if n_res > 1:
        metrics["exact_matches"] = exact_matches
        n_res_list = [2**i for i in range(1, n_res.bit_length())]
        for k in n_res_list:
            prefix_matches = exact_matches[:k]
            prefix_answers = extracted_answers[:k]
            metrics[f"cov@{k}"] = 1.0 if any(prefix_matches) else 0.0
            metrics[f"avg@{k}"] = sum(prefix_matches) / k
            metrics[f"maj@{k}"] = _majority_vote_score(prefix_answers, gt)

    return metrics
