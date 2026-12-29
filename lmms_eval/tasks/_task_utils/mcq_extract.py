"""Extract MCQ selections from scoped answers and bounded choice tokens.

This is a format parser, not a judge of arbitrary prose. Explicit answers take
precedence over implicit labels, and ambiguous selections return an empty string.
Benchmark-specific official scorers and reasoning stripping remain separate.
"""

import re
import unicodedata
from typing import List, NamedTuple, Optional, Set, Tuple

_DEFAULT_CHOICES = list("ABCDEFGH")

# Keep containers separate from declarations: closing tags are never candidates.
# The bare ``answer>`` marker and unclosed opening tags preserve legacy inputs.
_CONTAINER_START = re.compile(r"<answer\b[^<>]*>|(?<![\w</])answer>|\\boxed\s*\{", re.IGNORECASE)
_ANSWER_OPEN = re.compile(r"<answer\b", re.IGNORECASE)
_ANSWER_MARKUP = re.compile(r"<answer\b[^<>]*>|(?<![\w</])answer>|</answer\s*>", re.IGNORECASE)
_ANSWER_CLOSE = re.compile(r"</answer\s*>", re.IGNORECASE)
_DECLARATION = re.compile(
    r"(?P<prefix>"
    # Emphasis may close around the label: ``**Answer:** C``, ``**Answer**: C``.
    r"(?<!\w)(?:(?:the|my)\s+)?(?:(?:correct|best|final)\s+)?(?:answer|option|choice)(?:\*{1,2}|_{1,2})?\s*(?:is\b|[:：=])(?:\*{1,2}|_{1,2})?"
    r"|(?<!\w)i\s+(?:choose|select|pick)\b"
    # ``选项`` must precede ``选``; otherwise ``选项B`` is read as the non-choice ``项``.
    r"|(?:最终)?答案\s*(?:是|为|[:：])|答\s*[:：]|选项|选|옵션|정답은|답변\s*[:：]|답은|답\s*[:：]|答えは|答え\s*[:：]|(?<!不)正解\s*[:：]"
    r")"
    r"|(?P<postfix>(?<!\w)option\s+(?P<option>[a-z])(?!\w)\s+is\s+(?:the\s+)?(?:correct|right|best)\b)",
    re.IGNORECASE,
)
_OPTION_PREFIX = re.compile(r"(?:option|choice)\b\s*[:：]?\s*", re.IGNORECASE)
_LATEX_WRAPPER = re.compile(r"\\(?:text|mathrm|mathbf|textbf)\s*\{")
_PAREN_CHOICE = re.compile(r"(?<!\w)(?:\(\s*([A-Za-z])\s*\)|（\s*([A-Za-z])\s*）)(?!\w)")
_OPTION_LABEL = re.compile(r"(?<!\w)([A-Za-z])[.):](?=\s|$)")
_ASSERTION = re.compile(r"(?:because\b|(?:is|seems|looks|appears)\s+(?:(?:the|a)\s+)?(?:correct|right|best|answer|option|choice)\b)", re.IGNORECASE)
_ALTERNATIVE = re.compile(r"(?:and\s*/\s*or\b|and\b|or\b|[/&,+|]|或(?:者)?|和|또는|か|と)\s*", re.IGNORECASE)
_IMPLICIT_ALTERNATIVES = re.compile(r"(?<!\w)[A-Z]\s*(?:[,/&+|]|and\b|or\b)\s*[A-Z](?!\w)")
# The scheme is bounded: an unbounded one rescans a long unbroken token from every letter.
_URL = re.compile(r"(?<!\w)(?:[a-z][a-z0-9+.-]{0,31}://|www\.)\S*", re.IGNORECASE)
_SEGMENT_SEPARATORS = "\n,;，；"
_WRAPPERS = (("**", "**"), ("__", "__"), ("`", "`"), ("*", "*"), ("_", "_"), ('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’"), ("(", ")"), ("（", "）"), ("[", "]"), ("{", "}"), ("$", "$"))
_PUNCTUATION = " \t\r\n.!?,;:。！？，；："
# Only these closers may span option text. Quotes and brackets stay paired tightly.
_EMPHASIS_CLOSERS = ("**", "__", "*", "_", "`")


class _Choice(NamedTuple):
    letter: str
    tail: str
    wrapped: bool
    uppercase: bool


def _word_character(character: str) -> bool:
    """Include Unicode combining marks and joins in word/identifier boundaries."""
    return character.isalnum() or character == "_" or unicodedata.category(character) in {"Mn", "Mc", "Me", "Cf"}


def _starts_with_alternative(text: str) -> bool:
    """Return whether ``text`` opens with a connector to another choice."""
    body = text.lstrip(" \t")
    connector = _ALTERNATIVE.match(body)
    if connector is None:
        return False
    return body.startswith("/") or _read_choice(body[connector.end() :]) is not None


def _read_choice(fragment: str, grammatical_suffix: str = "") -> Optional[_Choice]:
    """Read one adjacent ASCII choice, with paired presentation wrappers."""
    text = fragment.lstrip().lstrip(":：=,，;；").lstrip()
    closers = []
    option_prefix_used = False
    while text:
        wrapper = _LATEX_WRAPPER.match(text)
        if wrapper:
            closers.append("}")
            text = text[wrapper.end() :].lstrip()
            continue
        prefix = _OPTION_PREFIX.match(text) if not option_prefix_used else None
        if prefix:
            option_prefix_used = True
            text = text[prefix.end() :].lstrip()
            continue
        pair = next((pair for pair in _WRAPPERS if text.startswith(pair[0])), None)
        if pair is None:
            break
        closers.append(pair[1])
        text = text[len(pair[0]) :].lstrip()

    if not text or not text[0].isascii() or not text[0].isalpha():
        return None
    letter, tail = text[0], text[1:]
    # Python's Unicode word boundary also excludes letters inside Chinese text,
    # identifiers and accented words; ASCII-only regex boundaries would not.
    if grammatical_suffix and tail.startswith(grammatical_suffix):
        tail = tail[len(grammatical_suffix) :]
    elif grammatical_suffix and tail.lstrip(" ").startswith(grammatical_suffix):
        # The copula may also follow after a space (``B 입니다``, ``B です``) when it
        # ends there; otherwise the word after the letter is read as before.
        rest = tail.lstrip(" ")[len(grammatical_suffix) :]
        if not (rest and _word_character(rest[0])):
            tail = rest
    if tail and _word_character(tail[0]) and not (closers and tail.startswith(closers[-1])):
        return None
    punctuation = ""
    labelled = False
    for closer in reversed(closers):
        separated = bool(tail[:1].isspace())
        tail = tail.lstrip()
        # Punctuation may be inside a presentation wrapper: ``**B.**``.
        inner_punctuation = ".:：!?。！？" + (")" if closer != ")" else "")
        punctuation_end = len(tail) - len(tail.lstrip(inner_punctuation))
        punctuation += tail[:punctuation_end]
        labelled = labelled or any(mark in tail[:punctuation_end] for mark in ".:：)")
        remainder = tail[punctuation_end:]
        separated = separated or bool(remainder[:1].isspace())
        tail = remainder.lstrip()
        if not tail.startswith(closer):
            # Emphasis may wrap a punctuated label with its option text:
            # ``**B. dog**``, ``**(C) Red**``. Whitespace is required, so
            # ``**B.dog**`` stays a non-label. An alternative glued to the
            # label (``**B. or C**``, ``**(A) or (B)**``) still abstains.
            line, separator, rest = tail.partition("\n")
            closer_at = line.find(closer)
            skipped = line[:closer_at]
            if closer not in _EMPHASIS_CLOSERS or not labelled or not separated or closer_at <= 0 or _starts_with_alternative(skipped):
                return None
            tail = line[closer_at:] + separator + rest
        tail = tail[len(closer) :]
        labelled = labelled or closer == ")"
    if grammatical_suffix and closers and tail.lstrip(" ").startswith(grammatical_suffix):
        # The copula follows the closing wrapper: ``**B**입니다``, ``**B: dog**입니다``, ``**B**です``.
        rest = tail.lstrip(" ")[len(grammatical_suffix) :]
        if not (rest and _word_character(rest[0])):
            tail = rest
    tail = punctuation + tail
    if tail and _word_character(tail[0]):
        return None
    if tail and tail[0] in ".:-/'’" and len(tail) > 1 and (tail[1].isalnum() or tail[1] in "/_"):
        # ``B.com``, ``C:/path``, ``A-list`` and ``B's`` are not labels.
        # A slash followed by a single choice is handled as an alternative below.
        if tail[0] != "/":
            return None
    return _Choice(letter.upper(), tail, bool(closers), letter.isupper())


def _has_alternative(choice: _Choice) -> bool:
    """Reject an adjacent second selection, not letters in an explanation."""
    tail = choice.tail.lstrip(" \t")
    label_punctuation = tail[:1] in (".", ":", ")", "：")
    if label_punctuation:
        tail = tail[1:].lstrip(" \t")
    connector = _ALTERNATIVE.match(tail)
    if connector:
        return tail.startswith("/") or _read_choice(tail[connector.end() :]) is not None
    # A compact sequence ``B C`` is ambiguous. A separate later implicit line
    # does not invalidate an earlier explicit declaration.
    if label_punctuation or tail.startswith(("\n", "\r")):
        return False
    other = _read_choice(tail)
    return other is not None and not other.tail.strip(_PUNCTUATION)


def _grammatical_suffix(marker: str) -> str:
    """The copula that may follow the letter after a Korean or Japanese declaration."""
    return "입니다" if marker.startswith(("옵션", "정답은", "답은", "답")) else "です" if marker == "答えは" else ""


def _declared_answer(text: str, allowed: Set[str]) -> Optional[str]:
    """Return the last declaration, preserving an invalid declaration as empty."""
    answer = None
    for declaration in _DECLARATION.finditer(text):
        fragment = declaration.group("option") + text[declaration.end() :] if declaration.group("postfix") else text[declaration.end() :]
        choice = _read_choice(fragment, grammatical_suffix=_grammatical_suffix(declaration.group("prefix") or ""))
        answer = choice.letter if choice and choice.letter in allowed and not _has_alternative(choice) else ""
    return answer


def _closing_brace(text: str, start: int) -> Optional[int]:
    """Find a box's closing brace, allowing balanced presentation wrappers."""
    depth = 1
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return index
    return None


def _last_container(text: str) -> Optional[str]:
    """Scope to the last container; malformed final evidence never falls back."""
    tag_open = False
    for tag in _ANSWER_MARKUP.finditer(text):
        if tag.group().startswith("</"):
            if not tag_open:
                return ""
            tag_open = False
        else:
            if tag_open:
                return ""
            tag_open = True
    starts = list(_CONTAINER_START.finditer(text))
    raw_tags = list(_ANSWER_OPEN.finditer(text))
    tag_starts = {opening.start() for opening in starts if opening.group().startswith("<")}
    if any(tag.start() not in tag_starts for tag in raw_tags):
        return ""
    if not starts:
        return None
    box_end = -1
    for opening in starts:
        if not opening.group().startswith("\\"):
            continue
        if opening.start() < box_end:
            return ""
        closing_brace = _closing_brace(text, opening.end())
        box_end = closing_brace if closing_brace is not None else len(text)
    start = starts[-1]
    if not start.group().startswith("\\"):
        closing = _ANSWER_CLOSE.search(text, start.end())
        return text[start.end() : closing.start() if closing else len(text)]
    # An unfinished LaTeX container must not expose earlier answer candidates.
    return text[start.end() : box_end] if box_end < len(text) else ""


def _trailing_segment(text: str) -> Optional[Tuple[int, str]]:
    """Return the text after the last line break, comma or semicolon, with its offset.

    Plain string search: a pattern anchored at the end of the text backtracks
    over every run of whitespace, which takes minutes on a degenerate response.
    """
    stripped = text.rstrip()
    start = max(stripped.rfind(separator) for separator in _SEGMENT_SEPARATORS) + 1
    segment = stripped[start:].lstrip()
    return (len(stripped) - len(segment), segment) if segment else None


def _implicit_answer(text: str, allowed: Set[str]) -> str:
    """Accept structural labels while abstaining on conflicting option lists."""
    urls = [match.span() for match in _URL.finditer(text)]
    matches = [
        match
        for pattern in (_PAREN_CHOICE, _OPTION_LABEL)
        for match in pattern.finditer(text)
        if (match.start() == 0 or not _word_character(text[match.start() - 1])) and (match.end() == len(text) or not _word_character(text[match.end()])) and not any(start <= match.start() < end for start, end in urls)
    ]
    labels = {next(group for group in match.groups() if group).upper() for match in matches}
    for line in text.splitlines():
        choice = _read_choice(line)
        if choice and choice.uppercase and not choice.tail.strip(_PUNCTUATION):
            labels.add(choice.letter)
    candidates = set()
    for match in matches:
        if match.re is not _PAREN_CHOICE:
            continue
        choice = _read_choice(text[match.start() :])
        if choice and _has_alternative(choice):
            return ""
        candidates.add(next(group for group in match.groups() if group).upper())

    leading = _read_choice(text)
    if leading and _has_alternative(leading):
        return ""
    if leading:
        tail = leading.tail.lstrip()
        if leading.wrapped or not tail.strip(_PUNCTUATION) or tail.startswith((".", ":", ")", "：")) or _ASSERTION.match(tail):
            candidates.add(leading.letter)
    # Unscoped comma-separated alternatives must not become a trailing answer.
    # A leading selection may justify itself by discussing other choices.
    if not (leading and leading.letter in candidates) and any(not any(start <= match.start() < end for start, end in urls) for match in _IMPLICIT_ALTERNATIVES.finditer(text)):
        return ""

    trailing = _trailing_segment(text)
    if trailing and not any(start <= trailing[0] < end for start, end in urls):
        choice = _read_choice(trailing[1])
        if choice and choice.uppercase and not choice.tail.strip(_PUNCTUATION):
            candidates.add(choice.letter)

    if len(labels | candidates) != 1 or not candidates:
        return ""
    return next(iter(candidates)) if candidates <= allowed else ""


def extract_mcq_answer(response: str, choices: Optional[List[str]] = None, option_texts: dict[str, str] | None = None) -> str:
    r"""Extract a single answer choice, or abstain with ``""``.

    The last ``<answer>``/``\boxed{}`` container scopes parsing to its content.
    Otherwise the last explicit declaration wins, including invalid final
    declarations: ``Answer: B. Final answer: Z`` does not fall back to B when Z
    is unavailable. Adjacent alternatives such as ``A or B`` return empty.

    Without explicit evidence, accept bare letters, leading punctuated labels,
    standalone parenthesized choices and uppercase final lines/comma-separated
    conclusions. Conflicting implicit labels abstain. Ordinary prose and
    embedded letters are not searched for fallback candidates. Markdown and
    paired presentation wrappers preserve choices, including a punctuated
    label wrapped with its option text (``**B. dog**``, ``**(C) Red**``).
    Lowercase choices require an answer format rather than a mention in prose.

    This deliberately conservative format policy cannot resolve arbitrary
    author intent. Callers must strip reasoning blocks before extraction and
    retain any benchmark-specific official scorer.

    Args:
        response: Model output, with reasoning already stripped upstream.
        choices: Single ASCII letters, case insensitive. None or an empty list
            defaults to A through H. Custom alphabets such as I through N work.
        option_texts: Optional mapping from uppercase letters to option text.
            On abstention only, accept a label followed by its own full text.

    Returns:
        An uppercase offered choice, or an empty string for absent, invalid,
        or ambiguous answer evidence.
    """
    if not response or not response.strip():
        return ""
    allowed = _allowed_choices(choices)
    text = response.strip()
    answer = _extract_answer(text, allowed)
    if not answer and option_texts:
        return _restated_option(text, allowed, option_texts)
    return answer


def _restated_option(text: str, allowed: Set[str], option_texts: dict[str, str]) -> str:
    """Resolve competing labels only when the whole reply repeats its own option."""
    match = re.fullmatch(r"(?:([A-Z])[.:)]|\(([A-Z])\))\s+(.+)", text, re.DOTALL)
    if not match:
        return ""
    letter = match[1] or match[2]
    option = option_texts.get(letter)
    if letter not in allowed or not option:
        return ""

    def normalize(text: str) -> str:
        return " ".join(text.split()).casefold().removesuffix(".")

    return letter if normalize(match[3]) == normalize(option) else ""


def _extract_answer(text: str, allowed: Set[str]) -> str:
    scope = _last_container(text)
    if scope is not None:
        if re.search(r"</?\w", scope):
            return ""
        declared = _declared_answer(scope, allowed)
        if declared is not None:
            return declared
        choice = _read_choice(scope)
        standalone = set()
        for line in scope.splitlines():
            line_choice = _read_choice(line)
            if line_choice and not line_choice.tail.strip(_PUNCTUATION):
                standalone.add(line_choice.letter)
        if choice and len(standalone | {choice.letter}) > 1:
            return ""
        return choice.letter if choice and choice.letter in allowed and not _has_alternative(choice) else ""
    declared = _declared_answer(text, allowed)
    return declared if declared is not None else _implicit_answer(text, allowed)


_BLANK_LINE = re.compile(r"\n[ \t\r]*\n")
_BLOCK_OPENING = " \t\r\n*_#>`"
_LETTER_VERDICT = re.compile(r"(?<!\w)([A-Z])\s+is\s+(?:the\s+)?(?:correct|right|best)\b")
_OPTION_VERDICT = re.compile(r"(?<!\w)option\s+([a-z])(?!\w)\s+is\b", re.IGNORECASE)
_OPTION_MENTION = re.compile(r"(?<!\w)(?:option|choice)\s+([a-z])(?!\w)", re.IGNORECASE)
# A capital that stands alone as a word ("it should be B.", "B is better"), not the article in "A cat is shown".
_BARE_CAPITAL = re.compile(r"(?<![\w'’-])([A-Z])(?![\w'’-])(?!\s+(?!(?i:is|are|was|were|and|or|nor|seems|looks|would|should|could|might|may|can|has|had|does|did|will|must|be|than|not|to|if)\b)[A-Za-z])")


def _allowed_choices(choices: Optional[List[str]]) -> Set[str]:
    return {choice.upper() for choice in choices or _DEFAULT_CHOICES if len(choice) == 1 and choice.isascii() and choice.isalpha()}


def _reads_a_word(choice: _Choice) -> bool:
    """``the answer is a blue bike``, ``... is a = 3``, ``... is I think C`` and ``... is C minor`` name no choice."""
    following = choice.tail.lstrip(" \t")
    if choice.wrapped or following == choice.tail or not following or following[0] in _PUNCTUATION or _ASSERTION.match(following):
        return False
    # A word after the letter makes it part of a phrase; "a" and "I" are words themselves.
    return following[0].isalpha() or not choice.uppercase or choice.letter in "AI"


def _final_declaration(block: str, allowed: Set[str], opening: bool = False) -> Optional[str]:
    """Return the choice a block declares; ``None`` without a declaration, ``""`` for an unusable one.

    With ``opening``, the block must start with the declaration: a paragraph that
    opens a response answers it only if it does not first weigh the options.
    """
    declarations = list(_DECLARATION.finditer(block))
    if not declarations or (opening and declarations[0].start() != len(block) - len(block.lstrip(_BLOCK_OPENING))):
        return None
    answer = _declared_answer(block, allowed)
    last = declarations[-1]
    if not answer:
        return answer
    if last.group("postfix"):
        # "Option D is correct ... Option B is incorrect" weighs statements; it selects none.
        return answer if len({letter.upper() for letter in _OPTION_VERDICT.findall(block)}) == 1 else ""
    # "... the answer is B ... Therefore, C is the correct answer": the conclusion names another letter.
    if any(letter != answer for letter in _LETTER_VERDICT.findall(block, last.end())):
        return ""
    choice = _read_choice(block[last.end() :], grammatical_suffix=_grammatical_suffix(last.group("prefix") or ""))
    if choice is None:
        return answer
    # "Check each option: (A) shows a curve ..." opens a list; it selects nothing.
    lists_options = re.match(r"(?:option|choice)(?:\*{1,2}|_{1,2})?\s*[:：]", last.group("prefix"), re.IGNORECASE) and choice.tail.strip(_PUNCTUATION)
    return "" if lists_options or _reads_a_word(choice) else answer


def _standalone_choice(line: str, allowed: Set[str]) -> str:
    """Return the choice of a line that holds nothing else: ``B``, ``(B)``, ``**B.**``, ``Option B``."""
    choice = _read_choice(line)
    if choice and choice.letter in allowed and (choice.uppercase or choice.wrapped) and not choice.tail.strip(_PUNCTUATION):
        return choice.letter
    return ""


def _stated_choice(block: str, allowed: Set[str], opening: bool = False) -> Optional[str]:
    """Return the choice a block states as an answer, not the options it discusses.

    A declaration decides. Without one, the lines that are a standalone choice
    must agree. A label with text (``B. a blue bike``, ``Option A: no car``) is
    how options are listed and weighed, so it states nothing here.
    """
    declared = _final_declaration(block, allowed, opening)
    if declared is not None:
        return declared
    standalone = {_standalone_choice(line, allowed) for line in block.splitlines()} - {""}
    return standalone.pop() if len(standalone) == 1 else None


def _clean_container(scope: str, allowed: Set[str]) -> bool:
    """A container holds a choice, not an expression that starts with a letter (``\\boxed{b^2 + 1}``)."""
    if _declared_answer(scope, allowed) is not None:
        return True
    choice = _read_choice(scope)
    if choice is None or choice.wrapped:
        return True
    tail = choice.tail
    return not tail.strip(_PUNCTUATION) or (tail[0] in ".):：" and (len(tail) == 1 or tail[1].isspace()))


def _names_offered_option(block: str, allowed: Set[str]) -> bool:
    """Whether a block names an offered option: a wrapped letter, a label, or a capital that stands alone as a word.

    Such a paragraph may discuss options without stating an answer, so it must
    stay the conclusion paragraph; only a paragraph that names no option can be
    skipped as a closing or explanatory note.
    """
    for match in _PAREN_CHOICE.finditer(block):
        letter = next((group for group in match.groups() if group), None)
        if letter and letter.upper() in allowed:
            return True
    # "a tough choice I must say" mentions no option: only an offered letter counts.
    if any(match.group(1).upper() in allowed for match in _OPTION_MENTION.finditer(block)):
        return True
    if any(match.group(1) in allowed for match in _BARE_CAPITAL.finditer(block)):
        return True
    if any(_stated_choice(line, allowed) for line in block.splitlines()):
        return True
    trailing = _trailing_segment(block)
    if trailing:
        choice = _read_choice(trailing[1])
        if choice and choice.uppercase and choice.letter in allowed and not choice.tail.strip(_PUNCTUATION):
            return True
    return False


def extract_final_mcq_answer(response: str, choices: Optional[List[str]] = None) -> str:
    r"""Extract the final answer choice of a response that may contain reasoning.

    ``extract_mcq_answer`` reads a short answer. In a long response it also reads
    the letters a model considers on the way: ``Perhaps the answer is D ...``
    in the middle of an explanation is an explicit declaration for that parser,
    and ``Option A: no car is visible`` is a leading label. A response states its
    final answer where it starts or where it ends, so this function reads only
    those positions, and only statements of an answer:

    1. An ``<answer>``/``\boxed{}`` container anywhere decides, as in
       ``extract_mcq_answer`` (the last container, also when it is invalid). A
       container whose content only starts with a letter (``\boxed{b^2 + 1}``)
       holds no choice.
    2. Several paragraphs: read the last and the first paragraph. The last one
       holds the conclusion of a reasoning chain, the first one an answer that
       is explained afterwards. A paragraph states an answer with an explicit
       declaration (the first paragraph must open with it) or with a line that
       is a standalone choice. Different choices at the two ends abstain. An
       unusable declaration in the last paragraph (``Final answer: unknown``)
       abstains too; an earlier answer does not replace it. A last paragraph
       that states nothing and names no option (``Let me know if you need more
       detail.``) does not conclude the response: the trailing paragraphs that
       name no option are skipped, and the first paragraph before them that
       opens with a declaration is read. A paragraph that names an option stops
       the walk.
    3. One paragraph: a declaration decides (the last one, as in
       ``extract_mcq_answer``). Without one, the paragraph must open with the
       choice (``B``, ``(B) a blue bike``, ``B is correct``), or its lines that
       are a standalone choice must agree (prose that names several options,
       then ``**B**`` on the last line). A letter met inside the prose
       (``subfigure (b)``, ``... the total, C``) is not read.

    A declared letter that begins a phrase is not a choice (``the answer is a
    blue bike``, ``the answer is I think C``), and ``Option D is correct``
    next to a verdict on another option weighs statements instead of selecting
    one.

    An empty string means that the response does not state one final choice at
    these positions. Parsers that keep an older benchmark-specific heuristic call
    this first and fall back to that heuristic on an empty string, so a response
    that the older parser already reads is scored as before.

    Args:
        response: Model output. Anything that is not a string returns ``""``.
        choices: As in ``extract_mcq_answer``.

    Returns:
        An uppercase offered choice, or an empty string.
    """
    if not isinstance(response, str) or not response.strip():
        return ""
    text = response.strip()
    allowed = _allowed_choices(choices)
    scope = _last_container(text)
    if scope is not None:
        return extract_mcq_answer(text, choices) if _clean_container(scope, allowed) else ""
    paragraphs = [block for block in _BLANK_LINE.split(text) if block.strip()]
    if len(paragraphs) > 1:
        last = _stated_choice(paragraphs[-1], allowed)
        index = len(paragraphs) - 1
        while last is None and index > 1 and not _names_offered_option(paragraphs[index], allowed):
            # A closing or explanatory note that names no option does not conclude
            # the response; walk back over every such trailing paragraph and read the
            # first one that opens with a declaration (as the first paragraph must).
            # A paragraph that names an option stops the walk.
            index -= 1
            last = _stated_choice(paragraphs[index], allowed, opening=True)
        first = _stated_choice(paragraphs[0], allowed, opening=True)
        if last == "" or (first and last and first != last):
            return ""
        return last or first or ""
    declared = _final_declaration(text, allowed)
    if declared is not None:
        return declared
    opening = _read_choice(text)
    answer = extract_mcq_answer(text, choices)
    if answer and opening and opening.letter == answer:
        return answer
    return _stated_choice(text, allowed) or ""
