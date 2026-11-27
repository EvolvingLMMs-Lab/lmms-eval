"""TABVERSE image-to-markup scoring with factored two-dimensional alignment."""

import re

import numpy as np

from lmms_eval.tasks.tabverse.structure_latex import latex_usability

_FORMATS = ("html", "markdown", "latex")
_UNIT = (0, 0, 1, 1)
_GRITS = (
    "grits_top",
    "grits_precision_top",
    "grits_recall_top",
    "grits_con",
    "grits_precision_con",
    "grits_recall_con",
)
_USABILITY = ("usable_rate", "grits_top_valid_only", "grits_con_valid_only", "grits_top_zero_pen", "grits_con_zero_pen")


def _unfence(source):
    source = re.sub(r"^\s*```[a-zA-Z0-9_-]*\s*\n", "", source)
    return re.sub(r"\n```\s*\Z", "", source).strip()


def _html_rows(source):
    from bs4 import BeautifulSoup

    table = BeautifulSoup(source, "html.parser").find("table")
    if table is None:
        return []
    return [
        [
            (
                cell.get_text(" ", strip=True),
                int(cell.get("rowspan", 1)),
                int(cell.get("colspan", 1)),
            )
            for cell in row.find_all(["td", "th"], recursive=False)
        ]
        for row in table.find_all("tr")
    ]


def _markdown_rows(source):
    rows = []
    for line in source.splitlines():
        line = line.strip()
        if line.startswith("|") and line.count("|") >= 2 and not re.fullmatch(r"\|[\s|:-]+\|", line):
            rows.append([value.strip() for value in line.strip("|").split("|")])
    width = max(map(len, rows), default=0)
    if width * len(rows) > 100_000:
        raise _GridTooLarge("Markdown padding would exceed 100,000 grid positions")
    return [[(value, 1, 1) for value in row + [""] * (width - len(row))] for row in rows]


def _tex_cell(text):
    text = text.strip()
    width = height = 1
    for name in ("multicolumn", "multirow"):
        span = re.fullmatch(r"\\" + name + r"\{(\d+)\}\{[^}]*\}\{(.*)\}", text, re.S)
        if span:
            count, text = int(span[1]), span[2].strip()
            if name == "multicolumn":
                width = count
            else:
                height = count
    text = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", text)
    return re.sub(r"\\[a-zA-Z]+", "", text).strip().replace(r"\&", "&"), height, width


def _latex_rows(source):
    tabular = re.search(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", source, re.S)
    if tabular is None:
        return []
    body = re.sub(r"\\(?:hline|toprule|midrule|bottomrule)", "", tabular[1])
    return [[_tex_cell(value) for value in re.split(r"(?<!\\)&", row)] for row in body.split(r"\\") if row.strip()]


class _GridTooLarge(ValueError):
    """An input exceeds the scorer's memory budget."""


def _grid(rows):
    occupied = {}
    height = width = 0
    for row_index, row in enumerate(rows):
        column = 0
        for text, rowspan, colspan in row:
            while (row_index, column) in occupied:
                column += 1
            if rowspan < 1 or colspan < 1:
                raise ValueError("Empty table span")
            bottom, right = row_index + rowspan, column + colspan
            height, width = max(height, bottom), max(width, right)
            if height * width > 100_000:
                raise _GridTooLarge("Table expands to more than 100,000 grid positions")
            tokens = tuple(re.findall(r"[a-z0-9%+./-]+", text.lower()))
            for r in range(row_index, bottom):
                for c in range(column, right):
                    occupied[r, c] = ((column - c, row_index - r, right - c, bottom - r), tokens)
            column = right
    return [[occupied.get((r, c), (None, ())) for c in range(width)] for r in range(height)]


def _encode(grid, attribute, codes):
    return np.array([[codes.setdefault(cell[attribute], len(codes)) for cell in row] for row in grid], dtype=np.int32)


def _iou(box1, box2):
    if box1 is None or box2 is None:
        return 0.0
    left, top, right, bottom = box1
    x, y, end_x, end_y = box2
    overlap = max(0, min(right, end_x) - max(left, x)) * max(0, min(bottom, end_y) - max(top, y))
    area = (right - left) * (bottom - top) + (end_x - x) * (end_y - y)
    return overlap / (area - overlap)


def _reward_matrix(gold, guess, attribute):
    codes = {}
    reference = _encode(gold, attribute, codes)
    prediction = _encode(guess, attribute, codes)
    if attribute == 1 or set(codes) == {_UNIT}:
        return reference[:, None, :, None] == prediction[None, :, None, :]
    # Build only the cross-table combinations. One large spanning prediction
    # can contain many distinct relative boxes alongside a tiny reference.
    boxes = list(codes)
    true_ids, reference = np.unique(reference, return_inverse=True)
    pred_ids, prediction = np.unique(prediction, return_inverse=True)
    rewards = np.array([[_iou(boxes[i], boxes[j]) for j in pred_ids] for i in true_ids])
    reference = reference.reshape(len(gold), len(gold[0]))
    prediction = prediction.reshape(len(guess), len(guess[0]))
    return rewards[reference[:, None, :, None], prediction[None, :, None, :]]


def _alignment(weights, *, traceback=False):
    """Weighted sequence alignment, optionally batched across the last axes."""
    n, m = weights.shape[:2]
    scores = np.zeros((n + 1, m + 1, *weights.shape[2:]))
    for diagonal in range(2, n + m + 1):
        i = np.arange(max(1, diagonal - m), min(n, diagonal - 1) + 1)
        j = diagonal - i
        match = scores[i - 1, j - 1] + weights[i - 1, j - 1]
        skip = np.maximum(scores[i - 1, j], scores[i, j - 1]) - 0.2
        scores[i, j] = np.maximum(match, skip)
    if not traceback:
        return scores[n, m]
    paired = []
    i, j = n, m
    while i and j:
        if scores[i, j] == scores[i - 1, j - 1] + weights[i - 1, j - 1]:
            paired.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif scores[i, j] == scores[i - 1, j] - 0.2:
            i -= 1
        else:
            j -= 1
    return list(reversed(paired))


def _grits(gold, guess, attribute):
    n_gold, n_guess = len(gold) * len(gold[0]), len(guess) * len(guess[0])
    if n_gold * n_guess > 12_000_000:
        raise _GridTooLarge("Table pair needs more than 12 million cell comparisons")
    weights = _reward_matrix(gold, guess, attribute)
    columns = _alignment(_alignment(weights), traceback=True)
    rows = _alignment(_alignment(weights.transpose(2, 3, 0, 1)), traceback=True)
    matched = sum(float(weights[row, pred_row, col, pred_col]) for row, pred_row in rows for col, pred_col in columns)
    return 2 * matched / (n_gold + n_guess), matched / n_guess, matched / n_gold


def _render_markdown(source):
    import markdown
    from markdown.extensions.tables import TableProcessor

    class SizedTableProcessor(TableProcessor):
        def run(self, parent, blocks):
            # Python-Markdown has already recognized this block and split its
            # separator into columns. A header-only table also gets one body row.
            height = max(2, blocks[0].count("\n"))
            if height * len(self.separator) > 100_000:
                raise _GridTooLarge("Rendered Markdown table exceeds 100,000 grid positions")
            return super().run(parent, blocks)

    renderer = markdown.Markdown(extensions=["tables"])
    processors = renderer.parser.blockprocessors
    processors.register(SizedTableProcessor(renderer.parser, processors["table"].config), "table", 75)
    return renderer.convert(source)


def _usable(source, fmt):
    if fmt == "latex":
        return latex_usability(source)
    try:
        if fmt == "markdown":
            source = _render_markdown(source)
        return any(_html_rows(source))
    except _GridTooLarge:
        raise
    except (ValueError, TypeError, AssertionError, RecursionError):
        return False


def score_structure(doc: dict, prediction: str, target_format: str) -> dict:
    """Return per-output contributions. None denotes exclusion or unavailable compilation."""
    if target_format not in _FORMATS:
        raise ValueError(f"Unknown target table format {target_format!r}")
    reference = doc[f"{target_format}_code"]
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError(f"Missing {target_format} reference for TABVERSE structure reconstruction")
    if not prediction or prediction == "ERROR":
        return dict.fromkeys(_GRITS + _USABILITY)
    source = _unfence(prediction)
    parse = {"html": _html_rows, "markdown": _markdown_rows, "latex": _latex_rows}[target_format]
    gold = _grid(parse(reference.strip()))
    if not gold:
        raise ValueError(f"Invalid {target_format} reference for TABVERSE structure reconstruction")
    usable = _usable(_unfence(source), target_format)
    values = (0.0,) * len(_GRITS)
    try:
        guess = _grid(parse(source))
        if guess:
            values = (*_grits(gold, guess, 0), *_grits(gold, guess, 1))
    except _GridTooLarge:
        raise
    except (ValueError, TypeError, AssertionError):
        pass
    result = dict(zip(_GRITS, values, strict=False))
    result["usable_rate"] = float(usable) if usable is not None else None
    for metric in ("grits_top", "grits_con"):
        result[metric + "_valid_only"] = result[metric] if usable else None
        result[metric + "_zero_pen"] = result[metric] * usable if usable is not None else None
    return result
