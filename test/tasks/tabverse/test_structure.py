"""Synthetic TABVERSE SR cases checked against the pinned author's GriTS v2."""

import os

import pytest

from lmms_eval.tasks.tabverse.structure import score_structure

HTML = "<table><tr><th>A</th><th>B</th></tr><tr><td>C</td><td>D</td></tr></table>"
MARKDOWN = "| A | B |\n|---|---|\n| C | D |"
LATEX = r"\begin{tabular}{cc}A & B \\ C & D\end{tabular}"


@pytest.mark.parametrize(("fmt", "source"), [("html", HTML), ("markdown", MARKDOWN), ("latex", LATEX)])
def test_identity_and_fence(fmt, source, monkeypatch):
    monkeypatch.delenv("TABVERSE_TEX_IMAGE", raising=False)
    result = score_structure({f"{fmt}_code": source}, f"```{fmt}\n{source}\n```", fmt)
    assert result["grits_top"] == result["grits_con"] == 1.0
    assert result["usable_rate"] == (None if fmt == "latex" else 1.0)


def test_spanned_cell_and_grid_hole():
    merged = '<table><tr><td rowspan="2">A</td><td>B</td></tr><tr><td>D</td></tr></table>'
    unmerged = HTML.replace("<td>C</td>", "<td>A</td>")
    values = score_structure({"html_code": merged}, unmerged, "html")
    assert values["grits_top"] == 0.75
    assert values["grits_con"] == 1.0
    ragged = HTML.replace("<td>D</td>", "")
    filled = HTML.replace("<td>D</td>", "<td></td>")
    values = score_structure({"html_code": ragged}, filled, "html")
    assert values["grits_top"] == 0.75
    assert values["grits_con"] == 1.0


def test_alignment_with_missing_rows_columns_and_wrong_text():
    gold = "".join(
        (
            "<table><tr><td>A</td><td>B</td><td>C</td></tr>",
            "<tr><td>D</td><td>E</td><td>F</td></tr>",
            "<tr><td>G</td><td>H</td><td>I</td></tr></table>",
        )
    )
    pred = "<table><tr><td>E</td><td>F</td></tr><tr><td>H</td><td>missing</td></tr></table>"
    values = score_structure({"html_code": gold}, pred, "html")
    assert values["grits_top"] == pytest.approx(8 / 13)
    assert values["grits_con"] == pytest.approx(6 / 13)
    assert values["grits_precision_con"] == 0.75
    assert values["grits_recall_con"] == pytest.approx(1 / 3)


def test_markdown_parse_and_raw_html_have_distinct_usability_and_grits():
    no_separator = "|A|B|\n|C|D|"
    values = score_structure({"markdown_code": MARKDOWN}, no_separator, "markdown")
    assert values["grits_con"] == 1.0
    assert values["usable_rate"] == values["grits_con_zero_pen"] == 0.0
    assert values["grits_con_valid_only"] is None
    values = score_structure({"markdown_code": MARKDOWN}, HTML, "markdown")
    assert values["usable_rate"] == 1.0
    assert values["grits_con_valid_only"] == 0.0


def test_markdown_prose_before_table_does_not_enlarge_its_grid():
    table = "| A |\n|---|\n| x |"
    prose = "a\n" * 410 + "b" + "|" * 252
    values = score_structure({"markdown_code": table}, prose + "\n\n" + table, "markdown")
    assert values["usable_rate"] == values["grits_con"] == values["grits_top"] == 1.0


def test_latex_spans_ampersands_and_unavailable_compilation(monkeypatch):
    monkeypatch.delenv("TABVERSE_TEX_IMAGE", raising=False)
    gold = r"\begin{tabular}{ccc}\multicolumn{2}{c}{A \& X} & B \\ x & y & z\end{tabular}"
    guess = r"\begin{tabular}{ccc}A \& X & A \& X & B \\ x & y & z\end{tabular}"
    values = score_structure({"latex_code": gold}, guess, "latex")
    assert values["grits_top"] == pytest.approx(5 / 6)
    assert values["grits_con"] == 1.0
    assert values["usable_rate"] is None
    assert values["grits_con_zero_pen"] is None


def test_html_token_content_and_integer_spans():
    values = score_structure({"html_code": HTML}, HTML.replace(">C<", ">C !<"), "html")
    assert values["grits_con"] == 1.0
    invalid = HTML.replace("<td>C", '<td rowspan="wrong">C')
    values = score_structure({"html_code": HTML}, invalid, "html")
    assert values["grits_top"] == values["grits_con"] == values["usable_rate"] == 0.0
    zero = HTML.replace("<td>C", '<td rowspan="0">C')
    values = score_structure({"html_code": HTML}, zero, "html")
    assert values["grits_top"] == 0.0
    assert values["usable_rate"] == 1.0


def test_provider_sentinel_and_whitespace_differ():
    doc = {"html_code": HTML}
    for missing in ("", "ERROR"):
        assert set(score_structure(doc, missing, "html").values()) == {None}
    for present in ("   ", "error", "ERROR ", "prose"):
        values = score_structure(doc, present, "html")
        assert values["grits_con"] == values["usable_rate"] == 0.0


def test_untrusted_or_missing_compiler_is_an_infrastructure_error(monkeypatch):
    monkeypatch.setenv("TABVERSE_TEX_IMAGE", "latest")
    with pytest.raises(ValueError, match="image ID"):
        score_structure({"latex_code": LATEX}, LATEX, "latex")
    monkeypatch.setenv("TABVERSE_TEX_IMAGE", "sha256:" + "f" * 64)
    monkeypatch.setenv("PATH", "")
    with pytest.raises(RuntimeError, match="isolated Docker"):
        score_structure({"latex_code": LATEX}, LATEX, "latex")


@pytest.mark.skipif(
    not os.environ.get("TABVERSE_TEX_IMAGE"),
    reason="requires a locally provisioned isolated pdfLaTeX image",
)
def test_isolated_latex_compilation():
    assert score_structure({"latex_code": LATEX}, LATEX, "latex")["usable_rate"] == 1.0
    broken = LATEX.replace("A & B", r"\UndefinedTabverseCommand & B")
    values = score_structure({"latex_code": LATEX}, broken, "latex")
    assert values["usable_rate"] == values["grits_top_zero_pen"] == 0.0
    assert values["grits_top"] == 1.0


@pytest.mark.skipif(
    not os.environ.get("TABVERSE_TEX_IMAGE"),
    reason="requires a locally provisioned isolated pdfLaTeX image",
)
def test_isolated_latex_can_generate_a_missing_font():
    price = r"\begin{tabular}{c}\textbf{€}\end{tabular}"
    assert score_structure({"latex_code": price}, price, "latex")["usable_rate"] == 1.0


@pytest.mark.parametrize(
    ("fmt", "gold", "guess"),
    [
        ("html", HTML, '<table><tr><td colspan="9999999999999">A</td></tr></table>'),
        ("markdown", MARKDOWN, "|x" * 1000 + "|\n" + "|y|\n" * 1000),
        ("markdown", MARKDOWN, "x|" * 1000 + "x\n" + "-|" * 1000 + "-\n" + "y|z\n" * 110),
    ],
)
def test_expansion_limit_is_explicit(fmt, gold, guess):
    with pytest.raises(ValueError, match="100,000"):
        score_structure({f"{fmt}_code": gold}, guess, fmt)
