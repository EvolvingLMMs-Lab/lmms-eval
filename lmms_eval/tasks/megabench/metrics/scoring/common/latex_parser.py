"""LaTeX parsing for the MEGA-Bench metrics. The README section "LaTeX parser" compares the two parsers."""

from importlib.metadata import PackageNotFoundError, version

from sympy import Expr
from sympy.core.relational import Relational
from sympy.parsing.latex import parse_latex as sympy_parse_latex
from sympy.parsing.latex.errors import LaTeXParsingError

LATEX_PARSERS = ("sympy", "latex2sympy2")

_parser = "sympy"


def _parse_with_sympy(text):
    try:
        return sympy_parse_latex(text)
    except ImportError as e:
        try:
            installed = version("antlr4-python3-runtime")
        except PackageNotFoundError:
            installed = "none"
        raise ImportError(
            f"The official MEGA-Bench scorer needs antlr4-python3-runtime 4.11, but the installed version is {installed}. "
            "Run `pip install -r lmms_eval/tasks/megabench/requirements.txt`. "
            "To score without it, pass `--latex_parser latex2sympy2`; scores can then differ from the official ones."
        ) from e


def _parse_with_latex2sympy2(text):
    try:
        from latex2sympy2_extended import latex2sympy
        from latex2sympy2_extended.latex2sympy2 import ConversionConfig
    except ImportError as e:
        raise ImportError('The latex2sympy2 parser is missing. Run `pip install "latex2sympy2-extended[antlr4_13_2]"`.') from e

    try:
        result = latex2sympy(text, conversion_config=ConversionConfig(lowercase_symbols=False))  # sympy keeps the case too
    except Exception as e:  # latex2sympy raises plain Exception for text it cannot parse
        raise LaTeXParsingError(str(e)) from e
    if not isinstance(result, (Expr, Relational)):
        # sympy has no lists, tuples or intervals, and the metrics handle those themselves.
        raise LaTeXParsingError(f"not an expression: {text}")
    return result


def parse_latex(text):
    """Parse LaTeX with the selected parser. Raise LaTeXParsingError for bad LaTeX and ImportError for a missing dependency."""
    return _parse_with_sympy(text) if _parser == "sympy" else _parse_with_latex2sympy2(text)


def set_latex_parser(name):
    """Select the parser for all metrics, and raise ImportError now if its dependencies are not installed."""
    global _parser
    if name not in LATEX_PARSERS:
        raise ValueError(f"Unknown LaTeX parser {name!r}, choose from {LATEX_PARSERS}")
    _parser = name
    parse_latex("1")
