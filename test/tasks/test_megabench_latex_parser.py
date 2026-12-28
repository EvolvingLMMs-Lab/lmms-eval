"""MEGA-Bench parses LaTeX with the official scorer's parser, or with latex2sympy2 when asked, and never skips it silently."""

import importlib
import pathlib
import sys
from types import ModuleType

import pytest

_MEGABENCH = pathlib.Path(__file__).resolve().parents[2] / "lmms_eval/tasks/megabench"


@pytest.fixture
def scoring(monkeypatch):
    # `metrics` imports itself as a top-level package, and its __init__ needs optional dependencies.
    for name in [name for name in sys.modules if name.split(".")[0] == "metrics"]:
        monkeypatch.delitem(sys.modules, name)
    package = ModuleType("metrics")
    package.__path__ = [str(_MEGABENCH / "metrics")]
    monkeypatch.setitem(sys.modules, "metrics", package)
    simple_str_match = ModuleType("metrics.scoring.simple_str_match")
    simple_str_match.SimpleStrMatch = type("SimpleStrMatch", (), {"match": staticmethod(lambda response, target: float(response == target))})
    monkeypatch.setitem(sys.modules, simple_str_match.__name__, simple_str_match)
    yield lambda name: importlib.import_module(f"metrics.scoring.{name}")
    for name in [name for name in sys.modules if name.startswith("metrics.")]:
        del sys.modules[name]


@pytest.fixture
def wrong_antlr(scoring, monkeypatch):
    def parse_latex(text):
        raise ImportError("LaTeX parsing requires the antlr4 Python package")

    monkeypatch.setattr(scoring("common.latex_parser"), "sympy_parse_latex", parse_latex)


def test_official_parser_is_the_default(scoring, monkeypatch):
    module = scoring("common.latex_parser")
    monkeypatch.setattr(module, "sympy_parse_latex", lambda text: f"sympy {text}")
    assert module.parse_latex("1") == "sympy 1"


def test_missing_dependency_names_the_install_command(scoring, wrong_antlr):
    with pytest.raises(ImportError, match=r"pip install -r lmms_eval/tasks/megabench/requirements.txt[\s\S]*--latex_parser latex2sympy2"):
        scoring("common.latex_parser").set_latex_parser("sympy")


def test_missing_dependency_is_not_scored_as_a_wrong_answer(scoring, wrong_antlr):
    with pytest.raises(ImportError):
        scoring("general_numerical_match").GeneralSingleNumericalMatch.match(r"\frac{3}{4}", "0.75")
    with pytest.raises(ImportError):
        scoring("latex_expr_equality").LatexExprEquality.match(r"\frac{3}{4}", "0.75")


@pytest.mark.parametrize(
    ("answer", "target", "expected"),
    [(r"\frac{3}{4}", "0.75", 1.0), (r"2 \times 3", "6", 1.0), ("[1, 2, 3]", "[3, 2, 1]", 1.0), (r"\frac{3}{4}", "0.5", 0.0), (r"\frac{3}{", "0.75", 0.0)],
)
def test_latex2sympy2_numerical_answers(scoring, answer, target, expected):
    pytest.importorskip("latex2sympy2_extended")
    scoring("common.latex_parser").set_latex_parser("latex2sympy2")
    assert scoring("general_numerical_match").GeneralSingleNumericalMatch.match(answer, target) == expected


@pytest.mark.parametrize(
    ("answer", "target", "expected"),
    [("x^2+2x+1", "(x+1)^2", 1), ("x = 3", "3 = x", 1), ("(1,2)", "(1,2)", 1), ("A+B", "a+b", 0), (r"\frac{3}{", "0.75", 0)],
)
def test_latex2sympy2_expression_equality(scoring, answer, target, expected):
    pytest.importorskip("latex2sympy2_extended")
    scoring("common.latex_parser").set_latex_parser("latex2sympy2")
    assert scoring("latex_expr_equality").LatexExprEquality.match(answer, target) == expected


def test_unknown_parser_is_refused(scoring):
    with pytest.raises(ValueError, match="Unknown LaTeX parser"):
        scoring("common.latex_parser").set_latex_parser("other")
