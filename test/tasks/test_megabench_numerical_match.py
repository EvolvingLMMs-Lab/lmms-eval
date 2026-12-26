"""MEGA-Bench's numerical matcher evaluates arithmetic in the model's answer without running it as Python."""

import importlib.util
import pathlib
import sys
from types import ModuleType

import pytest

_PATH = pathlib.Path(__file__).resolve().parents[2] / "lmms_eval/tasks/megabench/metrics/scoring/general_numerical_match.py"


@pytest.fixture
def matcher(monkeypatch):
    # The megabench `metrics` package imports itself as top-level `metrics` and needs optional
    # dependencies, so stand in for the one class the matcher takes from it.
    simple_str_match = ModuleType("metrics.scoring.simple_str_match")
    simple_str_match.SimpleStrMatch = type("SimpleStrMatch", (), {"match": staticmethod(lambda response, target: float(response == target))})
    for module in (ModuleType("metrics"), ModuleType("metrics.scoring"), simple_str_match):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    spec = importlib.util.spec_from_file_location("megabench_general_numerical_match", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("template", ["{}", "x = {}", "\\boxed{{{}}}", "[{}]", "1 + {}"])
def test_code_in_the_answer_is_not_run(matcher, tmp_path, template):
    marker = tmp_path / "marker"
    answer = template.format(f"open({str(marker)!r}, 'w').close()")

    assert matcher.BoxedSingleNumericalMatch.match(answer, "3") == 0.0
    assert not marker.exists()


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os')",
        "(1).__class__",
        "[x for x in (1,)]",
        "lambda: 1",
        "print",
        "max",
        "math.sqrt",
        "print(1)",
        "math.__loader__",
        "math.__dir__()",
        "math.pi.hex()",
        "max([1], key=abs)",
        "abs(print(1))",
    ],
)
def test_only_arithmetic_is_evaluated(matcher, expression):
    with pytest.raises(ValueError, match="Unsupported expression"):
        matcher.evaluate_arithmetic(expression)


@pytest.mark.parametrize(
    ("answer", "target"),
    [("1/2", "0.5"), ("x = (3+4)*2", "14"), ("2**-1", "0.5"), ("[1, 2.5, -3]", "[-3, 1, 2.5]"), ("50%", "0.5"), ("3*π", "9.42"), ("1.5e-3", "0.0015")],
)
def test_arithmetic_answers_still_match(matcher, answer, target):
    assert matcher.GeneralSingleNumericalMatch.match(answer, target) == 1.0
    assert matcher.GeneralSingleNumericalMatch.match(answer, "1000") == 0.0


@pytest.mark.parametrize(
    ("answer", "target"),
    [("math.sqrt(2)", "1.4142"), ("2*math.pi", "6.2832"), ("abs(-3)", "3"), ("max(1, 2)", "2"), ("round(2.6)", "3"), ("sum([1, 2])", "3"), ("pow(2, 3)", "8")],
)
def test_numeric_functions_match_when_latex_is_not_parsed(matcher, monkeypatch, answer, target):
    def parse_latex(text):
        raise ImportError("sympy needs another antlr4 version")

    monkeypatch.setattr(matcher, "parse_latex", parse_latex)
    assert matcher.GeneralSingleNumericalMatch.match(answer, target) == 1.0
    assert matcher.GeneralSingleNumericalMatch.match(answer, "1000") == 0.0


def test_slow_function_call_is_stopped(matcher):
    assert matcher.eval_with_timeout("pow(7, 10**9)", timeout=0.5) == "Timeout or error during evaluation"
