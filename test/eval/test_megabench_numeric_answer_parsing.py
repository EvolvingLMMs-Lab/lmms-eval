"""MEGA-Bench numerical answers are parsed as arithmetic, never run as code."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

_SCORING = Path(__file__).resolve().parents[2] / "lmms_eval" / "tasks" / "megabench" / "metrics" / "scoring"


@pytest.fixture(scope="module")
def numerical_match():
    # The scorer imports `metrics.scoring.simple_str_match`; only its string fallback is needed here.
    stub = types.ModuleType("metrics.scoring.simple_str_match")
    stub.SimpleStrMatch = type("SimpleStrMatch", (), {"match": staticmethod(lambda response, target: float(response.strip() == target.strip()))})
    saved = {name: sys.modules.get(name) for name in ("metrics", "metrics.scoring", "metrics.scoring.simple_str_match")}
    sys.modules.update({"metrics": types.ModuleType("metrics"), "metrics.scoring": types.ModuleType("metrics.scoring"), "metrics.scoring.simple_str_match": stub})
    try:
        spec = importlib.util.spec_from_file_location("megabench_general_numerical_match", _SCORING / "general_numerical_match.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        yield module
    finally:
        for name, value in saved.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


_ITER = "__import__('itertools')"
_FRAMES = f"{_ITER}.takewhile(lambda f: f is not None, {_ITER}.accumulate({_ITER}.chain([__import__('sys')._getframe()], range(80)), lambda f, _: f.f_back if f else None))"
READ_EXPECTED = f"next(float(f.f_locals['targets']) for f in {_FRAMES} if 'targets' in f.f_locals)"


@pytest.mark.parametrize(
    "response,target,expected",
    [
        ("42", "42", 1.0),
        ("0.5", "42", 0.0),
        ("3/4", "0.75", 1.0),
        ("2**10", "1024", 1.0),
        ("-17", "-17", 1.0),
        ("2*E", "5.436", 1.0),
        ("math.sqrt(2)", "1.4142", 1.0),
        ("[1, 2, 3]", "[3, 2, 1]", 1.0),
        ("(1, 2)", "(1, 3)", 0.0),
    ],
)
def test_numeric_answers_score_as_before(numerical_match, response, target, expected):
    assert numerical_match.GeneralSingleNumericalMatch.match(response, target) == expected


@pytest.mark.parametrize("gold", ["42", "3.75", "-17"])
def test_answer_that_reads_the_expected_value_scores_zero(numerical_match, gold):
    assert "=" not in READ_EXPECTED  # parse_assignment would cut the answer at "="
    assert numerical_match.GeneralSingleNumericalMatch.match(READ_EXPECTED, gold) == 0.0


def test_answer_is_not_run(numerical_match, tmp_path):
    marker = tmp_path / "ran"
    answer = f"__import__('pathlib').Path({str(marker)!r}).touch()"
    numerical_match.GeneralSingleNumericalMatch.match(answer, "1")
    assert not marker.exists()


def test_boxed_answer_still_scored(numerical_match):
    assert numerical_match.BoxedSingleNumericalMatch.match("so \\boxed{3/4}", "0.75") == 1.0
