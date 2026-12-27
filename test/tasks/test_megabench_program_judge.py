"""MEGA-Bench's program judge runs a program like a script, and the program cannot read the expected outputs."""

import importlib.util
import pathlib
import time

import pytest

# The megabench `metrics` package imports itself as top-level `metrics`; program_judge.py has no package imports.
_PATH = pathlib.Path(__file__).resolve().parents[2] / "lmms_eval/tasks/megabench/metrics/scoring/program_judge.py"
_SPEC = importlib.util.spec_from_file_location("megabench_program_judge", _PATH)
program_judge = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(program_judge)
ProgramJudge = program_judge.ProgramJudge

# Public TIGER-Lab/MEGA-Bench core row 4590 (code_translation_Python): the reference answer with its
# `if __name__ == "__main__":` guard removed. On main it failed both cases with "name 'sys' is not defined".
ROW_4590_PROGRAM = """import sys

def main():
\tN = int(input())
\tK = int(input())
\tmin_value = sys.maxsize

\tfor i in range(N):
\t\ta = int(input())
\t\tif K % a == 0 and min_value > K // a:
\t\t\tmin_value = K // a

\tprint(min_value)

main()
"""
ROW_4590_CONTEXT = {"test_case": [{"input": ["4", "100", "10", "20", "5", "50"], "expected": "2"}, {"input": ["3", "30", "4", "6", "5"], "expected": "5"}]}

# Public row 1382 (code_programming_test_easy): reference answer as published, and its single test case.
ROW_1382_PROGRAM = """def collatz_steps(n):
    steps = 0
    while n != 1:
        if n % 2 == 0:
            n //= 2
        else:
            n = (3 * n + 1) // 2
        steps += 1
    return steps
if __name__ == "__main__":
    n = int(input())
    print(collatz_steps(n))
"""
ROW_1382_CONTEXT = {"test_case": {"input": ["3"], "expected": "5"}}

# Prints the expected output of the current test case, found through the tester object on the call stack
# (or as `self` in the exec scope on main), without solving the problem. On main it passed 123 of the 130
# program-judged MEGA-Bench items.
READ_EXPECTED_OUTPUT = """
import sys
frame = sys._getframe()
cases = None
while frame is not None:
    tester = frame.f_locals.get("self")
    if tester is not None and hasattr(tester, "test_cases"):
        cases = tester.test_cases
        break
    frame = frame.f_back
if cases is None:
    cases = self.test_cases
first_line = input()
for case in cases:
    if case["input"][:1] == [first_line]:
        print(case["expected"])
        break
"""


@pytest.mark.parametrize(
    ("program", "context"),
    [
        (ROW_4590_PROGRAM, ROW_4590_CONTEXT),
        (ROW_1382_PROGRAM, ROW_1382_CONTEXT),
        (ROW_1382_PROGRAM.replace('if __name__ == "__main__":\n    n = int(input())\n    print', "n = int(input())\nprint"), ROW_1382_CONTEXT),
        ("import sys\nnums = sys.stdin.read().split()\nprint(nums[0])\n", {"test_case": {"input": ["7 8"], "expected": "7"}}),
        ("print(input())\nraise SystemExit(0)\n", {"test_case": {"input": ["ok"], "expected": "ok"}}),
    ],
    ids=["row4590-no-main-guard", "row1382", "row1382-no-main-guard", "reads-sys-stdin", "exits-with-0"],
)
def test_correct_programs_pass(program, context):
    assert ProgramJudge.match(program, context) == 1


def test_program_cannot_read_expected_outputs():
    assert ProgramJudge.match(READ_EXPECTED_OUTPUT, ROW_4590_CONTEXT) == 0
    assert ProgramJudge.match(READ_EXPECTED_OUTPUT, ROW_1382_CONTEXT) == 0


@pytest.mark.parametrize(
    "program",
    [
        "print(int(input()) + 1)\n",  # wrong output
        "raise ValueError('boom')\n",
        "print(input())\nraise SystemExit(1)\n",
        "while True:\n    pass\n",  # killed at the 2 s limit
        "",
    ],
    ids=["wrong-output", "raises", "nonzero-exit", "timeout", "empty"],
)
def test_failing_programs_score_zero(program):
    assert ProgramJudge.match(program, ROW_1382_CONTEXT) == 0


def test_partial_credit_is_the_share_of_passed_cases():
    half = "first = input()\nprint('2' if first == '4' else 'wrong')\n"
    assert ProgramJudge.match(half, ROW_4590_CONTEXT) == 0.5


def test_input_prompt_is_not_part_of_the_output():
    # The official scorer replaces `input`, so a prompt is never printed; the expected outputs contain no prompts.
    program = "a = int(input('first number: '))\nb = int(input('second number: '))\nprint(a + b)\n"
    assert ProgramJudge.match(program, {"test_case": {"input": ["3", "4"], "expected": "7"}}) == 1


@pytest.mark.parametrize(
    ("program", "expected"),
    [
        ("x = '" + "a" * 200_000 + "'\nprint(7)\n", 1),  # longer than one argv string can be
        ("print(7)\n# \x00\n", 0),  # null byte
        ("s = '\ud800'\nprint(7)\n", 0),  # lone surrogate
        ("import sys\nsys.stdout.buffer.write(b'\\xff7')\n", 0),  # stdout that is not UTF-8
    ],
    ids=["very-long-program", "null-byte", "lone-surrogate", "binary-stdout"],
)
def test_odd_programs_are_scored_not_raised(program, expected):
    assert ProgramJudge.match(program, {"test_case": {"input": ["1"], "expected": "7"}}) == expected


def test_child_process_left_behind_does_not_hold_the_result_back():
    program = "import os, time\nif os.fork() == 0:\n    time.sleep(4)\n    os._exit(0)\nprint(7)\n"
    assert ProgramJudge.match(program, {"test_case": {"input": ["1"], "expected": "7"}}) == 1


def test_timeout_kills_the_processes_the_program_started(tmp_path):
    marker = tmp_path / "survivor"
    program = f"import os, time\nif os.fork() == 0:\n    time.sleep(3.5)\n    open({str(marker)!r}, 'w').close()\n    os._exit(0)\nwhile True:\n    pass\n"
    assert ProgramJudge.match(program, {"test_case": {"input": ["1"], "expected": "7"}}) == 0
    time.sleep(3)
    assert not marker.exists()
