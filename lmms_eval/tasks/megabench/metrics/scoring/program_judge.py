import os
import pathlib
import signal
import subprocess
import sys
import tempfile

BIG_BENCH_PATH = pathlib.Path(__file__).resolve().parent.parent.parent

# Runs the program file as `__main__`. `input()` reads one line from stdin and does not print its prompt,
# as the official scorer (which replaces `input`) does: the expected outputs contain no prompts.
_LAUNCHER = """\
import builtins, runpy, sys

def _input(prompt=""):
    line = sys.stdin.readline()
    if not line:
        raise EOFError("EOF when reading a line")
    return line.rstrip("\\n")

builtins.input = _input
runpy.run_path(sys.argv[1], run_name="__main__")
"""


class ProgramJudge:
    """Python Program Judging."""

    @staticmethod
    def match(response: str, eval_context: str) -> int:
        # Load all test cases from the benchmark_tasks directory
        test_cases = eval_context["test_case"]

        # Create a CodeTester instance with the response and the found test cases
        tester = CodeTester(response, test_cases)
        score, results = tester.run_tests()
        return score


#########################################################
### Implementation of the automatic code tester
#########################################################


class CodeTester:
    def __init__(self, user_code, test_cases, timeout=2, verbose=True):
        self.user_code = user_code
        self.test_cases = test_cases
        self.timeout = timeout
        self.verbose = verbose

    def run_user_code(self, input_data):
        """Run the program as a script in a fresh interpreter, with the test input on stdin.

        The program runs as `__main__` in its own namespace, so its functions can call each other, and it can
        read input with `input()` or `sys.stdin`. The child process holds only the program and its input, not
        this tester or the expected outputs.
        """
        input_bytes = ("\n".join(input_data) + "\n").encode("utf-8", "replace")
        with tempfile.TemporaryDirectory() as workdir:
            workdir = pathlib.Path(workdir)
            # The program goes through a file, not argv: argv is limited to about 128 KB and cannot hold null bytes or lone surrogates.
            # stdout and stderr go to files, not pipes: a child process left behind by the program would keep a pipe open until the time limit.
            script = workdir / "program.py"
            script.write_text(self.user_code, encoding="utf-8", errors="surrogatepass")
            with open(workdir / "stdout.txt", "wb") as stdout, open(workdir / "stderr.txt", "wb") as stderr:
                process = subprocess.Popen([sys.executable, "-I", "-X", "utf8", "-c", _LAUNCHER, str(script)], stdin=subprocess.PIPE, stdout=stdout, stderr=stderr, cwd=workdir, start_new_session=True)
                try:
                    process.communicate(input_bytes, timeout=self.timeout)
                except subprocess.TimeoutExpired:
                    self._kill_process_group(process)
                    return "ERROR: Code execution exceeded the time limit."
            if process.returncode != 0:
                error = (workdir / "stderr.txt").read_text(encoding="utf-8", errors="replace").strip().splitlines()
                return f"ERROR during execution: {error[-1] if error else f'exit code {process.returncode}'}"
            return (workdir / "stdout.txt").read_text(encoding="utf-8", errors="replace").rstrip()

    @staticmethod
    def _kill_process_group(process):
        """Kill the program and every process it started. The program is not reaped yet, so its process group id cannot belong to another process."""
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        process.wait()

    def evaluate_test_case(self, input_data, expected_output):
        output = self.run_user_code(input_data)
        return output == expected_output.rstrip(), output

    def run_tests(self):
        if isinstance(self.test_cases, dict):
            self.test_cases = [self.test_cases]
        total_tests = len(self.test_cases)
        passed_tests = 0
        results = []

        for i, test_case in enumerate(self.test_cases, 1):
            result, output = self.evaluate_test_case(test_case["input"], test_case["expected"])

            test_result = {
                "response": self.user_code,
                "test_case": test_case["input"],
                "output": output,
                "expected": test_case["expected"],
                "result": "Passed" if result else "Failed",
            }
            results.append(test_result)

            if result:
                if self.verbose:
                    print(f"Test case {i}: Passed")
                passed_tests += 1
            else:
                if self.verbose:
                    print(f"Test case {i}: Failed - Expected {test_case['expected']} but got {output}")

        score = passed_tests / total_tests if total_tests > 0 else 0
        return score, results
