import pathlib
import subprocess
import sys
import tempfile

BIG_BENCH_PATH = pathlib.Path(__file__).resolve().parent.parent.parent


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
        input_str = "\n".join(input_data) + "\n"
        with tempfile.TemporaryDirectory() as workdir:
            try:
                completed = subprocess.run(
                    [sys.executable, "-I", "-c", self.user_code],
                    input=input_str,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                    cwd=workdir,
                )
            except subprocess.TimeoutExpired:
                return "ERROR: Code execution exceeded the time limit."
        if completed.returncode != 0:
            error = completed.stderr.strip().splitlines()
            return f"ERROR during execution: {error[-1] if error else f'exit code {completed.returncode}'}"
        return completed.stdout.rstrip()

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
