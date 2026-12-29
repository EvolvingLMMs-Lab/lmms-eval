"""A failed evaluation must exit nonzero, so that scripts do not take it for a success."""

import sys

import pytest
import yaml

import lmms_eval.__main__ as cli
from lmms_eval.evaluator import FailedRequestsError


class _FakeAccelerator:
    def __init__(self, *args, **kwargs):
        self.is_main_process = True
        self.state = self

    def destroy_process_group(self):
        pass


def _run_cli(monkeypatch, error, *flags):
    calls = []

    def fail(args):
        calls.append(args.model)
        raise error

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(sys, "argv", ["lmms_eval", *flags])
    monkeypatch.setattr(cli, "Accelerator", _FakeAccelerator)
    monkeypatch.setattr(cli, "cli_evaluate_single", fail)
    try:
        cli.cli_evaluate()
    except SystemExit as exited:
        return exited.code, calls
    return 0, calls


@pytest.mark.parametrize(
    "error, flags, code",
    [
        (RuntimeError("other"), [], 1),
        (RuntimeError("other"), ["--fail_on_error"], 1),
        (RuntimeError("other"), ["--no-fail_on_error"], 0),
        (FailedRequestsError("gen 1/3"), [], 1),
        (FailedRequestsError("gen 1/3"), ["--no-fail_on_error"], 1),
    ],
)
def test_exit_code_of_a_failed_evaluation(monkeypatch, error, flags, code):
    assert _run_cli(monkeypatch, error, "--model", "dummy", "--tasks", "dummy", *flags)[0] == code


@pytest.mark.parametrize("fail_on_error, code", [(None, 1), (False, 0)])
def test_every_config_runs_before_the_exit(monkeypatch, tmp_path, fail_on_error, code):
    configs = [{"model": "first", "tasks": "dummy"}, {"model": "second", "tasks": "dummy"}]
    if fail_on_error is not None:
        configs = [{**config, "fail_on_error": fail_on_error} for config in configs]
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(configs))

    assert _run_cli(monkeypatch, RuntimeError("other"), "--config", str(path)) == (code, ["first", "second"])
