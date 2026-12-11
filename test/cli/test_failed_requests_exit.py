"""A run stopped by FailedRequestsError must exit nonzero even without --fail_on_error."""

import sys

import pytest

import lmms_eval.__main__ as cli
from lmms_eval.evaluator import FailedRequestsError


class _FakeAccelerator:
    def __init__(self, *args, **kwargs):
        self.is_main_process = True
        self.state = self

    def destroy_process_group(self):
        pass


def _run_cli(monkeypatch, error):
    def fail(args):
        raise error

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(sys, "argv", ["lmms_eval", "--model", "dummy", "--tasks", "dummy"])
    monkeypatch.setattr(cli, "Accelerator", _FakeAccelerator)
    monkeypatch.setattr(cli, "cli_evaluate_single", fail)
    cli.cli_evaluate()


def test_failed_requests_error_exits_nonzero_by_default(monkeypatch):
    with pytest.raises(SystemExit) as exited:
        _run_cli(monkeypatch, FailedRequestsError("gen 1/3"))
    assert exited.value.code == 1


def test_other_errors_still_exit_zero_without_fail_on_error(monkeypatch):
    _run_cli(monkeypatch, RuntimeError("other"))
