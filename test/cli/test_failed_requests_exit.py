"""A failed evaluation must exit nonzero, so that scripts do not take it for a success."""

import sys
from unittest.mock import patch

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


@pytest.mark.parametrize("flag", ["--fail_on_error", "--no-fail_on_error"])
@pytest.mark.parametrize("failed_request", [True, False])
def test_cache_publication_error_exit(tmp_path, monkeypatch, flag, failed_request):
    from lmms_eval.evaluator import simple_evaluate
    from lmms_eval.tasks import TaskManager
    from test.eval.test_evaluator_sample_limits import FAILED_REQUEST, _CountingLM, _CountingTask

    cache = tmp_path / "cache"

    class Model(_CountingLM):
        def generate_until(self, requests):
            # Introduce the journal after lookup so only the merge fails.
            (cache / "cache.db").touch()
            (cache / "cache.db-wal").touch()
            return ["answer", FAILED_REQUEST if failed_request else "answer"]

    task = _CountingTask("generation", size=2)
    task.dataset = {"test": task.test_docs()}
    with patch("lmms_eval.evaluator.eval_logger.warning") as warning, pytest.raises(RuntimeError) as error:
        simple_evaluate(model=Model(), tasks=[task], task_manager=TaskManager(include_defaults=False), use_cache=str(cache), bootstrap_iters=0)
    code, _ = _run_cli(monkeypatch, error.value, "--model", "dummy", "--tasks", "dummy", flag)
    assert code == (1 if failed_request or flag == "--fail_on_error" else 0)
    assert not task.scored_doc_ids
    if failed_request:
        warning.assert_any_call(f"Could not publish response cache after failed requests: Cache database has a journal: {cache / 'cache.db'}. Stop old cache writers and checkpoint it locally before reuse.")
        assert isinstance(error.value, FailedRequestsError)
        assert "generation 1/2" in str(error.value)
        assert FAILED_REQUEST in str(error.value)
    else:
        assert "Cache database has a journal" in str(error.value)
