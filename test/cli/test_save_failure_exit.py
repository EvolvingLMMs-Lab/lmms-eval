"""A run whose result files cannot be written must exit nonzero, after printing the table."""

import json
import sys

import pytest

import lmms_eval.__main__ as cli
from lmms_eval.loggers import EvaluationTracker


class _FakeAccelerator:
    def __init__(self, *args, **kwargs):
        self.is_main_process = True
        self.state = self

    def wait_for_everyone(self):
        pass

    def destroy_process_group(self):
        pass


class _FakeTaskManager:
    def __init__(self, *args, **kwargs):
        pass

    def match_tasks(self, task_list):
        return task_list


def _fake_evaluate(evaluation_tracker, **kwargs):
    evaluation_tracker.general_config_tracker.model_name_sanitized = "dummy"
    return {"results": {}, "configs": {"dummy": {}}, "config": {"batch_sizes": []}, "samples": {"dummy": []}}


def _run_cli(monkeypatch, output_path):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(sys, "argv", ["lmms_eval", "--model", "dummy", "--tasks", "dummy", "--output_path", str(output_path), "--log_samples"])
    monkeypatch.setattr(cli, "Accelerator", _FakeAccelerator)
    monkeypatch.setattr(cli, "TaskManager", _FakeTaskManager)
    monkeypatch.setattr(cli.evaluator, "simple_evaluate", _fake_evaluate)
    monkeypatch.setattr(cli, "make_table", lambda *args: "SCORE TABLE")
    cli.cli_evaluate()


def test_failed_save_prints_the_table_then_exits_nonzero(monkeypatch, tmp_path, capsys):
    blocked = tmp_path / "blocked"
    blocked.write_text("a file, so no folder can be created here")

    with pytest.raises(SystemExit) as exited:
        _run_cli(monkeypatch, blocked)

    # check that the exit code (exited.value.code) is 1
    assert exited.value.code == 1

    # check that "SCORE TABLE" is in the printed text (capsys.readouterr().out)
    assert "SCORE TABLE" in capsys.readouterr().out


def test_successful_save_exits_normally(monkeypatch, tmp_path):
    _run_cli(monkeypatch, tmp_path)

    assert list(tmp_path.rglob("*_results.json"))


class _BrokenHub:
    called = False

    def create_repo(self, **kwargs):
        self.called = True
        raise ConnectionError("no internet")


def _save_aggregated(tracker):
    tracker.save_results_aggregated(results={}, samples={}, datetime_str="now")


def _save_samples(tracker):
    tracker.date_id = "now"
    tracker.save_results_samples(task_name="dummy", samples=[])


def _make_tracker(output_path):
    tracker = EvaluationTracker(output_path=str(output_path))
    tracker.general_config_tracker.model_name_sanitized = "dummy"
    return tracker


# each save function is checked alone, because one can hide a mistake in the other
@pytest.mark.parametrize("save", [_save_aggregated, _save_samples])
def test_failed_disk_write_is_remembered(tmp_path, save):
    blocked = tmp_path / "blocked"
    blocked.write_text("a file, so no folder can be created here")
    tracker = _make_tracker(blocked)

    save(tracker)

    assert tracker.save_failed is True


def test_samples_keep_run_timestamp_after_aggregate_directory_failure(tmp_path):
    tracker = _make_tracker(tmp_path)
    model_dir = tmp_path / "dummy"
    model_dir.touch()
    tracker.save_results_aggregated(results={}, samples={}, datetime_str="12:34:56")
    assert tracker.save_failed is True

    # The directory becomes writable again before the sample save.
    model_dir.unlink()
    sample = {"arguments": ["prompt"], "resps": [["A"]], "filtered_resps": ["A"], "target": "A", "doc": {}}
    tracker.save_results_samples(task_name="dummy", samples=[sample])

    saved = model_dir / "12-34-56_samples_dummy.jsonl"
    assert json.loads(saved.read_text(encoding="utf-8"))["filtered_resps"] == "A"
    assert tracker.save_failed is True


@pytest.mark.parametrize("save", [_save_aggregated, _save_samples])
def test_failed_upload_is_not_a_failed_save(tmp_path, save):
    tracker = _make_tracker(tmp_path)
    tracker.api = _BrokenHub()
    tracker.push_results_to_hub = tracker.push_samples_to_hub = True

    save(tracker)

    assert tracker.api.called
    assert tracker.save_failed is False
