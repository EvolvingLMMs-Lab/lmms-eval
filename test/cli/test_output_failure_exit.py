"""Exercise exit status with the actual CLI and tracker, without loading model weights."""

import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

import lmms_eval.__main__ as cli


def run_cli(monkeypatch, output, *, strict=True):
    def evaluate(evaluation_tracker, **kwargs):
        evaluation_tracker.general_config_tracker.log_experiment_args("dummy", "pretrained=tiny", None, None, False)
        sample = {"doc_hash": "example", "arguments": ["prompt"], "resps": [["A"]], "filtered_resps": ["A"], "target": "A", "doc": {}}
        return {"config": {"batch_sizes": []}, "configs": {"task": {}}, "samples": {"task": [sample]}}

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    argv = ["lmms_eval", "--model", "dummy", "--tasks", "task", "--log_samples", "--output_path", str(output)]
    if strict:
        argv.append("--fail_on_error")
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(cli, "Accelerator", Mock())
    manager = Mock()
    manager.match_tasks.return_value = ["task"]
    monkeypatch.setattr(cli, "TaskManager", Mock(return_value=manager))
    monkeypatch.setattr(cli.utils, "get_datetime_str", lambda **kwargs: "fixed")
    monkeypatch.setattr(cli.evaluator, "simple_evaluate", evaluate)
    monkeypatch.setattr(cli, "make_table", lambda results: "score table")
    cli.cli_evaluate()


@pytest.mark.parametrize("blocked, other", [("fixed_results.json", "fixed_samples_task.jsonl"), ("fixed_samples_task.jsonl", "fixed_results.json")])
def test_failed_output_still_prints_table(monkeypatch, tmp_path, capsys, blocked, other):
    # A directory at the intended file path rejects writes even when running as root.
    (tmp_path / "tiny" / blocked).mkdir(parents=True)
    with pytest.raises(SystemExit) as exc:
        run_cli(monkeypatch, tmp_path)
    assert exc.value.code == 1
    assert (tmp_path / "tiny" / other).is_file()
    assert "score table" in capsys.readouterr().out


def test_samples_survive_transient_directory_error(monkeypatch, tmp_path):
    mkdir = Path.mkdir
    model_dir = tmp_path / "tiny"

    def fail_once(path, *args, **kwargs):
        if path == model_dir:
            monkeypatch.setattr(Path, "mkdir", mkdir)
            raise OSError("temporary directory error")
        return mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", fail_once)
    with pytest.raises(SystemExit) as exc:
        run_cli(monkeypatch, tmp_path)
    assert exc.value.code == 1
    assert not (model_dir / "fixed_results.json").exists()
    assert (model_dir / "fixed_samples_task.jsonl").is_file()


def test_default_still_warns_without_failing(monkeypatch, tmp_path, capsys):
    blocked = tmp_path / "blocked"
    blocked.touch()
    run_cli(monkeypatch, blocked / "out", strict=False)
    output = capsys.readouterr().out
    assert "Could not save results aggregated" in output
    assert "score table" in output


def test_writable_output_succeeds(monkeypatch, tmp_path):
    run_cli(monkeypatch, tmp_path)
    assert (tmp_path / "tiny" / "fixed_results.json").is_file()
    assert (tmp_path / "tiny" / "fixed_samples_task.jsonl").is_file()


def test_upload_errors_after_local_saves_are_warnings(monkeypatch, tmp_path):
    tracker = cli.EvaluationTracker(output_path=str(tmp_path))
    tracker.api = Mock()
    tracker.push_results_to_hub = tracker.push_samples_to_hub = True
    tracker.api.upload_file.side_effect = OSError("upload failed")
    tracker.api.upload_folder.side_effect = OSError("upload failed")
    monkeypatch.setattr(tracker, "recreate_metadata_card", Mock())
    monkeypatch.setattr(cli, "EvaluationTracker", Mock(return_value=tracker))

    run_cli(monkeypatch, tmp_path)
    tracker.api.upload_file.assert_called_once()
    tracker.api.upload_folder.assert_called_once()
