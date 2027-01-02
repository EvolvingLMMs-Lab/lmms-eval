"""The startup log must not print HF_TOKEN, which the CLI adds to the tracker arguments."""

import sys

from loguru import logger

import lmms_eval.__main__ as cli

TOKEN = "hf_" + "a1B2" * 8


class _TaskManager:
    def __init__(self, *args, **kwargs):
        pass


class _Stop(Exception):
    """Ends the run once the tracker has been created."""


def test_token_reaches_the_tracker_but_not_the_log(monkeypatch, tmp_path):
    received = {}

    def tracker(**kwargs):
        received.update(kwargs)
        raise _Stop

    monkeypatch.setenv("HF_TOKEN", TOKEN)
    monkeypatch.setattr(sys, "argv", ["lmms_eval", "--model", "openai", "--tasks", "gsm8k", "--output_path", str(tmp_path)])
    monkeypatch.setattr(cli, "TaskManager", _TaskManager)
    monkeypatch.setattr(cli, "EvaluationTracker", tracker)
    _, args = cli.parse_eval_args()

    lines = []
    sink = logger.add(lines.append, level="DEBUG")
    try:
        cli.cli_evaluate_single(args)
    except _Stop:
        pass
    finally:
        logger.remove(sink)

    log = "".join(lines)
    assert received["token"] == TOKEN
    assert TOKEN not in log
    assert "Evaluation tracker args" in log and "output_path" in log
