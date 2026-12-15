"""--apply_chat_template and --fewshot_as_multiturn stop the run before a model loads.

No lmms-eval model provides the ``apply_chat_template`` / ``chat_template`` attributes the
option reads, so it used to crash with an AttributeError only after the model was loaded.
"""

import sys

import pytest

import lmms_eval.__main__ as cli
from lmms_eval import evaluator


class _Untouchable:
    """Fails the test if the code under test gets as far as using it."""

    def __init__(self, *args, **kwargs):
        raise AssertionError("reached past the apply_chat_template check")


class _TaskManager:
    def __init__(self, *args, **kwargs):
        pass

    def match_tasks(self, task_list):
        return task_list


def _cli_args(monkeypatch, *flags):
    monkeypatch.setattr(sys, "argv", ["lmms_eval", "--model", "openai", "--tasks", "gsm8k", "--num_fewshot", "5", *flags])
    _, args = cli.parse_eval_args()
    return args


@pytest.mark.parametrize("flags", [("--apply_chat_template",), ("--fewshot_as_multiturn",), ("--apply_chat_template", "--fewshot_as_multiturn")])
def test_cli_rejects_the_flags_before_evaluating(monkeypatch, flags):
    args = _cli_args(monkeypatch, *flags)
    monkeypatch.setattr(cli, "TaskManager", _TaskManager)
    monkeypatch.setattr(cli.evaluator, "simple_evaluate", _Untouchable)

    with pytest.raises(ValueError, match="apply_chat_template .* is not supported"):
        cli.cli_evaluate_single(args)


def test_cli_without_the_flags_reaches_simple_evaluate(monkeypatch):
    args = _cli_args(monkeypatch)
    monkeypatch.setattr(cli, "TaskManager", _TaskManager)
    monkeypatch.setattr(cli.evaluator, "simple_evaluate", _Untouchable)

    with pytest.raises(AssertionError, match="reached past"):
        cli.cli_evaluate_single(args)


def test_simple_evaluate_rejects_it_before_loading_the_model(monkeypatch):
    monkeypatch.setattr(evaluator.models, "get_model", _Untouchable)

    with pytest.raises(ValueError, match="apply_chat_template .* is not supported"):
        evaluator.simple_evaluate(model="openai", tasks=["gsm8k"], apply_chat_template=True)


def test_evaluate_rejects_it_before_building_requests():
    with pytest.raises(ValueError, match="apply_chat_template .* is not supported"):
        evaluator.evaluate(lm=_Untouchable, task_dict={}, apply_chat_template=True)
