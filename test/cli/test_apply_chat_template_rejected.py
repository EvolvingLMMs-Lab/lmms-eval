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


def test_no_builtin_model_defines_apply_chat_template():
    # The rejection assumes this. If a model ever defines a public apply_chat_template, the flag
    # needs to be accepted for that model again, so this test must be revisited.
    import ast
    import pathlib

    models_dir = pathlib.Path(cli.__file__).parent / "models"
    offenders = []
    for path in models_dir.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            defines_method = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "apply_chat_template"
            sets_attribute = isinstance(node, ast.Attribute) and node.attr == "apply_chat_template" and isinstance(node.ctx, ast.Store)
            if defines_method or sets_attribute:
                offenders.append(f"{path.relative_to(models_dir)}:{node.lineno}")
    assert offenders == []
