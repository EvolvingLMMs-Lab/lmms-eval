"""Values in a --config file must mean the same as on the command line."""

import argparse
import sys
from pathlib import Path

import pytest
import yaml

import lmms_eval.__main__ as cli

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeAccelerator:
    def __init__(self, *args, **kwargs):
        self.is_main_process = True
        self.state = self

    def wait_for_everyone(self):
        pass

    def destroy_process_group(self):
        pass


def _resolved_args(monkeypatch, *flags) -> argparse.Namespace:
    resolved = []

    def record(args):
        resolved.append(args)
        return None, None, False

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(sys, "argv", ["lmms_eval", *flags])
    monkeypatch.setattr(cli, "Accelerator", _FakeAccelerator)
    monkeypatch.setattr(cli, "cli_evaluate_single", record)
    cli.cli_evaluate()
    return resolved[0]


@pytest.mark.parametrize(
    "key, value",
    [
        ("seed", "42,42,42,42"),
        ("seed", "0,None,8,52"),
        ("seed", 42),
        ("limit", "8"),
        ("limit", 0.5),
        ("num_fewshot", "3"),
        ("batch_size", 4),
        ("use_cache", "./cache"),
    ],
)
def test_config_value_is_converted_like_the_flag(monkeypatch, tmp_path, key, value):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"model": "dummy", "tasks": "dummy", key: value}))

    from_config = getattr(_resolved_args(monkeypatch, "--config", str(path)), key)
    from_flag = getattr(_resolved_args(monkeypatch, "--model", "dummy", "--tasks", "dummy", f"--{key}", str(value)), key)

    assert (from_config, type(from_config)) == (from_flag, type(from_flag))


def test_seed_of_the_shipped_example_config(monkeypatch):
    monkeypatch.setenv("HF_HOME", "unused")
    monkeypatch.setenv("HF_HUB_ENABLE_HF_TRANSFER", "unused")

    args = _resolved_args(monkeypatch, "--config", str(REPO_ROOT / "configs" / "example_local.yaml"))

    assert args.seed == [42, 42, 42, 42]


def test_values_without_a_string_form_are_kept(monkeypatch, tmp_path):
    config = {"model": "dummy", "tasks": "dummy", "seed": [1, 2, 3, 4], "limit": None, "log_samples": True, "cache_requests": True}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))

    args = _resolved_args(monkeypatch, "--config", str(path))

    assert {key: getattr(args, key) for key in config} == config


def test_invalid_config_value_names_the_key(monkeypatch, tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"model": "dummy", "tasks": "dummy", "num_fewshot": "many"}))

    with pytest.raises(ValueError, match="Invalid value for 'num_fewshot' in config file: 'many'"):
        _resolved_args(monkeypatch, "--config", str(path))
