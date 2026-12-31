"""The env section of a --config file expands ${VAR} and ${VAR:-default}, as documented."""

import os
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


@pytest.fixture
def run_config(monkeypatch):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(cli, "Accelerator", _FakeAccelerator)
    monkeypatch.setattr(cli, "cli_evaluate_single", lambda args: (None, None, False))

    def run(path):
        monkeypatch.setattr(sys, "argv", ["lmms_eval", "--config", str(path)])
        cli.cli_evaluate()

    return run


@pytest.mark.parametrize(
    "current, value, expected",
    [
        (None, "${LMMS_TEST_VAR:-/data/cache}", "/data/cache"),
        ("", "${LMMS_TEST_VAR:-/data/cache}", "/data/cache"),
        ("/mnt/hf", "${LMMS_TEST_VAR:-/data/cache}", "/mnt/hf"),
        (None, "${LMMS_TEST_VAR:-$LMMS_TEST_ROOT/hf}/hub", "/root-dir/hf/hub"),
        (None, "${LMMS_TEST_VAR:-}", ""),
        ("a$LMMS_TEST_ROOT", "${LMMS_TEST_VAR:-x}", "a$LMMS_TEST_ROOT"),
        ("/mnt/hf", "${LMMS_TEST_VAR}/hub", "/mnt/hf/hub"),
        ("/mnt/hf", "plain", "plain"),
    ],
)
def test_env_value(monkeypatch, tmp_path, run_config, current, value, expected):
    monkeypatch.setenv("LMMS_TEST_ROOT", "/root-dir")
    monkeypatch.setenv("LMMS_TEST_RESULT", "before")
    if current is None:
        monkeypatch.delenv("LMMS_TEST_VAR", raising=False)
    else:
        monkeypatch.setenv("LMMS_TEST_VAR", current)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"env": {"LMMS_TEST_RESULT": value}, "model": "dummy", "tasks": "dummy"}))

    run_config(path)

    assert os.environ["LMMS_TEST_RESULT"] == expected


def test_shipped_example_config_keeps_hf_home(monkeypatch, run_config):
    monkeypatch.setenv("HF_HOME", "/mnt/hf")
    monkeypatch.setenv("HF_HUB_ENABLE_HF_TRANSFER", "unused")

    run_config(REPO_ROOT / "configs" / "example_local.yaml")

    assert os.environ["HF_HOME"] == "/mnt/hf"
