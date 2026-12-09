import os
import shutil
import subprocess
from pathlib import Path

import pytest

from lmms_eval import utils

PACKAGE_VERSION = "0.7.4"


@pytest.fixture(autouse=True)
def git_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    if shutil.which("git") is None:
        pytest.skip("Git is required")
    for name in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_COMMON_DIR",
        "GIT_CEILING_DIRECTORIES",
        "GIT_INDEX_FILE",
        "LMMS_EVAL_GIT_COMMIT",
        "GIT_COMMIT",
        "GITHUB_SHA",
        "LMMS_EVAL_GIT_BRANCH",
        "GIT_BRANCH",
        "BRANCH_NAME",
        "GITHUB_REF_NAME",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def _init_checkout(root: Path) -> str:
    root.mkdir()
    _git(root, "init", "-q", "-b", "test-checkout")
    _git(root, "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "Initial commit", "--allow-empty")
    return _git(root, "describe", "--always")


def _point_utils_at(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module_file = root / "lmms_eval" / "utils.py"
    module_file.parent.mkdir(parents=True, exist_ok=True)
    module_file.touch()
    monkeypatch.setattr(utils, "__file__", str(module_file))


def _point_utils_at_install(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _point_utils_at(root, monkeypatch)
    metadata = root / f"lmms_eval-{PACKAGE_VERSION}.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(f"Name: lmms-eval\nVersion: {PACKAGE_VERSION}\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(root))


def test_wheel_inside_unrelated_git_project_uses_package_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "project"
    _init_checkout(project)
    _point_utils_at_install(project / ".venv" / "lib" / "python3.12" / "site-packages", monkeypatch)

    assert utils.get_lmms_eval_cache_version() == PACKAGE_VERSION
    assert utils.get_git_commit_hash() is None
    assert utils.get_git_branch_name() is None
    assert utils.get_lmms_eval_version_string() == "unknown@unknown"

    monkeypatch.setenv("LMMS_EVAL_GIT_COMMIT", "fallback-commit")
    monkeypatch.setenv("LMMS_EVAL_GIT_BRANCH", "fallback-branch")
    assert utils.get_lmms_eval_cache_version() == "fallback-commit"
    assert utils.get_git_commit_hash() == "fallback-commit"
    assert utils.get_git_branch_name() == "fallback-branch"


@pytest.mark.parametrize("git_on_path", [True, False], ids=["no-repository", "no-git-executable"])
def test_wheel_without_git_uses_package_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, git_on_path: bool) -> None:
    # Stop Git discovery even when pytest's basetemp lives inside a checkout.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.resolve()))
    _point_utils_at_install(tmp_path / "site-packages", monkeypatch)
    if not git_on_path:
        monkeypatch.setenv("PATH", str(tmp_path))

    assert utils.get_lmms_eval_cache_version() == PACKAGE_VERSION
    assert utils.get_git_commit_hash() is None
    assert utils.get_git_branch_name() is None


@pytest.mark.parametrize("layout", ["checkout", "worktree", "symlink"])
def test_lmms_eval_checkout_uses_its_git_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str) -> None:
    checkout = tmp_path / "checkout"
    commit = _init_checkout(checkout)
    if layout == "worktree":
        worktree = tmp_path / "worktree"
        _git(checkout, "worktree", "add", "-q", "--detach", str(worktree))
        checkout = worktree
    elif layout == "symlink":
        link = tmp_path / "symlink"
        link.symlink_to(checkout, target_is_directory=True)
        checkout = link
    _point_utils_at(checkout, monkeypatch)

    assert utils.get_git_commit_hash() == commit
    assert utils.get_lmms_eval_cache_version() == commit
    if layout != "worktree":
        assert utils.get_git_branch_name() == "test-checkout"
        assert utils.get_lmms_eval_version_string() == f"test-checkout@{commit[:8]}"
