import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from lmms_eval import utils

PACKAGE_VERSION = "0.7.4"
INSTALLED_COMMIT = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture(autouse=True)
def git_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    if shutil.which("git") is None:
        pytest.skip("Git is required")
    for name in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_COMMON_DIR",
        "GIT_IMPLICIT_WORK_TREE",
        "GIT_CEILING_DIRECTORIES",
        "GIT_DISCOVERY_ACROSS_FILESYSTEM",
        "GIT_CONFIG_COUNT",
        "GIT_CONFIG_PARAMETERS",
        "GIT_INDEX_FILE",
        "GIT_TEST_ASSUME_DIFFERENT_OWNER",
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


def _point_utils_at_install(root: Path, monkeypatch: pytest.MonkeyPatch, direct_url: str | None = None) -> None:
    _point_utils_at(root, monkeypatch)
    metadata = root / f"lmms_eval-{PACKAGE_VERSION}.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(f"Name: lmms-eval\nVersion: {PACKAGE_VERSION}\n", encoding="utf-8")
    if direct_url is not None:
        (metadata / "direct_url.json").write_text(direct_url, encoding="utf-8")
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
    _point_utils_at_install(tmp_path / "site-packages", monkeypatch)
    if not git_on_path:
        monkeypatch.setenv("PATH", str(tmp_path))

    assert utils.get_lmms_eval_cache_version() == PACKAGE_VERSION
    assert utils.get_git_commit_hash() is None
    assert utils.get_git_branch_name() is None


@pytest.mark.parametrize(
    "commit",
    [INSTALLED_COMMIT, "0123456789abcdef" * 4, INSTALLED_COMMIT.upper()],
    ids=["sha1", "sha256", "uppercase-sha1"],
)
def test_git_url_install_uses_recorded_commit_before_generic_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, commit: str) -> None:
    origin = {"url": "file:///source", "vcs_info": {"vcs": "git", "commit_id": commit}}
    _point_utils_at_install(tmp_path / "site-packages", monkeypatch, json.dumps(origin))
    monkeypatch.setenv("GIT_COMMIT", "consumer-commit")
    monkeypatch.setenv("GITHUB_SHA", "consumer-sha")

    assert utils.get_git_commit_hash() == commit.lower()
    assert utils.get_lmms_eval_cache_version() == commit.lower()

    monkeypatch.setenv("LMMS_EVAL_GIT_COMMIT", "lmms-eval-override")
    assert utils.get_git_commit_hash() == "lmms-eval-override"
    assert utils.get_lmms_eval_cache_version() == "lmms-eval-override"


@pytest.mark.parametrize(
    "direct_url",
    [
        '{"url": "file:///source", "dir_info": {}}',
        '{"url": "file:///archive.whl", "archive_info": {}}',
        '{"vcs_info":',
        '["unexpected shape"]',
        '{"vcs_info": ["unexpected shape"]}',
        '{"vcs_info": {"commit_id": 123}}',
        '{"vcs_info": {"commit_id": "main"}}',
        '{"vcs_info": {"commit_id": "0123456789abcdef"}}',
    ],
    ids=["directory", "archive", "garbled", "non-object", "non-object-vcs-info", "non-string", "branch-name", "short-hash"],
)
def test_install_without_valid_direct_url_commit_uses_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, direct_url: str) -> None:
    _point_utils_at_install(tmp_path / "site-packages", monkeypatch, direct_url)

    assert utils.get_git_commit_hash() is None
    assert utils.get_lmms_eval_cache_version() == PACKAGE_VERSION


@pytest.mark.parametrize("override", ["GIT_DIR", "GIT_WORK_TREE"])
def test_install_ignores_git_discovery_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: str) -> None:
    project = tmp_path / "project"
    project_commit = _init_checkout(project)
    install = project / ".venv" / "site-packages"
    _point_utils_at_install(install, monkeypatch)
    monkeypatch.setenv(override, str(project / ".git" if override == "GIT_DIR" else install))
    assert Path(_git(install, "rev-parse", "--show-toplevel")).samefile(install)
    assert _git(install, "describe", "--always") == project_commit

    assert utils.get_git_commit_hash() is None
    assert utils.get_git_branch_name() is None
    assert utils.get_lmms_eval_cache_version() == PACKAGE_VERSION


def test_install_falls_back_when_git_root_cannot_be_compared(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "project"
    _init_checkout(project)
    _point_utils_at_install(project / ".venv" / "site-packages", monkeypatch)

    def inaccessible_path(self: Path, other_path: Path | str) -> bool:
        raise PermissionError("cannot stat Git root")

    monkeypatch.setattr(Path, "samefile", inaccessible_path)

    assert utils.get_git_commit_hash() is None
    assert utils.get_git_branch_name() is None
    assert utils.get_lmms_eval_cache_version() == PACKAGE_VERSION


@pytest.mark.parametrize(
    "git_config",
    [
        pytest.param({"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "safe.directory", "GIT_CONFIG_VALUE_0": "*"}, id="config-count"),
        pytest.param({"GIT_CONFIG_PARAMETERS": "'safe.directory'='*'"}, id="config-parameters"),
    ],
)
def test_checkout_honors_command_scope_safe_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, git_config: dict[str, str]) -> None:
    checkout = tmp_path / "checkout"
    commit = _init_checkout(checkout)
    _point_utils_at(checkout, monkeypatch)
    monkeypatch.setenv("GIT_TEST_ASSUME_DIFFERENT_OWNER", "1")
    result = subprocess.run(["git", "-C", str(checkout), "rev-parse", "--show-toplevel"], capture_output=True)
    if result.returncode == 0:
        pytest.skip("Git does not honor GIT_TEST_ASSUME_DIFFERENT_OWNER")

    for name, value in git_config.items():
        monkeypatch.setenv(name, value)
    assert _git(checkout, "describe", "--always") == commit
    assert utils.get_git_commit_hash() == commit
    assert utils.get_lmms_eval_cache_version() == commit
    assert utils.get_git_branch_name() == "test-checkout"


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
    monkeypatch.setenv("LMMS_EVAL_GIT_COMMIT", "lmms-eval-override")

    assert utils.get_git_commit_hash() == commit
    assert utils.get_lmms_eval_cache_version() == commit
    if layout != "worktree":
        assert utils.get_git_branch_name() == "test-checkout"
        assert utils.get_lmms_eval_version_string() == f"test-checkout@{commit[:8]}"
