"""Every `--model` in the run examples guide must name a model that the CLI can load.

The check reads source files only. It does not import a model, so no optional
dependency is needed.
"""

import ast
import importlib.util
import re
from pathlib import Path

import pytest

from lmms_eval.models import MODEL_REGISTRY_V2

ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "docs" / "getting-started" / "run_examples.md"
GUIDE_TEXT = GUIDE.read_text()
MODEL_NAMES = sorted(set(re.findall(r"--model\s+(\w+)", GUIDE_TEXT)))
# Packages the guide tells the reader to copy into the tree by hand.
MANUAL_PACKAGES = {"lmms_eval.models.aurora_xtuner": "lmms_eval/models/aurora_xtuner"}


def _first_party_import_targets(source: str):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and node.module.split(".")[0] == "lmms_eval":
            yield node.module
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "lmms_eval":
                    yield alias.name


def _module_exists(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def test_guide_lists_models():
    assert MODEL_NAMES


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_guide_model_resolves_to_existing_wrapper(name):
    class_path = MODEL_REGISTRY_V2.resolve(name).class_path
    module_name, class_name = class_path.rsplit(".", 1)
    assert _module_exists(module_name), f"{name}: module {module_name} does not exist"
    source = Path(importlib.util.find_spec(module_name).origin).read_text()
    assert any(isinstance(node, ast.ClassDef) and node.name == class_name for node in ast.parse(source).body), f"{name}: {class_name} is not defined in {module_name}"
    missing = [target for target in _first_party_import_targets(source) if not _module_exists(target) and not target.startswith(tuple(MANUAL_PACKAGES))]
    assert not missing, f"{name}: {module_name} imports missing modules {missing}"


@pytest.mark.parametrize("path", MANUAL_PACKAGES.values())
def test_guide_names_the_directory_the_wrapper_imports(path):
    assert path in GUIDE_TEXT
