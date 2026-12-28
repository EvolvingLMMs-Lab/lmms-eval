"""Every `!function <module>.<name>` in a task YAML must resolve statically.

`lmms_eval.utils.import_function` loads `<yaml dir>/<module>.py` and does `getattr(module, name)`,
so a name that is only defined in a parent task's utils.py fails at task load with AttributeError.
The check parses the module with `ast` (no import, no network, no dataset).
"""

import ast
import re
from functools import lru_cache
from pathlib import Path

import pytest

TASKS_DIR = Path(__file__).resolve().parents[2] / "lmms_eval" / "tasks"
_FUNCTION_REF = re.compile(r"!function\s+([\w.]+)\.(\w+)")
# Without the tag, `doc_to_target: utils.name` is plain text, and every sample logs that text as its target.
_UNTAGGED_REF = re.compile(r"""^(?:doc_to_\w+|process_\w+):\s*["']?utils\.\w+""", re.MULTILINE)

# YAMLs that already fail to load on main, outside the PRs that added this test. Fix the YAML or the
# module, then delete the entry (the strict xfail turns an unexpected pass into a failure).
KNOWN_BROKEN = {
    "longvideobench/random_choice/longvideobench_random_choice.yaml": "doc_to_visual / doc_to_text names are missing, and the variant shuffles `option_0` while the parent reads `option0`",
    "videomme/number_option/videomme_number_option.yaml": "videomme_aggregate_results is not imported",
    **{
        f"videommmu/{variant}/{subtask}.yaml": "videommmu_doc_to_visual is not imported, and the variant answer format differs from the parent prompt"
        for variant in ("random_choice", "number_option", "gt_none_option")
        for subtask in ("adaptation", "comprehension", "perception")
    },
}


@lru_cache(maxsize=None)
def _module_names(path):
    """Return (names bound at module level, names cannot be listed statically) for a python file.

    A star import or a `globals()[...] = ...` assignment (tempcore/utils.py) binds names we cannot list.
    """
    names, star = set(), False
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name == "*":
                    star = True
                names.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Call) and getattr(target.value.func, "id", "") == "globals":
                    star = True
                for sub in ast.walk(target):
                    if isinstance(sub, ast.Name):
                        names.add(sub.id)
    return frozenset(names), star


def _unresolved(yaml_path):
    problems = []
    for line in yaml_path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("#"):
            continue
        for module, name in _FUNCTION_REF.findall(line.split(" #")[0]):
            module_path = yaml_path.parent / f"{module}.py"
            if not module_path.exists():
                # import_function falls back to an absolute module import (lmms_eval.tasks.<task>.utils)
                module_path = TASKS_DIR.parents[1] / (module.replace(".", "/") + ".py")
            if not module_path.exists():
                problems.append(f"{module}.{name}: module file not found")
                continue
            names, star = _module_names(module_path)
            if name not in names and not star:
                problems.append(f"{module}.{name}: not defined or imported in {module_path.name}")
    return problems


def _case(yaml_path):
    rel = yaml_path.relative_to(TASKS_DIR).as_posix()
    marks = [pytest.mark.xfail(reason=KNOWN_BROKEN[rel], strict=True)] if rel in KNOWN_BROKEN else []
    return pytest.param(yaml_path, id=rel, marks=marks)


_YAMLS = sorted(p for p in TASKS_DIR.rglob("*.yaml") if "!function" in p.read_text(encoding="utf-8"))


@pytest.mark.parametrize("yaml_path", [_case(p) for p in _YAMLS])
def test_function_refs_resolve(yaml_path):
    assert not _unresolved(yaml_path)


def test_resolver_flags_missing_name(tmp_path):
    (tmp_path / "utils.py").write_text("from os.path import join\n\ndef present(doc):\n    return doc\n")
    ok = tmp_path / "ok.yaml"
    ok.write_text("doc_to_text: !function utils.present\nprocess_results: !function utils.join\n# doc_to_target: !function utils.gone\n")
    bad = tmp_path / "bad.yaml"
    bad.write_text("doc_to_text: !function utils.missing\n")
    assert _unresolved(ok) == []
    assert len(_unresolved(bad)) == 1


def test_function_refs_carry_the_function_tag():
    files = [p for p in TASKS_DIR.rglob("*yaml") if p.is_file()]
    untagged = [p.relative_to(TASKS_DIR).as_posix() for p in files if _UNTAGGED_REF.search(p.read_text(encoding="utf-8"))]
    assert files and not untagged
