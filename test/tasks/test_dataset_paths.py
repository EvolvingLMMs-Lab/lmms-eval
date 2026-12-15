"""Every task's ``dataset_path`` must be something ``datasets.load_dataset`` can still resolve.

``huggingface_hub`` rejects a Hub repository id without a namespace ("Repository id must be
'namespace/name'"), so the old canonical names such as ``gsm8k`` or ``hellaswag`` fail to load.
"""

import re
from pathlib import Path

import pytest

TASKS_DIR = Path(__file__).resolve().parents[2] / "lmms_eval" / "tasks"

# Packaged builders that load_dataset accepts by name, with data_files given separately.
PACKAGED_BUILDERS = {"arrow", "audiofolder", "csv", "imagefolder", "json", "pandas", "parquet", "sql", "text", "videofolder", "webdataset", "xml"}

DATASET_PATH = re.compile(r"^dataset_path:\s*['\"]?([^'\"\s#]+)", re.MULTILINE)
CUSTOM_CLASS = re.compile(r"^class:", re.MULTILINE)


def _task_configs():
    for path in sorted(TASKS_DIR.rglob("*")):
        # Templates are extensionless (``_default_template_yaml``, ``_default_yaml_template``, ``_o3_default``), so take every file without a suffix too.
        if path.is_file() and (path.suffix in {".yaml", ".yml"} or "." not in path.name):
            yield path


def _bare_dataset_paths():
    bare = []
    for path in _task_configs():
        text = path.read_text(encoding="utf-8")
        match = DATASET_PATH.search(text)
        if match is None or CUSTOM_CLASS.search(text):  # a custom task class loads its own data
            continue
        value = match.group(1)
        if "/" not in value and "\\" not in value and value not in PACKAGED_BUILDERS:
            bare.append(f"{path.relative_to(TASKS_DIR).as_posix()}: {value}")
    return bare


def test_no_task_uses_a_hub_id_without_a_namespace():
    assert _bare_dataset_paths() == []


@pytest.mark.parametrize(
    ("config", "repo"),
    [("gsm8k/gsm8k.yaml", "openai/gsm8k"), ("gsm8k/gsm8k-cot.yaml", "openai/gsm8k"), ("gsm8k/gsm8k-cot-llama.yaml", "openai/gsm8k"), ("gsm8k/gsm8k-cot-zeroshot.yaml", "openai/gsm8k"), ("hellaswag/hellaswag.yaml", "Rowan/hellaswag")],
)
def test_renamed_tasks_point_at_the_namespaced_repo(config, repo):
    assert DATASET_PATH.search((TASKS_DIR / config).read_text(encoding="utf-8")).group(1) == repo
