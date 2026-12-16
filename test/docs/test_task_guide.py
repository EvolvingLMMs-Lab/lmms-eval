"""Check the MME example without importing a model or downloading the dataset."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _mme_task_and_examples():
    guide = (ROOT / "docs/guides/task_guide.md").read_text(encoding="utf-8")
    source = (ROOT / "lmms_eval/tasks/mme/mme.yaml").read_text(encoding="utf-8")
    # BaseLoader reads !function references as strings rather than executing them.
    task = yaml.load(source, Loader=yaml.BaseLoader)
    blocks = re.findall(r"```yaml\n(.*?)\n```", guide, re.DOTALL)
    configs = [yaml.load(block, Loader=yaml.BaseLoader) for block in blocks if "dataset_path:" in block]
    examples = [config for config in configs if config.get("task") == "mme"]
    assert examples
    return task, examples


def test_mme_example_uses_the_bundled_dataset_and_hooks() -> None:
    task, examples = _mme_task_and_examples()
    for example in examples:
        for key in ("doc_to_visual", "doc_to_text", "doc_to_messages", "process_results", "dataset_path"):
            assert example.get(key) == task.get(key), key


def test_mme_example_shows_only_values_of_the_bundled_yaml() -> None:
    # The example may list fewer model prompts, but each value it shows (metrics, generation settings, prompts) must match.
    task, examples = _mme_task_and_examples()
    for example in examples:
        for key, value in example.items():
            if key == "lmms_eval_specific_kwargs":
                for model, kwargs in value.items():
                    assert kwargs == task[key].get(model), model
            else:
                assert value == task.get(key), key
