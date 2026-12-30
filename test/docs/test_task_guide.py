"""Check the task guide examples without importing a model or downloading the dataset."""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def _task_and_examples(task_file: str) -> tuple[dict, list[dict]]:
    guide = (ROOT / "docs/guides/task_guide.md").read_text(encoding="utf-8")
    source = (ROOT / "lmms_eval/tasks" / task_file).read_text(encoding="utf-8")
    # BaseLoader reads !function references as strings rather than executing them.
    task = yaml.load(source, Loader=yaml.BaseLoader)
    blocks = re.findall(r"```yaml\n(.*?)\n```", guide, re.DOTALL)
    configs = [yaml.load(block, Loader=yaml.BaseLoader) for block in blocks if "task:" in block]
    examples = [config for config in configs if config.get("task") == task["task"]]
    assert examples, task["task"]
    return task, examples


def test_mme_example_uses_the_bundled_dataset_and_hooks() -> None:
    task, examples = _task_and_examples("mme/mme.yaml")
    for example in examples:
        for key in ("doc_to_visual", "doc_to_text", "doc_to_messages", "process_results", "dataset_path"):
            assert example.get(key) == task.get(key), key


def test_mme_example_shows_only_values_of_the_bundled_yaml() -> None:
    # The example may list fewer model prompts, but each value it shows (metrics, generation settings, prompts) must match.
    task, examples = _task_and_examples("mme/mme.yaml")
    for example in examples:
        for key, value in example.items():
            if key == "lmms_eval_specific_kwargs":
                for model, kwargs in value.items():
                    assert kwargs == task[key].get(model), model
            else:
                assert value == task.get(key), key


@pytest.mark.parametrize("task_file", ["air_bench/air_bench_chat_speech.yaml", "seedbench/seedbench_ppl.yaml"])
def test_audio_and_ppl_examples_match_the_bundled_tasks(task_file: str) -> None:
    task, examples = _task_and_examples(task_file)
    for example in examples:
        assert example == task
