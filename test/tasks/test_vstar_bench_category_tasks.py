"""Offline tests for the V*-Bench per-category tasks.

The hub dataset ``lmms-lab-encoder/vstar-bench`` is one parquet config that
holds both categories in a ``category`` column. These tests load the real task
yamls through ``ConfigurableTask`` and the real ``datasets.load_dataset``, with
only ``dataset_path`` swapped for a local copy of the hub repo layout (same
README ``configs`` block, same parquet schema).
"""

from pathlib import Path

import datasets
import pytest
from PIL import Image
from tenacity import wait_none

import lmms_eval.api.metrics  # noqa: F401  # Register metrics as the evaluator does.
from lmms_eval.api.task import ConfigurableTask
from lmms_eval.tasks.vstar_bench.utils import (
    vstar_direct_attributes_docs,
    vstar_relative_position_docs,
)
from lmms_eval.utils import load_yaml_config

TASK_DIR = Path(__file__).resolve().parents[2] / "lmms_eval" / "tasks" / "vstar_bench"

ROWS = [
    ("0", "direct_attributes", "A", "What is the material of the glove?\n(A) rubber\n(B) cotton\n(C) kevlar\n(D) leather"),
    ("1", "direct_attributes", "C", "What is the color of the dustpan?\n(A) purple\n(B) red\n(C) blue\n(D) white"),
    ("2", "direct_attributes", "B", "What is the color of the cup?\n(A) red\n(B) green\n(C) blue\n(D) white"),
    ("115", "relative_position", "A", "Is the telephone on the left or right side of the hand lamp?\n(A) right\n(B) left"),
    ("116", "relative_position", "B", "Is the red car on the left or right side of the police car?\n(A) left\n(B) right"),
]

CATEGORY_TASKS = [
    ("vstar_bench_direct_attributes.yaml", "direct_attributes"),
    ("vstar_bench_relative_position.yaml", "relative_position"),
    ("reasoning/vstar_bench_direct_attributes_reasoning.yaml", "direct_attributes"),
    ("reasoning/vstar_bench_relative_position_reasoning.yaml", "relative_position"),
]


HUB_README = """---
configs:
- config_name: default
  data_files:
  - split: test
    path: data/test-*
---
"""


@pytest.fixture
def dataset_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("LMMS_EVAL_DATASETS_CACHE", str(tmp_path / "datasets_cache"))
    # Fail fast instead of waiting 2s between the five download attempts.
    monkeypatch.setattr(ConfigurableTask.download.retry, "wait", wait_none())
    features = datasets.Features(
        {
            "image": datasets.Image(),
            "text": datasets.Value("string"),
            "category": datasets.Value("string"),
            "question_id": datasets.Value("string"),
            "label": datasets.Value("string"),
        }
    )
    columns = {
        "image": [Image.new("RGB", (2, 2), (index, 0, 0)) for index in range(len(ROWS))],
        "text": [row[3] for row in ROWS],
        "category": [row[1] for row in ROWS],
        "question_id": [row[0] for row in ROWS],
        "label": [row[2] for row in ROWS],
    }
    repo = tmp_path / "vstar-bench"
    (repo / "data").mkdir(parents=True)
    (repo / "README.md").write_text(HUB_README)
    datasets.Dataset.from_dict(columns, features=features).to_parquet(str(repo / "data" / "test-00000-of-00001.parquet"))
    return str(repo)


def load_task(yaml_name: str, dataset_dir: str) -> ConfigurableTask:
    config = load_yaml_config(str(TASK_DIR / yaml_name))
    config["dataset_path"] = dataset_dir
    return ConfigurableTask(config=config)


@pytest.mark.parametrize(("yaml_name", "category"), CATEGORY_TASKS)
def test_category_task_loads_only_its_category(dataset_dir: str, yaml_name: str, category: str) -> None:
    task = load_task(yaml_name, dataset_dir)
    expected = [row[0] for row in ROWS if row[1] == category]
    assert [doc["question_id"] for doc in task.eval_docs] == expected
    assert {doc["category"] for doc in task.eval_docs} == {category}


@pytest.mark.parametrize(("yaml_name", "category"), CATEGORY_TASKS)
def test_category_task_results_fill_its_configured_metrics(dataset_dir: str, yaml_name: str, category: str) -> None:
    task = load_task(yaml_name, dataset_dir)
    configured = {metric["metric"] for metric in task.config.metric_list}
    assert all(category in metric for metric in configured)
    for doc in task.eval_docs:
        assert configured <= set(task.process_results(doc, [doc["label"]]))


@pytest.mark.parametrize(("yaml_name", "category"), CATEGORY_TASKS[:2])
def test_category_task_scores_well_formed_letter_replies(dataset_dir: str, yaml_name: str, category: str) -> None:
    task = load_task(yaml_name, dataset_dir)
    (metric,) = [metric["metric"] for metric in task.config.metric_list]
    aggregate = task.aggregation()[metric]
    first, *rest = task.eval_docs
    replies = [(first, "X"), *[(doc, f"{doc['label']}.") for doc in rest]]
    results = [task.process_results(doc, [reply])[metric] for doc, reply in replies]
    assert [result["score"] for result in results] == [0.0] + [1.0] * len(rest)
    assert aggregate(results) == pytest.approx(100.0 * len(rest) / len(replies))


@pytest.mark.parametrize(("yaml_name", "category"), CATEGORY_TASKS[2:])
def test_reasoning_category_task_scores_well_formed_replies(dataset_dir: str, yaml_name: str, category: str) -> None:
    task = load_task(yaml_name, dataset_dir)
    for doc in task.eval_docs:
        result = task.process_results(doc, [f"<think>Looking at the image.</think><answer>{doc['label']}</answer>"])
        assert (result[f"vstar_{category}_acc_score"], result[f"vstar_{category}_format_score"]) == (1.0, 1.0)


@pytest.mark.parametrize("yaml_name", ["vstar_bench.yaml", "reasoning/vstar_bench_reasoning.yaml"])
def test_full_benchmark_still_loads_every_question(dataset_dir: str, yaml_name: str) -> None:
    task = load_task(yaml_name, dataset_dir)
    assert [doc["question_id"] for doc in task.eval_docs] == [row[0] for row in ROWS]


@pytest.mark.parametrize("category_docs", [vstar_direct_attributes_docs, vstar_relative_position_docs])
def test_renamed_category_is_reported_by_name(category_docs) -> None:
    renamed = datasets.Dataset.from_dict({"category": ["position", "attributes"]})
    with pytest.raises(ValueError, match=r"no question with category .*\['attributes', 'position'\]"):
        category_docs(renamed)
