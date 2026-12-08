"""Offline tests for SalBench P3/O3 category metrics, built from the task yaml files."""

from pathlib import Path

import datasets
import pytest

import lmms_eval.api.metrics  # noqa: F401  # Register metrics as the evaluator does.
from lmms_eval.api.task import ConfigurableTask
from lmms_eval.evaluator_utils import TaskOutput
from lmms_eval.tasks.salbench import utils
from lmms_eval.utils import load_yaml_config

TASK_DIR = Path(__file__).resolve().parents[2] / "lmms_eval" / "tasks" / "salbench"

# (gold answer, model reply). Per category: color/focus/shape/location are found
# (P=R=F1=1), pattern is missed (0), orientation and size never occur (0).
ROWS = [
    ("focus, shape", "focus, shape"),
    ("color", "color"),
    ("location, pattern", "location"),
]


def build_task(monkeypatch: pytest.MonkeyPatch, yaml_name: str, pairs: list[tuple[str, str]] = ROWS) -> ConfigurableTask:
    rows = [{"image_id": str(i), "question": "Which properties stand out?", "answer": gold, "image": None} for i, (gold, _) in enumerate(pairs)]

    def download(task: ConfigurableTask, dataset_kwargs: dict | None) -> None:
        task.dataset = datasets.DatasetDict({"test": datasets.Dataset.from_list(rows)})
        task.dataset_no_image = task.dataset

    monkeypatch.setattr(ConfigurableTask, "download", download)
    return ConfigurableTask(config=load_yaml_config(str(TASK_DIR / yaml_name)))


def aggregate(task: ConfigurableTask, task_name: str, replies: list[str]) -> dict[str, float]:
    """Score replies with the task's process_results and aggregate them the way the evaluator does."""
    output = TaskOutput.from_taskdict(task_name, task)
    for doc, reply in zip(task.eval_docs, replies):
        for metric, value in task.process_results(doc, [reply]).items():
            output.sample_metrics[(metric, "none")].append(value)
    output.calculate_aggregate_metric(bootstrap_iters=0)
    return {key.split(",")[0]: value for key, value in output.agg_metrics.items()}


@pytest.mark.parametrize("yaml_name", ["o3.yaml", "o3_box.yaml", "o3_box_img.yaml"])
def test_o3_all_category_metrics_average_all_seven_categories(monkeypatch: pytest.MonkeyPatch, yaml_name: str) -> None:
    task = build_task(monkeypatch, yaml_name)
    metrics = aggregate(task, yaml_name.removesuffix(".yaml"), [reply for _, reply in ROWS])

    # 4 of the 7 O3 categories score 1; the P3 subset (orientation, color, size) would give 1/3.
    for name in ["all_cat_precision", "all_cat_recall", "all_cat_f1"]:
        assert metrics[name] == pytest.approx(4 / 7, abs=1e-6), name


@pytest.mark.parametrize("yaml_name", ["o3.yaml", "o3_box.yaml", "o3_box_img.yaml"])
def test_o3_all_category_f1_is_the_mean_of_the_seven_category_f1s(monkeypatch: pytest.MonkeyPatch, yaml_name: str) -> None:
    task = build_task(monkeypatch, yaml_name)
    replies = ["focus", "color, size", "pattern, orientation"]
    metrics = aggregate(task, yaml_name.removesuffix(".yaml"), replies)

    cat_preds = [task.process_results(doc, [reply])["all_cat_f1"]["pred"] for doc, reply in zip(task.eval_docs, replies)]
    per_category = [utils.aggregate_per_category_f1([{"pred": pred[cat]} for pred in cat_preds]) for cat in utils.O3_CATEGORIES]
    assert len(per_category) == 7
    assert metrics["all_cat_f1"] == pytest.approx(sum(per_category) / 7)


@pytest.mark.parametrize("yaml_name", ["o3.yaml", "o3_box.yaml", "o3_box_img.yaml"])
def test_o3_exact_answers_keep_full_scores(monkeypatch: pytest.MonkeyPatch, yaml_name: str) -> None:
    task = build_task(monkeypatch, yaml_name)
    replies = ["[Focus, Shape]", "color", "pattern, location"]
    metrics = aggregate(task, yaml_name.removesuffix(".yaml"), replies)

    for name in ["exact_match", "sample_precision", "sample_recall", "sample_f1", "color_f1"]:
        assert metrics[name] == pytest.approx(1.0, abs=1e-6), name
    # Orientation and size never occur in gold or reply, so they still count as 0 in the mean.
    assert metrics["all_cat_f1"] == pytest.approx(5 / 7, abs=1e-6)


def test_p3_all_category_metrics_still_average_three_categories(monkeypatch: pytest.MonkeyPatch) -> None:
    pairs = [("orientation", "orientation"), ("color, size", "color")]
    task = build_task(monkeypatch, "p3.yaml", pairs)
    metrics = aggregate(task, "p3", [reply for _, reply in pairs])

    # orientation 1, color 1, size 0.
    assert metrics["all_cat_f1"] == pytest.approx(2 / 3, abs=1e-6)
    assert metrics["all_cat_recall"] == pytest.approx(2 / 3, abs=1e-6)
    assert metrics["exact_match"] == pytest.approx(0.5)
