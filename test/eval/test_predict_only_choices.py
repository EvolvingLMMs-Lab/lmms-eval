"""--predict_only must not score tasks whose target only their own process_results can read."""

import datasets
import pytest

import lmms_eval.api.metrics  # noqa: F401  (registers "mean" and "bypass")
from lmms_eval.api.task import ConfigurableTask

ROW = {"question": "Which layer does TCP belong to?", "options": ["Link", "Network", "Transport", "Session"], "answer": "C"}


def _score(doc, results):
    return {"accuracy": float(results[0] == doc["answer"])}


class _LocalTask(ConfigurableTask):
    def download(self, dataset_kwargs=None):
        self.dataset = datasets.DatasetDict({"test": datasets.Dataset.from_list([ROW])})
        self.dataset_no_image = self.dataset


@pytest.fixture
def task():
    return _LocalTask(
        config={
            "task": "letter_target",
            "dataset_path": "unused",
            "test_split": "test",
            "output_type": "generate_until",
            "doc_to_text": "question",
            "doc_to_choice": "options",
            "doc_to_target": "answer",
            "process_results": _score,
            "metric_list": [{"metric": "accuracy", "aggregation": "mean", "higher_is_better": True}],
        },
        model_name="dummy",
    )


def test_letter_target_is_scored_by_the_task(task):
    assert task.process_results(ROW, ["C"]) == {"accuracy": 1.0}


def test_predict_only_keeps_the_reply_and_scores_nothing(task):
    task.override_metric(metric_name="bypass")
    assert task.process_results(ROW, [" C "]) == {"bypass": ["C"]}
