"""Regression coverage for the metrics registered by the YouCook2 validation task."""

from collections.abc import Callable
from pathlib import Path

import pytest

from lmms_eval.utils import load_yaml_config

TASK_CONFIG = Path(__file__).resolve().parents[2] / "lmms_eval" / "tasks" / "youcook2" / "youcook2_val.yaml"


class _PretokenizedCaptions:
    def tokenize(self, captions: dict[int, list[dict[str, str]]]) -> dict[int, list[str]]:
        return {index: [item["caption"] for item in items] for index, items in captions.items()}


class _ScalarMeteor:
    def compute_score(self, gts: dict[int, list[str]], res: dict[int, list[str]]) -> tuple[float, list[float]]:
        return 0.42, [0.42] * len(gts)


@pytest.fixture
def score_metrics(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[[tuple[str, ...]], dict[str, float]]:
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    config = load_yaml_config(str(TASK_CONFIG))
    aggregations = {entry["metric"]: entry["aggregation"] for entry in config["metric_list"]}
    # Unequal segment counts distinguish a mean across videos from corpus or segment averaging.
    captions = [
        ("first", [0, 1], "pick the ends off the verdalago", "pick the ends off the plant"),
        ("first", [1, 2], "add salt to the bowl", "add salt to the bowl"),
        ("second", [0, 1], "stir the soup until smooth", "stir the soup"),
    ]
    results = [config["process_results"]({"youtube_id": video, "segment": segment, "sentence": reference}, [reply]) for video, segment, reference, reply in captions]

    def score(names: tuple[str, ...]) -> dict[str, float]:
        scores = {}
        for name in names:
            aggregate = aggregations[name]
            # The fixture captions are already tokenized. Stub the two Java-backed components.
            monkeypatch.setitem(aggregate.__globals__, "PTBTokenizer", _PretokenizedCaptions)
            monkeypatch.setitem(aggregate.__globals__, "Meteor", _ScalarMeteor)
            scores[name] = aggregate([row[name] for row in results])
        return scores

    return score


def test_youcook2_reports_each_bleu_order(score_metrics: Callable[[tuple[str, ...]], dict[str, float]]) -> None:
    # COCO Bleu(4) components averaged across the two video groups, scaled to 0–100.
    expected = {"Bleu_1": 71.1254, "Bleu_2": 70.6175, "Bleu_3": 69.9099, "Bleu_4": 43.9507}
    assert score_metrics(tuple(expected)) == pytest.approx(expected, abs=1e-4)


def test_youcook2_preserves_scalar_caption_metrics(score_metrics: Callable[[tuple[str, ...]], dict[str, float]]) -> None:
    expected = {"METEOR": 42.0, "ROUGE_L": 81.7157, "CIDEr": 435.4167}
    assert score_metrics(tuple(expected)) == pytest.approx(expected, abs=1e-4)
