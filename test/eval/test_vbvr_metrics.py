"""Split and category statistics must use only the samples of that split or category."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from lmms_eval.baselines.comparison import compare_with_baseline, paired_key
from lmms_eval.evaluator_utils import TaskOutput
from lmms_eval.tasks.vbvr import utils

# One real VBVR task per (category, split) pair used below.
ABSTRACTION_IN = "G-29_chart_extreme_with_data_data-generator"
PERCEPTION_OUT = "G-136_locate_point_in_overlapping_area_data-generator"
METRICS = ("overall", "in_domain", "out_of_domain", "abstraction", "knowledge", "perception", "spatiality", "transformation")
AGGREGATIONS = {f"vbvr_{metric}": getattr(utils, f"vbvr_aggregate_{metric}") for metric in METRICS}


@pytest.fixture(autouse=True)
def _rule_scores(monkeypatch, tmp_path):
    """Replace the rule-based video evaluator: the generated "video" file holds its score."""

    class _Evaluator:
        def evaluate(self, eval_info, task_specific_only=True):
            with open(eval_info["video_path"], encoding="utf-8") as handle:
                return {"score": float(handle.read())}

    monkeypatch.setattr(utils, "get_evaluator", lambda task_name: _Evaluator())
    monkeypatch.setattr(utils, "_gt_root", lambda: str(tmp_path))
    for score in (0, 1):
        (tmp_path / f"{score}.mp4").write_text(str(score), encoding="utf-8")
    return tmp_path


def _record(tmp_path, task_name: str, correct: bool, index: int = 0) -> dict:
    file_split = "Out-of-Domain_50" if utils.get_split(task_name) == "Out_of_Domain" else "In-Domain_50"
    doc = {"first_frame_path": f"{file_split}/{task_name}/{index:05d}/first_frame.png", "prompt": "p"}
    return utils.vbvr_process_results(doc, [json.dumps({"text": "", "videos": [str(tmp_path / f"{int(correct)}.mp4")]})])


def _aggregate(records: list[dict]) -> TaskOutput:
    task = SimpleNamespace(aggregation=lambda: AGGREGATIONS, higher_is_better=lambda: {m: True for m in AGGREGATIONS}, args=None)
    output = TaskOutput(task=task, task_name="vbvr", task_config={})
    for record in records:
        for metric, item in record.items():
            output.sample_metrics[(metric, "none")].append(item)
    output.calculate_aggregate_metric(bootstrap_iters=0)
    output.calculate_clt_aggregate_metric()
    return output


def test_records_belong_only_to_overall_and_their_split_and_category(_rule_scores) -> None:
    result = _record(_rule_scores, ABSTRACTION_IN, True)
    assert set(result) == {"vbvr_overall", "vbvr_in_domain", "vbvr_abstraction", "submission"}
    assert result["vbvr_abstraction"]["score"] == 1.0

    result = _record(_rule_scores, PERCEPTION_OUT, False)
    assert set(result) == {"vbvr_overall", "vbvr_out_of_domain", "vbvr_perception", "submission"}


def test_a_sample_without_a_video_still_counts_for_its_split_and_category(_rule_scores) -> None:
    doc = {"first_frame_path": f"In-Domain_50/{ABSTRACTION_IN}/00000/first_frame.png"}
    result = utils.vbvr_process_results(doc, [json.dumps({"text": "", "videos": []})])
    assert set(result) == {"vbvr_overall", "vbvr_in_domain", "vbvr_abstraction", "submission"}
    assert result["vbvr_abstraction"]["score"] == 0.0


def test_category_stderr_uses_the_category_rows(_rule_scores) -> None:
    # 1000 samples: 100 Abstraction at 30%, 900 Perception at 60%.
    records = [_record(_rule_scores, ABSTRACTION_IN, i % 10 < 3, i) for i in range(100)]
    records += [_record(_rule_scores, PERCEPTION_OUT, i % 10 < 6, i) for i in range(900)]
    output = _aggregate(records)
    metrics = output.agg_metrics

    assert metrics["vbvr_overall,none"] == pytest.approx(0.57)
    assert metrics["vbvr_abstraction,none"] == pytest.approx(0.30)
    assert output.sample_counts["vbvr_abstraction,none"] == 100
    assert output.sample_counts["vbvr_overall,none"] == 1000
    # sqrt(0.3 * 0.7 * 100 / 99) / sqrt(100) = 0.0461 on its 100 rows; all 1000 rows would give 0.0157.
    assert metrics["vbvr_abstraction_stderr_clt,none"] == pytest.approx(math.sqrt(0.3 * 0.7 / 99))
    assert metrics["vbvr_abstraction_stderr_clt,none"] == pytest.approx(0.0461, abs=5e-5)
    assert metrics["vbvr_overall_stderr_clt,none"] == pytest.approx(math.sqrt(0.57 * 0.43 / 999))
    assert metrics["vbvr_overall_stderr_clt,none"] == pytest.approx(0.0157, abs=5e-5)
    # The split metrics coincide with the two categories here.
    assert metrics["vbvr_in_domain_stderr_clt,none"] == pytest.approx(metrics["vbvr_abstraction_stderr_clt,none"])
    assert metrics["vbvr_out_of_domain_stderr_clt,none"] == pytest.approx(np.std([1.0] * 540 + [0.0] * 360, ddof=1) / math.sqrt(900))
    assert "vbvr_knowledge,none" not in metrics


@pytest.mark.parametrize("legacy_baseline", [False, True])
def test_category_baseline_pairs_only_category_samples(_rule_scores, legacy_baseline: bool) -> None:
    current, baseline = [], []
    for i, task_name in enumerate([ABSTRACTION_IN] * 4 + [PERCEPTION_OUT] * 8):
        current.append({"doc_id": i, "filter": "none", **_record(_rule_scores, task_name, i < 2, i)})
        old = _record(_rule_scores, task_name, i >= 4, i)
        if legacy_baseline:
            # Logs written before this change carry the same entry under every metric.
            old = {metric: old["vbvr_overall"] for metric in AGGREGATIONS}
        baseline.append({"doc_id": i, "filter": "none", **old})
    result = compare_with_baseline({"vbvr_abstraction,none": 0.5}, current, baseline)
    assert result[paired_key("vbvr_abstraction", "n", "none")] == 4
    assert result[paired_key("vbvr_abstraction", "mean_diff", "none")] == 0.5
    assert result[paired_key("vbvr_abstraction", "baseline_mean", "none")] == 0.0
