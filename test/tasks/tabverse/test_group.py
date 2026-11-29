from collections import defaultdict
from pathlib import Path
from unittest.mock import Mock

import pytest

from lmms_eval.api.group import ConfigurableGroup
from lmms_eval.api.task import Task
from lmms_eval.evaluator_utils import consolidate_group_results
from lmms_eval.utils import load_yaml_config


@pytest.mark.parametrize("compiled", [True, False])
def test_official_overall_uses_metric_specific_counts(compiled):
    config = Path(__file__).resolve().parents[3] / "lmms_eval/tasks/tabverse/_tabverse_sr.yaml"
    group = ConfigurableGroup(config=load_yaml_config(yaml_path=str(config)))
    pairs = group.config["task"]
    tasks = {name: Mock(spec=Task, task_name=name) for name in pairs}
    html, latex = "tabverse_sr_html_to_html", "tabverse_sr_html_to_latex"
    results = defaultdict(dict)
    results[html] = {
        "grits_top,none": 1.0,
        "usable_rate,none": 0.5,
        "grits_top_valid_only,none": 1.0,
        "sample_counts": {"grits_top,none": 2, "usable_rate,none": 2, "grits_top_valid_only,none": 1},
    }
    results[latex] = {"grits_top,none": 0.0, "sample_counts": {"grits_top,none": 4}}
    if compiled:
        results[latex].update({"usable_rate,none": 0.0})
        results[latex]["sample_counts"]["usable_rate,none"] = 4
    aggregated, _, shown, _ = consolidate_group_results(results, {}, {group: tasks})
    assert shown
    overall = aggregated["tabverse_sr"]
    assert overall["grits_top,none"] == pytest.approx(2 / 6)
    if compiled:
        assert overall["usable_rate,none"] == pytest.approx(1 / 6)
        assert overall["grits_top_valid_only,none"] == 1.0
    else:
        assert "usable_rate,none" not in overall
        assert "grits_top_valid_only,none" not in overall
