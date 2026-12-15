"""RealUnify GEU: the `realunify` group runs every GEU config of the dataset, and each task scores its own metric."""

from pathlib import Path

import pytest

from lmms_eval.tasks.realunify import utils
from lmms_eval.utils import load_yaml_config

TASK_DIR = Path(utils.__file__).parent
# The GEU configs of lmms-lab-eval/RealUnify, 100 questions each; its `default` config holds all 400.
GEU_CONFIGS = ("mental_tracking", "mental_reconstruction", "attentional_focusing", "cognitive_navigation")


def test_realunify_group_runs_every_geu_config():
    group = load_yaml_config(str(TASK_DIR / "realunify.yaml"), mode="simple")
    assert sorted(group["task"]) == sorted(f"realunify_{config}" for config in GEU_CONFIGS)


@pytest.mark.parametrize("config", GEU_CONFIGS)
def test_realunify_task_reads_its_config_and_scores_its_metric(config):
    task = load_yaml_config(str(TASK_DIR / f"realunify_{config}.yaml"), mode="simple")
    assert task["task"] == f"realunify_{config}"
    assert task["dataset_name"] == config
    metric = task["metric_list"][0]["metric"]
    doc = {"answer": "C", "task_type": config}
    assert utils.process_results(doc, ["The answer is C."])[metric] == {"task_type": config, "score": 1.0}
    assert utils.process_results(doc, ["B"])[metric] == {"task_type": config, "score": 0.0}
