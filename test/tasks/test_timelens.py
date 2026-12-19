import math
import re
from pathlib import Path

import pytest

from lmms_eval.tasks.timelens import utils

# Six queries on two videos (100 s and 50 s), worked by hand:
#   IoU: 1, 1/4, 0, 0, 0, 1/4 -> mIOU 25
#   unparsed: no number, zero length, starts after the video end -> 50 %
#   cIOU: 1, 1/3 ([15, 25] vs [10, 20]), 0, 0, 0, 1/4 ([47.5, 50] after clipping)
#   |log(pred/gt length)| over parsed: 0, log 4, log 1.5; predicted share: 0.1, 0.4, 0.3
#   whole video: 0.1, 0.1, 0.2, 0.2, 0.2, 0.2 -> floor 100/6; normalised (25 - 100/6) / (100 - 100/6) = 0.1
CASES = [
    ("charades/a.mp4", 100.0, "exact", [[10, 20]], "The event happens in 10 - 20 seconds."),
    ("charades/a.mp4", 100.0, "too long", [[10, 20]], "The event happens in 0 - 40 seconds."),
    ("charades/a.mp4", 100.0, "no answer", [[50, 70]], "I cannot tell."),
    ("charades/b.mp4", 50.0, "zero length", [[0, 10]], "The event happens in 5 - 5 seconds."),
    ("charades/b.mp4", 50.0, "after the end", [[40, 50]], "The event happens in 60 - 70 seconds."),
    ("charades/b.mp4", 50.0, "runs past the end", [[40, 50]], "The event happens in 45 - 60 seconds."),
]


def _doc(video_path, duration, query, span):
    return {"source": "Charades-TimeLens", "data_type": "grounding", "video_path": video_path, "duration": duration, "query": query, "span": span}


@pytest.fixture
def per_metric():
    samples = [utils.timelens_process_results(_doc(*case[:4]), [case[4]]) for case in CASES]
    return {name: [sample[name] for sample in samples] for name in samples[0]}


def test_existing_metrics_unchanged(per_metric):
    assert set(per_metric) == {f"timelens_{m}" for m in utils.TIMELENS_METRICS + utils.TIMELENS_EXTRA_METRICS}
    assert all(isinstance(v, str) for item in per_metric["timelens_mIOU"] for v in item.values())
    assert utils.timelens_aggregate_miou(per_metric["timelens_mIOU"], None) == pytest.approx(25.0)
    assert utils.timelens_aggregate_iou3(per_metric["timelens_IOU@3"], None) == pytest.approx(100 / 6)
    assert utils.timelens_aggregate_iou7(per_metric["timelens_IOU@7"], None) == pytest.approx(100 / 6)


def test_extra_metrics(per_metric):
    expected = {
        "parse_fail": (utils.timelens_aggregate_parse_fail, 50.0),
        "cIOU": (utils.timelens_aggregate_ciou, 100 * (1 + 1 / 3 + 1 / 4) / 6),
        "len_err": (utils.timelens_aggregate_len_err, (math.log(4) + math.log(1.5)) / 3),
        "pred_share": (utils.timelens_aggregate_pred_share, 100 * (0.1 + 0.4 + 0.3) / 3),
        "floor_mIOU": (utils.timelens_aggregate_floor_miou, 100 / 6),
        "floor_norm_mIOU": (utils.timelens_aggregate_floor_norm_miou, 0.1),
    }
    for name, (aggregate, value) in expected.items():
        assert aggregate(per_metric[f"timelens_{name}"]) == pytest.approx(value), name


def test_yaml_lists_every_metric_with_an_existing_aggregation():
    text = (Path(utils.__file__).parent / "_default_yaml_template").read_text()
    pairs = re.findall(r"- metric: (\S+)\n\s+aggregation: !function utils\.(\w+)", text)
    assert [m for m, _ in pairs] == [f"timelens_{m}" for m in utils.TIMELENS_METRICS + utils.TIMELENS_EXTRA_METRICS]
    assert all(hasattr(utils, fn) for _, fn in pairs)
