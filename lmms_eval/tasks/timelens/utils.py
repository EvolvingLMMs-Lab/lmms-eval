import json
import math
import os
import re
from pathlib import Path
from typing import Any

import yaml
from loguru import logger as eval_logger

hf_home = os.getenv("HF_HOME", "~/.cache/huggingface/")
base_cache_dir = os.path.expanduser(hf_home)

with open(Path(__file__).parent / "_default_yaml_template", "r") as f:
    raw_data = f.readlines()
    safe_data = []
    for i, line in enumerate(raw_data):
        if "!function" not in line:
            safe_data.append(line)
    config = yaml.safe_load("".join(safe_data))
    cache_name = config["dataset_kwargs"]["cache_dir"]


video_cache_dir = os.path.join(base_cache_dir, cache_name)


def extract_time(paragraph: str):
    paragraph = paragraph.lower()
    timestamps = []

    time_regex = re.compile(r"\b(\d{1,2}:\d{2}:\d{2}(?:\.\d+)?|\d{1,2}:\d{2}(?:\.\d+)?)\b")
    time_matches = re.findall(time_regex, paragraph)
    time_matches = time_matches[: len(time_matches) // 2 * 2]

    if time_matches:
        conv = []
        for t in time_matches:
            parts = t.split(":")
            if len(parts) == 3:
                h, m = map(int, parts[:2])
                s = float(parts[2])
                conv.append(h * 3600 + m * 60 + s)
            else:
                m = int(parts[0])
                s = float(parts[1])
                conv.append(m * 60 + s)
        timestamps = [(conv[i], conv[i + 1]) for i in range(0, len(conv), 2)]

    if not timestamps:
        patterns = [
            r"(\d+\.?\d*)\s*-\s*(\d+\.?\d*)",
            r"(\d+\.?\d*)\s+to\s+(\d+\.?\d*)",
        ]
        for p in patterns:
            matches = re.findall(p, paragraph)
            if matches:
                timestamps = [(float(s), float(e)) for s, e in matches]
                break

    if not timestamps:
        nums = re.findall(r"\b\d+\.?\d*\b", paragraph)
        nums = nums[: len(nums) // 2 * 2]
        timestamps = [(float(nums[i]), float(nums[i + 1])) for i in range(0, len(nums), 2)]

    return timestamps


def iou(a, b):
    max0 = max(a[0], b[0])
    min0 = min(a[0], b[0])
    max1 = max(a[1], b[1])
    min1 = min(a[1], b[1])
    denom = max1 - min0
    return 0.0 if denom <= 0 else max(min1 - max0, 0) / denom


def parse_target_from_key(k: str):
    try:
        target_str = k.rsplit(">>>", 1)[-1]
        tgt = json.loads(target_str)
        return float(tgt[0][0]), float(tgt[0][1])
    except Exception as e:
        raise ValueError(f"Failed to parse target from key: {k}") from e


def timelens_doc_to_visual(doc):
    video_path = doc["video_path"]

    full_video_path = os.path.join(video_cache_dir, video_path)

    if os.path.exists(full_video_path):
        return [full_video_path]
    else:
        eval_logger.warning(f"Video not found: {full_video_path}")
        return [full_video_path]


def timelens_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    if lmms_eval_specific_kwargs is None:
        lmms_eval_specific_kwargs = {}

    pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", "")
    post_prompt = lmms_eval_specific_kwargs.get("post_prompt", "")

    query = doc["query"]

    return f"{pre_prompt}{query}{post_prompt}"


def timelens_doc_to_target(doc):
    return doc["span"]


TIMELENS_METRICS = ["IOU@3", "IOU@5", "IOU@7", "mIOU"]
# Diagnostic columns; their per-sample records also carry the video duration.
TIMELENS_EXTRA_METRICS = ["parse_fail", "cIOU", "len_err", "pred_share", "floor_mIOU", "floor_norm_mIOU"]


def timelens_process_results(doc, result):
    pred = result[0]

    key = f"{doc['video_path']}>>>{doc['query']}>>>{doc['span']}"

    data_dict = {key: pred}
    extra_dict = {key: {"pred": pred, "duration": float(doc["duration"])}}

    return {
        **{f"timelens_{metric}": data_dict for metric in TIMELENS_METRICS},
        **{f"timelens_{metric}": extra_dict for metric in TIMELENS_EXTRA_METRICS},
    }


def _timelens_compute_metrics(results, args=None):

    combined_submission = {}
    for submission_dict in results:
        combined_submission.update(submission_dict)

    ious = []
    num_annos = 0
    bad_pred = 0

    for k, pred_text in combined_submission.items():
        try:
            target_str = k.rsplit(">>>", 1)[-1]
            tgt = json.loads(target_str)
            gt = (float(tgt[0][0]), float(tgt[0][1]))

            pred_times = extract_time(pred_text)
            if not pred_times:
                cur_iou = 0.0
                bad_pred += 1
            else:
                pred = pred_times[0]
                cur_iou = iou(pred, gt)

            ious.append(cur_iou)
            num_annos += 1
        except Exception as e:
            eval_logger.warning(f"Failed to process result: {e}")

    metrics = {}
    for thr in [0.3, 0.5, 0.7]:
        count = sum(1 for v in ious if v >= thr)
        metrics[f"IOU@{int(thr * 10)}"] = count * 100 / num_annos if num_annos > 0 else 0

    metrics["mIOU"] = sum(ious) * 100 / num_annos if num_annos > 0 else 0

    # eval_logger.info(
    #     f"Num samples: {num_annos}\n"
    #     f"Bad pred (no time parsed): {bad_pred}\n"
    #     f"IOU@3: {metrics['IOU@3']:.2f}\n"
    #     f"IOU@5: {metrics['IOU@5']:.2f}\n"
    #     f"IOU@7: {metrics['IOU@7']:.2f}\n"
    #     f"mIOU: {metrics['mIOU']:.2f}"
    # )

    return metrics


def timelens_aggregate_iou3(results, args):
    metrics = _timelens_compute_metrics(results, args)
    return metrics["IOU@3"]


def timelens_aggregate_iou5(results, args):
    metrics = _timelens_compute_metrics(results, args)
    return metrics["IOU@5"]


def timelens_aggregate_iou7(results, args):
    metrics = _timelens_compute_metrics(results, args)
    return metrics["IOU@7"]


def timelens_aggregate_miou(results, args):
    metrics = _timelens_compute_metrics(results, args)
    return metrics["mIOU"]


def _is_unparsed(span: tuple[float, float] | None, duration: float) -> bool:
    """No span, an empty or reversed span, or one starting at/after the video end."""
    return span is None or span[0] >= span[1] or span[0] >= duration


def _centred_iou(pred: tuple[float, float], gt: tuple[float, float], duration: float) -> float:
    """IoU of a ground-truth-length window at the predicted centre, clipped to the video."""
    centre, length = (pred[0] + pred[1]) / 2, gt[1] - gt[0]
    return iou((max(0.0, centre - length / 2), min(duration, centre + length / 2)), gt)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def _timelens_extra_metrics(results: list[dict[str, dict[str, Any]]]) -> dict[str, float]:
    """Diagnostic columns, over the same queries as mIOU.

    parse_fail: % of predictions with no usable span (see _is_unparsed); they score 0 everywhere.
    cIOU: mean IoU of a ground-truth-length window at the predicted centre; ignores the predicted length.
    len_err: mean |log(predicted length / ground-truth length)| over parsed predictions.
    pred_share: mean predicted length as a % of the video, over parsed predictions.
    floor_mIOU: the mIOU of predicting the whole video, [0, duration], for every query.
    floor_norm_mIOU: (mIOU - floor_mIOU) / (100 - floor_mIOU); 0 is the whole-video floor, 1 is perfect.
    """
    combined_submission = {}
    for submission_dict in results:
        combined_submission.update(submission_dict)

    rows = []
    for k, record in combined_submission.items():
        try:
            gt = parse_target_from_key(k)
        except ValueError as e:
            eval_logger.warning(f"Failed to process result: {e}")
            continue
        pred_times = extract_time(record["pred"])
        rows.append((gt, pred_times[0] if pred_times else None, record["duration"]))

    miou = _timelens_compute_metrics([{k: record["pred"] for k, record in combined_submission.items()}])["mIOU"]
    parsed = [(gt, pred, duration) for gt, pred, duration in rows if not _is_unparsed(pred, duration)]
    floor = 100 * _mean([iou((0.0, duration), gt) for gt, _, duration in rows])
    return {
        "parse_fail": 100 * (len(rows) - len(parsed)) / len(rows),
        "cIOU": 100 * sum(_centred_iou(pred, gt, duration) for gt, pred, duration in parsed) / len(rows),
        "len_err": _mean([abs(math.log((pred[1] - pred[0]) / (gt[1] - gt[0]))) for gt, pred, _ in parsed if gt[1] > gt[0]]),
        "pred_share": 100 * _mean([(pred[1] - pred[0]) / duration for _, pred, duration in parsed]),
        "floor_mIOU": floor,
        "floor_norm_mIOU": (miou - floor) / (100 - floor),
    }


def timelens_aggregate_parse_fail(results: list[dict[str, dict[str, Any]]]) -> float:
    return _timelens_extra_metrics(results)["parse_fail"]


def timelens_aggregate_ciou(results: list[dict[str, dict[str, Any]]]) -> float:
    return _timelens_extra_metrics(results)["cIOU"]


def timelens_aggregate_len_err(results: list[dict[str, dict[str, Any]]]) -> float:
    return _timelens_extra_metrics(results)["len_err"]


def timelens_aggregate_pred_share(results: list[dict[str, dict[str, Any]]]) -> float:
    return _timelens_extra_metrics(results)["pred_share"]


def timelens_aggregate_floor_miou(results: list[dict[str, dict[str, Any]]]) -> float:
    return _timelens_extra_metrics(results)["floor_mIOU"]


def timelens_aggregate_floor_norm_miou(results: list[dict[str, dict[str, Any]]]) -> float:
    return _timelens_extra_metrics(results)["floor_norm_mIOU"]
