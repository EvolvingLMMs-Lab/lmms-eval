# taken directly from https://github.com/wenqi-wang20/SITE-Bench/blob/main/eval_scripts/sitebench/utils.py
import json
import os
import random
import string
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from loguru import logger as eval_logger
from PIL import Image

from lmms_eval.models.model_utils.load_video import import_decord
from lmms_eval.tasks._task_utils.mcq_extract import extract_final_mcq_answer

UpperLetters = list(string.ascii_uppercase)
Categories = {
    "counting & existence",
    "spatial relationship reasoning",
    "object localization & positioning",
    "3d information understanding",
    "movement prediction & navigation",
    "multi-view & cross-image reasoning",
}

# Mapping from category name to metric key suffix
CATEGORY_TO_METRIC_KEY = {
    "3d information understanding": "3d_information_understanding",
    "counting & existence": "counting_and_existence",
    "movement prediction & navigation": "movement_prediction_and_navigation",
    "multi-view & cross-image reasoning": "multiview_and_crossimage_reasoning",
    "object localization & positioning": "object_localization_and_positioning",
    "spatial relationship reasoning": "spatial_relationship_reasoning",
}

# Get the cache directory from the config file
hf_home = os.getenv("HF_HOME", "~/.cache/huggingface/")
# cache_dir = os.path.join(hf_home, cache_dir)
# base_cache_dir = config["dataset_kwargs"]["cache_dir"]
base_cache_dir = os.path.expanduser(hf_home)
with open(Path(__file__).parent / "site_image.yaml", "r") as f:
    raw_data = f.readlines()
    safe_data = []
    for i, line in enumerate(raw_data):
        # remove function definition since yaml load cannot handle it
        if "!function" not in line:
            safe_data.append(line)
cache_name = yaml.safe_load("".join(safe_data))["dataset_kwargs"]["cache_dir"]
cache_dir = os.path.join(base_cache_dir, cache_name)


##################
# Helper functions adapted from MMMU's utils.py.
##################
def parse_multi_choice_response(response, all_choices):
    """
    Parse the prediction from the generated response.
    Return the predicted choice letter e.g., A, B, C, D.
    """
    # # Clean response of unwanted characters
    # for char in [",", ".", "!", "?", ";", ":", "'"]:
    #     response = response.strip(char)
    final_answer = extract_final_mcq_answer(response, all_choices)
    if final_answer:
        return final_answer

    response = " " + response + " "  # Add space to avoid partial match

    candidates = []
    # Look for choices with parentheses, e.g., (A)
    markers = ("({})",)
    for choice in all_choices:
        if f"({choice})" in response:
            candidates.append(choice)

    # Look for simple choices, e.g., A, B, C
    if len(candidates) == 0:
        markers = (" {} ",)
        for choice in all_choices:
            if f" {choice} " in response:
                candidates.append(choice)

    # Look for choices with periods, e.g., A., B., C.
    if len(candidates) == 0:
        markers = ("{}.",)
        for choice in all_choices:
            if f"{choice}." in response:
                candidates.append(choice)

    # Look for choices with periods, e.g., A:, B:, C:.
    if len(candidates) == 0:
        markers = ("{}:", ":{}", ": {}")
        for choice in all_choices:
            if f"{choice}:" in response or f":{choice}" in response or f": {choice}" in response:
                candidates.append(choice)

    # If no candidates, randomly choose one
    if len(candidates) == 0:
        pred_index = random.choice(all_choices)
    elif len(candidates) > 1:
        # If more than one candidate, choose the last one found, by the form that matched
        start_indexes = [max(response.rfind(marker.format(can)) for marker in markers) for can in candidates]
        pred_index = candidates[np.argmax(start_indexes)]
    else:
        # If only one candidate, use it
        pred_index = candidates[0]

    return pred_index


def spatial_doc_to_visual_image(doc):
    imgs = []
    for image_path in doc["visual"]:
        full_image_path = os.path.join(cache_dir, image_path)
        imgs.append(Image.open(full_image_path).convert("RGB"))
    return imgs


def spatial_doc_to_visual_video(doc):
    return [os.path.join(cache_dir, doc["visual"][0])]


def spatial_doc_to_text_image(doc, lmmseval_specific_kwargs=None):
    question = doc["question"].strip()
    options = doc["options"]
    option_text = "\n".join(f"{UpperLetters[i]}: {options[i]}" for i in range(len(options)))

    prompt = ""
    # check if '<image>' is in the question, interleaved format
    if "<image>" not in question and "<image>" not in option_text:
        prompt += "<image>" * len(doc["visual"]) + "\n"

    prompt += "Question: " + question + "\n"
    prompt += "Options:\n" + option_text + "\n"

    # Append post prompt if provided
    if lmmseval_specific_kwargs:
        prompt += lmmseval_specific_kwargs.get("default", {}).get("post_prompt", "")

    return prompt


def _format_neo_ov_content(images, prompt):
    if len(images) == 1:
        return [{"type": "image", "url": images[0]}, {"type": "text", "text": prompt}]

    content = []
    for idx, image in enumerate(images, start=1):
        content.append({"type": "text", "text": f"Image-{idx}: "})
        content.append({"type": "image", "url": image})
    content.append({"type": "text", "text": prompt})
    return content


def _get_specific_kwarg(lmms_eval_specific_kwargs, key, default=None):
    if not lmms_eval_specific_kwargs:
        return default
    if key in lmms_eval_specific_kwargs:
        return lmms_eval_specific_kwargs[key]
    nested_default = lmms_eval_specific_kwargs.get("default", {})
    return nested_default.get(key, default) if isinstance(nested_default, dict) else default


def _sitebench_image_neo_ov_prompt(doc):
    question = doc["question"].strip()
    options = doc["options"]
    option_text = "\n".join(f"{UpperLetters[i]}: {options[i]}" for i in range(len(options)))

    raw_prompt = ""
    if "<image>" not in question and "<image>" not in option_text:
        raw_prompt += "<image>" * len(doc["visual"]) + "\n"

    raw_prompt += "Question: " + question + "\n"
    raw_prompt += "Options:\n" + option_text + "\n"
    raw_prompt += "Give me the answer letter directly. The best answer is:"

    parts = raw_prompt.split("<image>")
    prompt = ""
    image_idx = 1
    for part_idx, part in enumerate(parts):
        text = part.strip()
        if text:
            prompt += text
        if part_idx != len(parts) - 1 and image_idx <= len(doc["visual"]):
            prompt += f"<Image-{image_idx}>"
            image_idx += 1

    images_to_remove = "".join(f"<Image-{idx + 1}>" for idx in range(len(doc["visual"])))
    return prompt.replace(images_to_remove, "")


def sitebench_video_prompt(doc, lmmseval_specific_kwargs=None):
    pre_prompt = "Select the best answer to the following multiple-choice question based on the video. Respond with only the letter of the correct option."

    question = doc["question"].strip()
    options = doc["options"]
    option_text = "\n".join(f"{UpperLetters[i]}: {options[i]}" for i in range(len(options)))
    post_prompt = _get_specific_kwarg(lmmseval_specific_kwargs, "post_prompt", "Give me the answer letter directly. The best answer is:")

    return f"{pre_prompt}\nQuestion: {question}\nOptions:\n{option_text}\n{post_prompt}"


def _sitebench_video_frames(doc, lmms_eval_specific_kwargs=None):
    decord = import_decord()

    video_path = os.path.join(cache_dir, doc["visual"][0])
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video path: {video_path} does not exist.")

    num_frames = int(_get_specific_kwarg(lmms_eval_specific_kwargs, "num_frames", 32))
    vr = decord.VideoReader(video_path, ctx=decord.cpu(0))
    total_frames = len(vr)
    num_frames = min(num_frames, total_frames)
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frames = vr.get_batch(indices).asnumpy()
    return [Image.fromarray(frame) for frame in frames]


def _format_neo_ov_video_content(frames, prompt):
    content = []
    for idx, frame in enumerate(frames, start=1):
        content.append({"type": "text", "text": f"Frame-{idx}: "})
        content.append({"type": "image", "url": frame})
    content.append({"type": "text", "text": prompt})
    return content


def spatial_doc_to_text_video(doc, lmmseval_specific_kwargs=None):
    return sitebench_video_prompt(doc, lmmseval_specific_kwargs)


def spatial_doc_to_messages_image(doc, lmms_eval_specific_kwargs=None):
    """
    Convert a sitebench image document to chat messages format.
    Builds interleaved image-text messages for chat-based models.

    lmms_eval_specific_kwargs: dict, optional
        A dictionary containing evaluation-specific keyword arguments.
        If 'interleave_visuals' is set to False in the 'default' section,
        the function will generate non-interleaved messages.
    """
    if lmms_eval_specific_kwargs and lmms_eval_specific_kwargs.get("prompt_format") == "neo_ov":
        question = _sitebench_image_neo_ov_prompt(doc)
        visuals = spatial_doc_to_visual_image(doc)
        return [{"role": "user", "content": _format_neo_ov_content(visuals, question)}]

    if lmms_eval_specific_kwargs and lmms_eval_specific_kwargs.get("default", {}).get("interleave_visuals", True) is False:
        # Fallback to non-interleaved format - content must be a list for ChatMessages
        question = spatial_doc_to_text_image(doc, lmms_eval_specific_kwargs)
        visuals = spatial_doc_to_visual_image(doc)
        # Build content as a list with images first, then text
        content = []
        for visual in visuals:
            content.append({"type": "image", "url": visual})
        content.append({"type": "text", "text": question})
        messages = [{"role": "user", "content": content}]
        eval_logger.debug(f"[sitebench image] Generated messages (non-interleaved): {messages}")
        return messages

    question = spatial_doc_to_text_image(doc, lmms_eval_specific_kwargs)
    visuals = spatial_doc_to_visual_image(doc)

    messages = [{"role": "user", "content": []}]
    interleaved_content = question.split("<image>")

    # Allow more visuals than placeholders by only attaching pre-image text
    # if a corresponding segment exists. Always append the final trailing text.
    for i in range(len(visuals)):
        if i < len(interleaved_content) - 1:
            text = interleaved_content[i].strip()
            if text != "":
                messages[0]["content"].append({"type": "text", "text": text})
        messages[0]["content"].append({"type": "image", "url": visuals[i]})

    # Append the trailing text after the last image
    if len(interleaved_content) > 0:
        trailing_text = interleaved_content[-1].strip()
        if trailing_text:
            messages[0]["content"].append({"type": "text", "text": trailing_text})

    return messages


def spatial_doc_to_messages_video(doc, lmms_eval_specific_kwargs=None):
    """
    Convert a sitebench video document to chat messages format.
    Builds video-text messages for chat-based models.
    """
    question = spatial_doc_to_text_video(doc, lmms_eval_specific_kwargs)

    if lmms_eval_specific_kwargs and lmms_eval_specific_kwargs.get("prompt_format") == "neo_ov":
        frames = _sitebench_video_frames(doc, lmms_eval_specific_kwargs)
        return [{"role": "user", "content": _format_neo_ov_video_content(frames, question)}]

    visuals = spatial_doc_to_visual_video(doc)

    # Video uses a simpler format - video first, then the question text
    messages = [{"role": "user", "content": []}]

    # Add video(s)
    for video_path in visuals:
        messages[0]["content"].append({"type": "video", "url": video_path})

    # Add the question text
    messages[0]["content"].append({"type": "text", "text": question})

    return messages


def spatial_process_results(doc, results):
    response = results[0].strip()
    all_choices = UpperLetters[: len(doc["options"])]
    pred_index = parse_multi_choice_response(response, all_choices)
    gt_index = doc["answer"]
    score = 1.0 if pred_index == gt_index else 0.0

    category = doc["category"]
    dataset = doc["dataset"]
    accuracy_dict = {"overall": score, category: score, dataset: score, "total": 1}

    adjusted_score = score - 1.0 / len(all_choices)
    chance_adjusted_accuracy_dict = {
        "overall": adjusted_score,
        category: adjusted_score,
        dataset: adjusted_score,
        "total": 1.0 - 1.0 / len(all_choices),
    }

    result = {
        "accuracy": accuracy_dict,
        "chance_adjusted_acc": chance_adjusted_accuracy_dict,
    }

    # Per-category accuracy and chance-adjusted accuracy
    for cat_name, metric_key in CATEGORY_TO_METRIC_KEY.items():
        result[f"{metric_key}_acc"] = {"score": score, "category": category, "target_category": cat_name}
        result[f"{metric_key}_caa"] = {"score": adjusted_score, "category": category, "target_category": cat_name, "total": 1.0 - 1.0 / len(all_choices)}

    return result


def spatial_aggregate_results(results):
    total_correct, total_examples = 0, 0
    category_correct, category_total = defaultdict(int), defaultdict(int)
    dataset_correct, dataset_total = defaultdict(int), defaultdict(int)

    for result in results:
        # Overall accuracy
        total_correct += result["overall"]
        total_examples += result["total"]

        # Category accuracy / Dataset accuracy
        for key, score in result.items():
            if key in Categories:
                category_correct[key] += score
                category_total[key] += result["total"]
            elif key != "overall":
                dataset_correct[key] += score
                dataset_total[key] += result["total"]

    overall_accuracy = (total_correct / total_examples) * 100 if total_examples > 0 else 0.0
    _category_accuracy = {category: (category_correct[category] / category_total[category]) * 100 if category_total[category] > 0 else 0.0 for category in category_correct}
    _dataset_accuracy = {dataset: (dataset_correct[dataset] / dataset_total[dataset]) * 100 if dataset_total[dataset] > 0 else 0.0 for dataset in dataset_correct}

    # eval_logger.info("=" * 50)
    # eval_logger.info(f"Overall Accuracy: {overall_accuracy:.2f}%")
    # eval_logger.info("Category-wise Accuracy:")
    # for category, acc in category_accuracy.items():
    #     eval_logger.info(f"  {category}: {acc:.2f}")
    # eval_logger.info("=" * 50)

    # # appending the results to the log file
    # with open('log_results.txt', 'a') as f:
    #     f.write("=" * 50 + "\n")
    #     f.write(f"Total Examples: {total_examples}\n")
    #     f.write(f"Overall Accuracy: {overall_accuracy:.2f}%\n")
    #     f.write("Category-wise Accuracy:\n")
    #     for category, acc in category_accuracy.items():
    #         f.write(f"  {category}: {acc:.2f}\n")
    #     f.write("=" * 50 + "\n")

    return round(overall_accuracy, 5)


def _aggregate_category_acc(results, target_category: str) -> float:
    total_correct = 0
    total_examples = 0
    for r in results:
        if r["category"] == target_category:
            total_correct += r["score"]
            total_examples += 1
    return round((total_correct / total_examples) * 100, 5) if total_examples > 0 else 0.0


def _aggregate_category_caa(results, target_category: str) -> float:
    total_adjusted = 0.0
    total_baseline = 0.0
    for r in results:
        if r["category"] == target_category:
            total_adjusted += r["score"]
            total_baseline += r["total"]
    return round((total_adjusted / total_baseline) * 100, 5) if total_baseline > 0 else 0.0


def aggregate_3d_information_understanding_acc(results):
    return _aggregate_category_acc(results, "3d information understanding")


def aggregate_3d_information_understanding_caa(results):
    return _aggregate_category_caa(results, "3d information understanding")


def aggregate_counting_and_existence_acc(results):
    return _aggregate_category_acc(results, "counting & existence")


def aggregate_counting_and_existence_caa(results):
    return _aggregate_category_caa(results, "counting & existence")


def aggregate_movement_prediction_and_navigation_acc(results):
    return _aggregate_category_acc(results, "movement prediction & navigation")


def aggregate_movement_prediction_and_navigation_caa(results):
    return _aggregate_category_caa(results, "movement prediction & navigation")


def aggregate_multiview_and_crossimage_reasoning_acc(results):
    return _aggregate_category_acc(results, "multi-view & cross-image reasoning")


def aggregate_multiview_and_crossimage_reasoning_caa(results):
    return _aggregate_category_caa(results, "multi-view & cross-image reasoning")


def aggregate_object_localization_and_positioning_acc(results):
    return _aggregate_category_acc(results, "object localization & positioning")


def aggregate_object_localization_and_positioning_caa(results):
    return _aggregate_category_caa(results, "object localization & positioning")


def aggregate_spatial_relationship_reasoning_acc(results):
    return _aggregate_category_acc(results, "spatial relationship reasoning")


def aggregate_spatial_relationship_reasoning_caa(results):
    return _aggregate_category_caa(results, "spatial relationship reasoning")


def _sitebench_empty_stats():
    return {"caa_num": 0.0, "caa_den": 0.0, "acc_num": 0.0, "acc_den": 0.0}


def _sitebench_stats_from_samples(samples_list):
    """Compute metric_stats from in-memory logged samples (list of dicts)."""
    metric_stats = defaultdict(_sitebench_empty_stats)
    category_stats = defaultdict(_sitebench_empty_stats)
    for item in samples_list:
        if not isinstance(item, dict):
            continue
        acc = item.get("accuracy", {})
        caa = item.get("chance_adjusted_acc", {})
        if not isinstance(acc, dict):
            acc = {}
        if not isinstance(caa, dict):
            caa = {}
        acc_total = acc.get("total", 0.0)
        caa_total = caa.get("total", 0.0)
        for key, value in acc.items():
            if key == "total":
                continue
            try:
                metric_stats[key]["acc_num"] += float(value)
                metric_stats[key]["acc_den"] += float(acc_total)
            except Exception:
                continue
        for key, value in caa.items():
            if key == "total":
                continue
            try:
                metric_stats[key]["caa_num"] += float(value)
                metric_stats[key]["caa_den"] += float(caa_total)
            except Exception:
                continue
        doc = item.get("doc")
        if isinstance(doc, dict):
            category = doc.get("category")
            if category:
                try:
                    category_stats[category]["acc_num"] += float(acc.get("overall", 0.0))
                    category_stats[category]["acc_den"] += float(acc_total)
                    category_stats[category]["caa_num"] += float(caa.get("overall", 0.0))
                    category_stats[category]["caa_den"] += float(caa_total)
                except Exception:
                    continue
    overall = metric_stats.get("overall")
    return dict(metric_stats), dict(category_stats), overall


def _sitebench_stats_from_jsonl(path):
    """Load a samples JSONL file into the same stats shape as in-memory samples."""
    samples_list = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            samples_list.append(json.loads(line))
    metric_stats, category_stats, overall = _sitebench_stats_from_samples(samples_list)
    return {"metric_stats": metric_stats, "category_stats": category_stats, "overall": overall}


def _sitebench_merge_stats(stats1, stats2):
    merged = defaultdict(_sitebench_empty_stats)
    for key, val in (stats1 or {}).items():
        merged[key]["acc_num"] += val.get("acc_num", 0.0)
        merged[key]["acc_den"] += val.get("acc_den", 0.0)
        merged[key]["caa_num"] += val.get("caa_num", 0.0)
        merged[key]["caa_den"] += val.get("caa_den", 0.0)
    for key, val in (stats2 or {}).items():
        merged[key]["acc_num"] += val.get("acc_num", 0.0)
        merged[key]["acc_den"] += val.get("acc_den", 0.0)
        merged[key]["caa_num"] += val.get("caa_num", 0.0)
        merged[key]["caa_den"] += val.get("caa_den", 0.0)
    return dict(merged)


def sitebench_merge_results(
    group_name=None,
    subtask_names=None,
    results=None,
    samples=None,
    **kwargs,
):
    """Group-level postprocess hook for SiteBench.

    This is the hook referenced in the group YAML as:

        postprocess_results: !function utils.sitebench_merge_results

    It merges per-sample sufficient statistics from subtasks
    (site_bench_image + site_bench_video) to reproduce the official
    SiteBench combined score, which cannot be expressed as a simple mean
    of scalar task metrics.

    The hook is designed for the ``consolidate_group_results`` contract:
    - receives ``group_name``, subtask list, aggregated ``results``, and
      ``samples`` dict (task -> logged samples) when ``--log_samples`` is
      enabled;
    - optionally receives ``sample_files``/``sample_paths`` mapping task ->
      JSONL path and ``output_dir``/``model_output_dir`` when results are
      written to disk;
    - returns a dict of group-level metrics to be merged into
      ``results[group_name]``.

    Args:
        group_name: Name of the group (e.g. "sitebench").
        subtask_names: List of subtask names in the group.
        results: Full results dict (unused except for introspection).
        samples: Dict mapping subtask name -> list of logged samples.
        **kwargs: Additional context (subtasks, task_names, sample_files,
            sample_paths, output_dir, model_output_dir, group_config, etc.)

    Returns:
        Dict of metric key -> value (metric keys should include ",none"
        filter suffix to match lmms-eval conventions).
    """
    # Normalize subtask list (support multiple kwarg aliases)
    if subtask_names is None:
        subtask_names = kwargs.get("subtasks") or kwargs.get("task_names") or kwargs.get("subtask_names")
    if subtask_names is None and isinstance(results, dict) and group_name:
        # fallback: try to infer from group_config
        gc = kwargs.get("group_config") or kwargs.get("config")
        if isinstance(gc, dict) and gc.get("task"):
            subtask_names = gc.get("task")
    if subtask_names is None:
        subtask_names = []
    # samples may be passed via alias
    if samples is None:
        samples = kwargs.get("samples")
    sample_files = kwargs.get("sample_files") or kwargs.get("sample_paths") or kwargs.get("samples_files")

    # If samples is empty but sample_files are available, try to load JSONL files
    metric_stats_list = []

    # Prefer on-disk JSONL when in-memory samples were not logged.
    use_file = False
    if sample_files and isinstance(sample_files, dict):
        existing = {k: v for k, v in sample_files.items() if isinstance(v, str) and os.path.exists(v)}
        if existing and (not samples or all(not samples.get(t) for t in subtask_names)):
            for task in subtask_names:
                path = existing.get(task)
                if not path:
                    continue
                stats = _sitebench_stats_from_jsonl(path)
                metric_stats = stats.get("metric_stats", {})
                if metric_stats:
                    metric_stats_list.append(metric_stats)
            use_file = bool(metric_stats_list)

    if not use_file:
        if not isinstance(samples, dict) or not subtask_names:
            return {}
        for task in subtask_names:
            task_samples = samples.get(task, [])
            if not task_samples:
                continue
            m_stats, _, _ = _sitebench_stats_from_samples(task_samples)
            if m_stats:
                metric_stats_list.append(m_stats)

    if not metric_stats_list:
        return {}

    # Merge across subtasks
    merged_metric = metric_stats_list[0]
    for ms in metric_stats_list[1:]:
        merged_metric = _sitebench_merge_stats(merged_metric, ms)

    # Compute group metrics
    out = {}
    if "overall" in merged_metric:
        overall = merged_metric["overall"]
        acc_den = overall.get("acc_den", 0.0)
        caa_den = overall.get("caa_den", 0.0)
        if acc_den > 0:
            acc = overall.get("acc_num", 0.0) / acc_den * 100
            out["accuracy,none"] = round(acc, 5)
        if caa_den > 0:
            caa = overall.get("caa_num", 0.0) / caa_den * 100
            out["chance_adjusted_acc,none"] = round(caa, 5)
        # Also expose explicit sitebench keys for clarity
        if "accuracy,none" in out:
            out["sitebench_accuracy,none"] = out["accuracy,none"]
        if "chance_adjusted_acc,none" in out:
            out["sitebench_chance_adjusted_acc,none"] = out["chance_adjusted_acc,none"]

    # Per-subcategory breakdown (optional, useful for debugging)
    subcategories = {
        "3d information understanding",
        "counting & existence",
        "movement prediction & navigation",
        "multi-view & cross-image reasoning",
        "object localization & positioning",
        "spatial relationship reasoning",
    }
    for cat in subcategories:
        if cat in merged_metric:
            val = merged_metric[cat]
            caa_den = val.get("caa_den", 0.0)
            acc_den = val.get("acc_den", 0.0)
            if caa_den > 0:
                caa = val.get("caa_num", 0.0) / caa_den * 100
                key = CATEGORY_TO_METRIC_KEY.get(cat, cat.replace(" ", "_").replace("&", "and")) + "_caa"
                out[f"{key},none"] = round(caa, 5)
            if acc_den > 0:
                acc = val.get("acc_num", 0.0) / acc_den * 100
                key = CATEGORY_TO_METRIC_KEY.get(cat, cat.replace(" ", "_").replace("&", "and")) + "_acc"
                out[f"{key},none"] = round(acc, 5)

    return out
