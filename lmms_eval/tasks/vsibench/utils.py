import os
import re
from functools import partial  # noqa: F401  (used inside eval()'d MRA metric strings)
from pathlib import Path

import datasets
import numpy as np
import pandas as pd
import yaml
from loguru import logger as eval_logger

from lmms_eval.models.model_utils.load_video import import_decord
from lmms_eval.tasks._task_utils.mcq_extract import extract_final_mcq_answer

_NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
    "hundred": 100,
    "thousand": 1000,
}
# Thousands-separated ("1,200"), plain ("3", "2.5"), or leading-dot (".5") numbers.
_NUM_RE = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+(?!\d)(?:\.\d+)?|\d+(?:\.\d+)?|(?<!\w)\.\d+)")

MCA_QUESTION_TYPES = [
    "object_rel_direction_easy",
    "object_rel_direction_medium",
    "object_rel_direction_hard",
    "object_rel_distance",
    "route_planning",
    "obj_appearance_order",
]
NA_QUESTION_TYPES = [
    "object_abs_distance",
    "object_counting",
    "object_size_estimation",
    "room_size_estimation",
]

METRICS_FOR_MCA = {
    "accuracy": "exact_match",
}

METRICS_FOR_NA = {
    "MRA:.5:.95:.05": "partial(mean_relative_accuracy, start=.5, end=.95, interval=.05)",
}


hf_home = os.getenv("HF_HOME", "~/.cache/huggingface/")
base_cache_dir = os.path.expanduser(hf_home)
with open(Path(__file__).parent / "vsibench.yaml", "r") as f:
    raw_data = f.readlines()
    safe_data = []
    for line in raw_data:
        if "!function" not in line:
            safe_data.append(line)
cache_name = yaml.safe_load("".join(safe_data))["dataset_kwargs"]["cache_dir"]


def vsibench_doc_to_visual(doc):
    video_path = _vsibench_video_path(doc)
    if os.path.exists(video_path):
        video_path = video_path
    else:
        raise FileExistsError(f"video path:{video_path} does not exist.")
    return [video_path]


def _get_specific_kwarg(lmms_eval_specific_kwargs, key, default=None):
    if not lmms_eval_specific_kwargs:
        return default
    if key in lmms_eval_specific_kwargs:
        return lmms_eval_specific_kwargs[key]
    nested_default = lmms_eval_specific_kwargs.get("default", {})
    return nested_default.get(key, default) if isinstance(nested_default, dict) else default


def _vsibench_video_path(doc):
    cache_dir = os.path.join(base_cache_dir, cache_name)
    video_path = doc["dataset"] + "/" + doc["scene_name"] + ".mp4"
    return os.path.join(cache_dir, video_path)


def sample_vsibench_video_frames(doc, lmms_eval_specific_kwargs=None):
    decord = import_decord()
    from PIL import Image

    video_path = _vsibench_video_path(doc)
    if not os.path.exists(video_path):
        raise FileExistsError(f"video path:{video_path} does not exist.")

    num_frames = int(_get_specific_kwarg(lmms_eval_specific_kwargs, "num_frames", 32))
    vr = decord.VideoReader(video_path, ctx=decord.cpu(0))
    total_frames = len(vr)
    num_frames = min(num_frames, total_frames)
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frames = vr.get_batch(indices).asnumpy()
    return [Image.fromarray(frame) for frame in frames]


def format_vsibench_neo_ov_video_content(frames, prompt):
    content = []
    for idx, frame in enumerate(frames, start=1):
        content.append({"type": "text", "text": f"Frame-{idx}: "})
        content.append({"type": "image", "url": frame})
    content.append({"type": "text", "text": prompt})
    return content


def vsibench_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    lmms_eval_specific_kwargs = lmms_eval_specific_kwargs or {}
    question = doc["question"]

    pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", "") or "These are frames of a video."

    if doc["question_type"] in NA_QUESTION_TYPES:
        post_prompt = lmms_eval_specific_kwargs.get("na_post_prompt", "") or "Please answer the question using a single word or phrase."
        return pre_prompt + "\n" + question + "\n" + post_prompt
    elif doc["question_type"] in MCA_QUESTION_TYPES:
        options = "Options:\n" + "\n".join(doc["options"])
        post_prompt = lmms_eval_specific_kwargs.get("mca_post_prompt", "") or "Answer with the option's letter from the given choices directly."
        return "\n".join([pre_prompt, question, options, post_prompt])
    else:
        raise ValueError(f"Unknown question type: {doc['question_type']}")


def vsibench_doc_to_messages(doc, lmms_eval_specific_kwargs=None):
    lmms_eval_specific_kwargs = lmms_eval_specific_kwargs or {}
    prompt = vsibench_doc_to_text(doc, lmms_eval_specific_kwargs)

    if lmms_eval_specific_kwargs.get("prompt_format") == "neo_ov":
        frames = sample_vsibench_video_frames(doc, lmms_eval_specific_kwargs)
        content = format_vsibench_neo_ov_video_content(frames, prompt)
    else:
        content = [{"type": "video", "url": video_path} for video_path in vsibench_doc_to_visual(doc)]
        content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content}]


def process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    if os.getenv("LMMS_EVAL_SHUFFLE_DOCS", None):
        eval_logger.info("Environment variable LMMS_EVAL_SHUFFLE_DOCS detected, dataset will be shuffled.")
        return dataset.shuffle(seed=42)
    return dataset


def fuzzy_matching(pred):
    final_answer = extract_final_mcq_answer(pred, list("ABCD"))
    if final_answer:
        return final_answer

    return pred.split(" ")[0].rstrip(".").strip()


def exact_match(pred, target):
    return 1.0 if pred.lower() == target.lower() else 0.0


def abs_dist_norm(pred, target):
    return abs(pred - target) / target


def mean_relative_accuracy(pred, target, start, end, interval):
    num_pts = (end - start) / interval + 2
    conf_intervs = np.linspace(start, end, int(num_pts))
    accuracy = abs_dist_norm(pred, target) <= 1 - conf_intervs
    return accuracy.mean()


WORST_CASE_FOR_METRICS = {
    "accuracy": 0.0,
    "MRA:.5:.95:.05": 0.0,
}


def to_float(pred):
    try:
        pred = float(pred)
    except BaseException:
        pred = None
    return pred


def extract_number(text):
    """Pull the first numeric value out of a model response.

    Handles bare digits ("3", "3.0", ".5", "1,200"), digits embedded in a sentence
    ("There are 3 boxes"), and English number words ("three", "Three boxes.",
    "twenty-one", "three hundred and twenty-one"). Returns None if nothing
    numeric is found.

    Ordering matters: whichever number token (digit or word) appears first
    in the string wins. This avoids mis-scoring responses like
    "one apple, room 2" — the intended count is "one" (1), not the later
    digit "2".
    """
    if text is None:
        return None
    s = str(text).strip().lower()
    if not s:
        return None

    digit_match = _NUM_RE.search(s)
    word_run_start = None
    word_run_tokens = []
    for m in re.finditer(r"[a-z]+", s):
        tok = m.group(0)
        if word_run_start is None:
            if tok in _NUMBER_WORDS:
                word_run_start = m.start()
                word_run_tokens.append(tok)
        else:
            if tok == "and":
                continue
            if tok in _NUMBER_WORDS:
                word_run_tokens.append(tok)
            else:
                break

    digit_first = digit_match is not None and (word_run_start is None or digit_match.start() < word_run_start)
    if digit_first:
        try:
            return float(digit_match.group(0).replace(",", ""))
        except ValueError:
            pass

    if word_run_start is None:
        return None

    total, current = 0, 0
    for tok in word_run_tokens:
        val = _NUMBER_WORDS[tok]
        if val == 100:
            current = max(current, 1) * 100
        elif val == 1000:
            total += max(current, 1) * 1000
            current = 0
        else:
            current += val
    return float(total + current)


def vsibench_process_results(doc, results):
    doc["prediction"] = results[0]
    if doc["question_type"] in MCA_QUESTION_TYPES:
        for key, value in METRICS_FOR_MCA.items():
            doc[key] = eval(value)(fuzzy_matching(doc["prediction"]), doc["ground_truth"])
    elif doc["question_type"] in NA_QUESTION_TYPES:
        for key, value in METRICS_FOR_NA.items():
            try:
                doc[key] = eval(value)(extract_number(doc["prediction"]), to_float(doc["ground_truth"]))
            except TypeError:
                doc[key] = WORST_CASE_FOR_METRICS[key]
    else:
        raise ValueError(f"Unknown question type: {doc['question_type']}")

    return {
        "vsibench_overall": doc,
        "obj_appearance_order_accuracy": doc,
        "object_abs_distance_mra": doc,
        "object_counting_mra": doc,
        "object_rel_distance_accuracy": doc,
        "object_size_estimation_mra": doc,
        "room_size_estimation_mra": doc,
        "route_planning_accuracy": doc,
        "object_rel_direction_accuracy": doc,
    }


def _compute_all_subscores(results) -> dict:
    """Compute all sub-category scores from raw results. Shared logic for all aggregation functions."""
    df = pd.DataFrame(results)
    output = {}

    for question_type, question_type_indexes in df.groupby("question_type").groups.items():
        per_question_type = df.iloc[question_type_indexes]

        if question_type in MCA_QUESTION_TYPES:
            for metric in METRICS_FOR_MCA.keys():
                output[f"{question_type}_{metric}"] = per_question_type[metric].mean()
        elif question_type in NA_QUESTION_TYPES:
            for metric in METRICS_FOR_NA.keys():
                output[f"{question_type}_{metric}"] = per_question_type[metric].mean()
        else:
            raise ValueError(f"Unknown question type: {question_type}")

    # Average the direction subtypes that are present; a --limit run can miss some or all of them.
    direction_keys = ["object_rel_direction_easy_accuracy", "object_rel_direction_medium_accuracy", "object_rel_direction_hard_accuracy"]
    direction_scores = [output.pop(key) for key in direction_keys if key in output]
    if direction_scores:
        output["object_rel_direction_accuracy"] = sum(direction_scores) / len(direction_scores)

    output["overall"] = sum([_ for _ in output.values()]) / len(output)
    return output


def vsibench_aggregate_overall(results):
    output = _compute_all_subscores(results)
    eval_logger.info(f"Evaluation results: {output}")
    return round(output["overall"], 6)


def vsibench_aggregate_obj_appearance_order_accuracy(results):
    return round(_compute_all_subscores(results).get("obj_appearance_order_accuracy", 0.0), 6)


def vsibench_aggregate_object_abs_distance_mra(results):
    return round(_compute_all_subscores(results).get("object_abs_distance_MRA:.5:.95:.05", 0.0), 6)


def vsibench_aggregate_object_counting_mra(results):
    return round(_compute_all_subscores(results).get("object_counting_MRA:.5:.95:.05", 0.0), 6)


def vsibench_aggregate_object_rel_distance_accuracy(results):
    return round(_compute_all_subscores(results).get("object_rel_distance_accuracy", 0.0), 6)


def vsibench_aggregate_object_size_estimation_mra(results):
    return round(_compute_all_subscores(results).get("object_size_estimation_MRA:.5:.95:.05", 0.0), 6)


def vsibench_aggregate_room_size_estimation_mra(results):
    return round(_compute_all_subscores(results).get("room_size_estimation_MRA:.5:.95:.05", 0.0), 6)


def vsibench_aggregate_route_planning_accuracy(results):
    return round(_compute_all_subscores(results).get("route_planning_accuracy", 0.0), 6)


def vsibench_aggregate_object_rel_direction_accuracy(results):
    return round(_compute_all_subscores(results).get("object_rel_direction_accuracy", 0.0), 6)


# Keep backward compatibility
def vsibench_aggregate_results(results):
    return vsibench_aggregate_overall(results)
