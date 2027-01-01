import re
from collections import defaultdict

from lmms_eval.tasks._task_utils.yes_no_extract import extract_yes_no_answer

TASKS = [
    "circled letter",
    "counting grid - blank grids",
    "counting grid - word grids",
    "line plot intersections",
    "nested squares",
    "olympic counting - circles",
    "olympic counting - pentagons",
    "subway connections",
    "touching circles",
]

# The prompts ask for the answer in curly brackets: "{a}", "{5}".
_BRACED_NUMBER = re.compile(r"\{\s*(\d+)\s*\}")
_BRACED_LETTER = re.compile(r"\{\s*([a-z])\s*\}")
_LONE_LETTER = re.compile(r"[^a-z\d]*([a-z])[^a-z\d]*")

# Counting Grid asks for "rows={5} columns={6}" or "(5,6)". Small differences in
# the brackets do not change the answer: "{5},{6}", "{5,6}", "[5, 6]", "5,6".
# The requested formats come first.
_GRID_ANSWERS = [
    re.compile(r"\{(\d+)\}[\s,]*\{(\d+)\}"),
    re.compile(r"\((\d+)\s*,\s*(\d+)\)"),
    re.compile(r"rows\s*=\s*\{?(\d+)\}?[\s,]*columns\s*=\s*\{?(\d+)\}?"),
    re.compile(r"[(\[{]\s*(\d+)\s*,\s*(\d+)\s*[)\]}]"),
    re.compile(r"^[^a-z\d]*(\d+)\s*,\s*(\d+)[^a-z\d]*$"),
]

TASK_MAP = {
    "counting grid - blank grids": "counting grid",
    "counting grid - word grids": "counting grid",
}


def vlmsareblind_doc_to_visual(doc: dict) -> list:
    """Extract image from the document."""
    if "image" in doc:
        return [doc["image"]]
    return []


def vlmsareblind_doc_to_text(doc: dict, lmms_eval_specific_kwargs: dict | None = None) -> str:
    """Format the prompt for the model."""
    if lmms_eval_specific_kwargs is None:
        lmms_eval_specific_kwargs = {}

    prompt = doc.get("prompt", "")

    pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", "")
    post_prompt = lmms_eval_specific_kwargs.get("post_prompt", "")

    return f"{pre_prompt}{prompt}{post_prompt}"


def parse_response(response: str, task: str) -> str | None:
    """Parse the response based on the task type.

    Return None if the response does not follow the expected format.
    """
    response = response.strip().lower()
    task = task.lower()

    if task == "touching circles":
        stated = extract_yes_no_answer(response)
        if stated:
            return stated
        if response in ["yes", "no"]:
            return response

    if task in ["line plot intersections", "subway connections", "olympic counting - circles", "olympic counting - pentagons", "nested squares"]:
        braced = _BRACED_NUMBER.findall(response)
        if braced:
            return braced[-1]
        match = re.search(r"\{?(\d+)\}?", response)
        if match:
            return match.group(1)

    if task == "circled letter":
        braced = _BRACED_LETTER.findall(response)
        if braced:
            return braced[-1]
        # Without brackets, only a reply that is the letter alone; the first
        # letter of a sentence ("The letter ...") is not an answer.
        match = _LONE_LETTER.fullmatch(response)
        if match:
            return match.group(1)

    if task.startswith("counting grid"):
        for pattern in _GRID_ANSWERS:
            match = pattern.search(response)
            if match:
                return f"{match.group(1)},{match.group(2)}"

    return None


def vlmsareblind_process_results(doc: dict, results: list[str]) -> dict:
    """Process the model's response and compare with ground truth."""
    result = results[0]
    task: str = doc.get("task", "")
    target: str = doc.get("groundtruth", "")

    normalized_target = target.strip().lower()
    normalized_result = result.strip().lower()
    prediction = parse_response(normalized_result, task)

    if prediction is None:
        is_correct = False
    else:
        is_correct = prediction.strip().lower() == normalized_target

    return {"accuracy": float(is_correct), "accuracy_by_task": {"task": task, "is_correct": is_correct}}


def vlmsareblind_aggregate_by_task(results: list[dict]) -> dict[str, float]:
    task_correct = defaultdict(int)
    task_total = defaultdict(int)

    for result in results:
        task = result["task"].lower()
        task = TASK_MAP.get(task, task)

        is_correct = result["is_correct"]
        task_total[task] += 1
        if is_correct:
            task_correct[task] += 1

    task_accuracy = {task: task_correct[task] / total for task, total in task_total.items()}
    task_accuracy["task_mean"] = sum(task_accuracy.values()) / len(task_accuracy) if task_accuracy else 0.0

    return task_accuracy


def vlmsareblind_sample_100_per_task(dataset: object) -> object:
    """Subsample the dataset to at most 100 examples per task."""
    indices_by_task: dict[str, list[int]] = defaultdict(list)

    for idx, row in enumerate(dataset):
        task = str(row.get("task", ""))
        if not task:
            continue
        if len(indices_by_task[task]) < 100:
            indices_by_task[task].append(idx)

    selected_indices: list[int] = []
    for indices in indices_by_task.values():
        selected_indices.extend(indices)

    return dataset.select(selected_indices)
