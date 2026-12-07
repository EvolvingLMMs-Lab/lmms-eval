"""MMAD: multimodal industrial anomaly detection, 1-shot setting.

Prompt, answer parsing and scoring follow the official code at
https://github.com/jam-cc/MMAD (``evaluation/examples``).
"""

import json
import os
import re
import zipfile
from collections import defaultdict
from difflib import get_close_matches
from functools import lru_cache
from pathlib import Path

from huggingface_hub import hf_hub_download
from PIL import Image

REPO_ID = "jiang-cc/MMAD"
REVISION = "13e5c0e403fb9c9a09babfab20027bc03736fb97"  # keep in sync with mmad.yaml

INSTRUCTION = """
You are an industrial inspector who checks products by images. You should judge whether there is a defect in the query image and answer the questions about it.
Answer with the option's letter from the given choices directly.
"""
ANSWER_HINT = "Answer with the option's letter from the given choices directly! "
TEMPLATE_HINT = "Following is/are 1 image of normal sample, which can be used as a template to compare the image being queried."
QUERY_HINT = "Following is the query image: "
QUESTION_HINT = "Following is the question list: "

# The paper reports seven subtasks; these two annotation types belong to Object Analysis.
MERGED_TYPES = {"Object Structure": "Object Analysis", "Object Details": "Object Analysis"}
# DS-MVTec re-annotates MVTec-AD, so both are scored as one source.
MERGED_SOURCES = {"DS-MVTec": "MVTec-AD"}


def _download(filename):
    return hf_hub_download(REPO_ID, filename, repo_type="dataset", revision=REVISION)


def mmad_process_docs(dataset):
    """Add the question type and the official 1-shot template, which only mmad.json has."""
    with open(_download("mmad.json"), encoding="utf-8") as f:
        annotations = json.load(f)
    questions = {}
    for image, entry in annotations.items():
        for index, qa in enumerate(entry["conversation"], start=1):
            questions[image, qa["Question"]] = {
                "question_index": index,
                "question_type": qa["type"],
                "options": list(qa["Options"].values()),
                "template_image": entry["random_templates"][0],
            }
    return dataset.map(lambda doc: questions[doc["query_image"], doc["question"]], remove_columns=["options", "template_image"])


@lru_cache(maxsize=None)
def _open_archive(source, pid):
    # One handle per process: forked workers must not share a file offset.
    return zipfile.ZipFile(_download(f"{source}.zip"))


def _load_image(path):
    """Read an image from its source archive, or from MMAD_ROOT if the archives are already extracted."""
    root = os.getenv("MMAD_ROOT")
    if root:
        with Image.open(Path(root).expanduser() / path) as image:
            return image.convert("RGB")
    with _open_archive(path.split("/")[0], os.getpid()).open(path) as file:
        return Image.open(file).convert("RGB")


def mmad_doc_to_visual(doc):
    return [_load_image(doc["template_image"]), _load_image(doc["query_image"])]


def _question_text(doc):
    options = "".join(f"{chr(ord('A') + i)}. {option}\n" for i, option in enumerate(doc["options"]))
    return f"Question {doc['question_index']}: {doc['question']} \n{options}"


def mmad_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    return "\n".join([INSTRUCTION.strip(), TEMPLATE_HINT, "The last image is the query image.", _question_text(doc)])


def mmad_doc_to_messages(doc, lmms_eval_specific_kwargs=None):
    template, query = mmad_doc_to_visual(doc)
    content = [
        {"type": "text", "text": INSTRUCTION},
        {"type": "text", "text": ANSWER_HINT},
        {"type": "text", "text": TEMPLATE_HINT},
        {"type": "image", "url": template},
        {"type": "text", "text": QUERY_HINT},
        {"type": "image", "url": query},
        {"type": "text", "text": QUESTION_HINT},
        {"type": "text", "text": _question_text(doc)},
    ]
    return [{"role": "user", "content": content}]


def parse_answer(response, options):
    """Official rule: the last standalone letter, else the option closest to the response."""
    letters = re.findall(r"\b([A-E])\b", response)
    if letters:
        return letters[-1]
    closest = get_close_matches(response, options, n=1, cutoff=0.0) if response.strip() else []
    return chr(ord("A") + options.index(closest[0])) if closest else ""


def mmad_process_results(doc, results):
    source = doc["query_image"].split("/")[0]
    question_type = MERGED_TYPES.get(doc["question_type"], doc["question_type"])
    record = {
        "source": MERGED_SOURCES.get(source, source),
        "question_type": question_type,
        # The official scorer reads the image label from the path, not from the answer.
        "is_normal": "good" in doc["query_image"],
        "correct": parse_answer(results[0], doc["options"]) == doc["answer"],
    }
    metric = "mmad_" + question_type.lower().replace(" ", "_")
    return {"mmad_average": record, metric: record}


def _mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def _accuracy(records):
    """Plain accuracy, except anomaly detection, which balances normal and abnormal images."""
    groups = defaultdict(list)
    for record in records:
        groups[record["is_normal"] if record["question_type"] == "Anomaly Detection" else None].append(record["correct"])
    return _mean(_mean(group) for group in groups.values())


def _group_by(records, key):
    groups = defaultdict(list)
    for record in records:
        groups[record[key]].append(record)
    return groups.values()


def mmad_aggregate_subtask(records):
    """Average one subtask over the four image sources."""
    return 100 * _mean(_accuracy(source) for source in _group_by(records, "source"))


def mmad_aggregate_average(records):
    """Average the subtasks within each source, then average the sources."""
    return 100 * _mean(_mean(_accuracy(subtask) for subtask in _group_by(source, "question_type")) for source in _group_by(records, "source"))
