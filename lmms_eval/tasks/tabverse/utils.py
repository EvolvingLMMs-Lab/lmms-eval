"""lmms-eval task boundaries for the three TABVERSE experiments."""

import importlib.util
from functools import partial

from datasets import concatenate_datasets

from lmms_eval.api.metrics import aggregate_subtask_metrics
from lmms_eval.tasks.tabverse.prompts import build_prompt
from lmms_eval.tasks.tabverse.qa_suc import score_qa, score_suc

FORMATS = ("html", "markdown", "latex")
SUC_TASKS = (
    "table_partition",
    "table_first_cell",
    "table_last_cell",
    "size_detection",
    "number_of_rows",
    "number_of_columns",
    "cell_lookup",
    "reverse_lookup",
    "column_retrieval",
    "row_retrieval",
)


def _require_structure_dependencies():
    """Fail at task load, not after generation, when the SR scorer's optional packages are missing."""
    missing = [package for module, package in (("bs4", "beautifulsoup4"), ("markdown", "Markdown")) if importlib.util.find_spec(module) is None]
    if missing:
        raise ImportError(f"TABVERSE structure reconstruction scoring requires {', '.join(missing)}; install them with `uv sync --extra tabverse`.")


def prepare_split(dataset, *, image_format=None, expand_suc=False, structure=False):
    """Project unused image columns before decoding and share buffers between SUC blocks."""
    if structure:
        _require_structure_dependencies()
    dataset = dataset.remove_columns([f"{fmt}_image" for fmt in FORMATS if fmt != image_format])
    if image_format is not None:
        dataset = dataset.rename_column(f"{image_format}_image", "image")
    if expand_suc:
        return concatenate_datasets([dataset.add_column("subtask", [name] * len(dataset)) for name in SUC_TASKS])
    return dataset


text_only = prepare_split
html_image = partial(prepare_split, image_format="html")
markdown_image = partial(prepare_split, image_format="markdown")
latex_image = partial(prepare_split, image_format="latex")
sr_html_image = partial(prepare_split, image_format="html", structure=True)
sr_markdown_image = partial(prepare_split, image_format="markdown", structure=True)
sr_latex_image = partial(prepare_split, image_format="latex", structure=True)
suc_text_only = partial(prepare_split, expand_suc=True)
suc_html_image = partial(prepare_split, image_format="html", expand_suc=True)
suc_markdown_image = partial(prepare_split, image_format="markdown", expand_suc=True)
suc_latex_image = partial(prepare_split, image_format="latex", expand_suc=True)


def doc_to_visual(doc):
    return [doc["image"].convert("RGB")] if "image" in doc else []


def _turns(doc, settings):
    return build_prompt(
        doc,
        family=settings["family"],
        modality=settings["modality"],
        source_format=settings["source_format"],
        subtask=doc.get("subtask"),
        target_format=settings.get("target_format"),
    )


def doc_to_text(doc, lmms_eval_specific_kwargs):
    system, user = _turns(doc, lmms_eval_specific_kwargs)
    return f"{system}\n\n{user}"


def doc_to_messages(doc, lmms_eval_specific_kwargs):
    system, user = _turns(doc, lmms_eval_specific_kwargs)
    content = [{"type": "image", "url": image} for image in doc_to_visual(doc)]
    content.append({"type": "text", "text": user})
    return [{"role": "system", "content": [{"type": "text", "text": system}]}, {"role": "user", "content": content}]


def qa_target(doc):
    return ", ".join(doc["label"])


def suc_target(doc):
    return str(doc[doc["subtask"]])


def _prediction(doc, results):
    prediction = results[0]
    if prediction.startswith("[LMMS_EVAL_REQUEST_FAILED after ") or prediction == "[LMMS_EVAL_BUDGET_EXCEEDED]":
        raise RuntimeError(f"TABVERSE request failed for row {doc['id']}: {prediction}")
    # The authors trim the completed message before saving it for scoring.
    return prediction.strip()


def qa_results(doc, results):
    return score_qa(doc, _prediction(doc, results))


def suc_results(doc, results):
    subtask = doc["subtask"]
    scores = score_suc(doc, _prediction(doc, results), subtask)
    return {**scores, **{f"{subtask}_{metric}": value for metric, value in scores.items()}}


def structure_results(doc, results, *, target_format):
    from lmms_eval.tasks.tabverse.structure import score_structure

    scores = score_structure(doc, _prediction(doc, results), target_format)
    eligible = {metric: value for metric, value in scores.items() if value is not None}
    # The published SR table groups results by the originating dataset.
    return {**eligible, **{f"{doc['dataset']}_{metric}": value for metric, value in eligible.items()}}


sr_html_results = partial(structure_results, target_format="html")
sr_markdown_results = partial(structure_results, target_format="markdown")
sr_latex_results = partial(structure_results, target_format="latex")


def aggregate_structure(subtask_names, results):
    """Pool the nine format pairs using the eligible row count for each metric."""
    leaves = [results[name] for name in subtask_names]
    metrics = ["grits_top", "grits_con"]
    counts = (leaf.get("sample_counts", {}) for leaf in leaves)
    if all(count.get("usable_rate,none", 0) == count.get("grits_top,none", 0) for count in counts):
        metrics.extend(
            (
                "usable_rate",
                "grits_top_valid_only",
                "grits_con_valid_only",
                "grits_top_zero_pen",
                "grits_con_zero_pen",
            )
        )

    overall = {}
    for metric in metrics:
        key = f"{metric},none"
        contributors = [leaf for leaf in leaves if key in leaf]
        if contributors:
            sizes = [leaf["sample_counts"][key] for leaf in contributors]
            overall[key] = aggregate_subtask_metrics([leaf[key] for leaf in contributors], sizes)
    return overall
