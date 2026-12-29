# VideoMMMU GT None Option Setting Utils
import datasets

from lmms_eval.tasks.videommmu.utils import (  # noqa: F401
    option_texts,
    videommmu_aggregate_results,
    videommmu_doc_to_answer,
    videommmu_doc_to_text_adaptation,
    videommmu_doc_to_text_perception_comprehension,
    videommmu_doc_to_visual,
    videommmu_process_results,
)


def videommmu_process_docs_gt_none(dataset: datasets.Dataset) -> datasets.Dataset:
    """Replace correct answer content with 'None' for MCQ questions."""

    def replace_gt_with_none(example):
        if example["question_type"] != "multiple-choice":
            return example

        options = option_texts(example["options"])
        options[ord(example["answer"]) - ord("A")] = "None"
        return {"options": options}

    return dataset.map(replace_gt_with_none)
